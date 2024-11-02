import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
from typing import Dict, List, Union, Tuple

class EventEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 4
    ):
        super().__init__()
        
        # Define vocabulary sizes for categorical columns
        self.categorical_columns = [
            'event_name', 'browser', 'app', 'country', 'language',
            'actor', 'experiment', 'variant', 'category', 'video_quality',
            'subtitles', 'title'
        ]
        
        # Create embeddings for each categorical column
        self.categorical_embeddings = nn.ModuleDict()
        for col in self.categorical_columns:
            self.categorical_embeddings[col] = nn.Embedding(10000, embedding_dim, padding_idx=0)
        
        # Numeric feature projections
        self.numeric_columns = [
            'movies_number', 'position', 'rating', 'movie_duration',
            'volume', 'search_results'
        ]
        self.numeric_projection = nn.Linear(len(self.numeric_columns), embedding_dim)
        
        # Temporal encoding
        self.time_projection = nn.Linear(64, embedding_dim)
        
        # Fusion layer
        self.fusion_layer = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Final projection
        self.final_projection = nn.Linear(embedding_dim, embedding_dim)
    
    def timestamp_to_float(self, timestamp) -> float:
        """Convert datetime64[ms] to float seconds since epoch."""
        if isinstance(timestamp, pd.Timestamp):
            return timestamp.timestamp()
        elif isinstance(timestamp, np.datetime64):
            return timestamp.astype('datetime64[s]').astype('float64')
        return float(timestamp)
        
    def encode_timestamp(self, timestamp, d_model: int = 64) -> torch.Tensor:
        """
        Convert timestamp to positional encoding.
        
        Args:
            timestamp: pandas.Timestamp or numpy.datetime64[ms] timestamp
        """
        # Convert timestamp to float (seconds since epoch)
        timestamp_float = self.timestamp_to_float(timestamp)
        
        div_term = 1 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        pos_encoding = torch.zeros(d_model)
        pos_encoding[0::2] = torch.sin(timestamp_float * div_term)
        pos_encoding[1::2] = torch.cos(timestamp_float * div_term)
        return pos_encoding.unsqueeze(0)
    
    def forward(self, row: pd.Series) -> torch.Tensor:
        """
        Encode a single event (row from DataFrame) into a unified embedding.
        """
        embeddings = []
        
        # Encode categorical features
        for col in self.categorical_columns:
            if col in row:
                # Hash the string value to get an index
                idx = hash(str(row[col])) % 9999  # Keep within embedding size
                tensor_idx = torch.tensor([idx]).unsqueeze(0)
                emb = self.categorical_embeddings[col](tensor_idx)
                embeddings.append(emb)
        
        # Encode numeric features
        numeric_values = []
        for col in self.numeric_columns:
            if col in row:
                numeric_values.append(float(row[col]) if pd.notnull(row[col]) else 0.0)
        
        numeric_tensor = torch.tensor([numeric_values]).float()
        numeric_emb = self.numeric_projection(numeric_tensor).unsqueeze(0)
        embeddings.append(numeric_emb)
        
        # Encode timestamp
        if 'timestamp' in row:
            time_encoding = self.encode_timestamp(row['timestamp'])
            time_emb = self.time_projection(time_encoding).unsqueeze(0)
            embeddings.append(time_emb)
        
        # Stack all embeddings
        all_embeddings = torch.cat(embeddings, dim=1)
        
        # Fuse embeddings using multi-head attention
        fused_embedding, _ = self.fusion_layer(
            all_embeddings,
            all_embeddings,
            all_embeddings
        )
        
        # Mean pooling and final projection
        final_embedding = self.final_projection(fused_embedding.mean(dim=1))
        return final_embedding

class EventSequenceEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        # Create the event encoder internally
        self.event_encoder = EventEncoder(
            embedding_dim=embedding_dim,
            num_heads=num_heads
        )
        
        # Transformer for sequence encoding
        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                batch_first=True
            ),
            num_layers=num_layers
        )
    
    def encode_single_row(self, row: pd.Series) -> torch.Tensor:
        """Encode a single row into an embedding vector."""
        return self.event_encoder(row)
    
    def encode_progressive_sequence(self, sequence_df: pd.DataFrame) -> List[Tuple[pd.Timestamp, torch.Tensor]]:
        """
        Encode a sequence progressively, returning embeddings at each step.
        
        Args:
            sequence_df: DataFrame containing ordered sequence of events for one actor
            
        Returns:
            List[Tuple[pd.Timestamp, torch.Tensor]]: List of (timestamp, embedding) pairs
        """
        progressive_embeddings = []
        event_embeddings = []
        
        # Process events in order
        for i, (_, row) in enumerate(sequence_df.iterrows(), 1):
            # Encode current event
            event_emb = self.encode_single_row(row)
            event_embeddings.append(event_emb)
            
            # Create sequence up to current event
            current_sequence = torch.cat(event_embeddings, dim=0).unsqueeze(0)
            
            # Process through transformer
            sequence_embedding = self.transformer(current_sequence)
            
            # Get current sequence embedding (mean pooling)
            current_embedding = sequence_embedding.mean(dim=1)
            
            # Store timestamp and embedding
            # progressive_embeddings.append((row['timestamp'], current_embedding))
            progressive_embeddings.append((i, row, current_embedding))
        
        return progressive_embeddings

    def encode_all_progressive_sequences(self, df: pd.DataFrame) -> Tuple[List[torch.Tensor], List[List[str]], List[str]]:
        """
        Encode all event sequences progressively, grouped by actor and ordered by timestamp.
        
        Args:
            df: DataFrame containing events from multiple actors
            
        Returns:
            Dict[str, List[Tuple[pd.Timestamp, torch.Tensor]]]: 
                Dictionary mapping actor IDs to their progressive sequence embeddings
        """
        # Ensure timestamp is datetime type
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
        # Sort by timestamp and group by actor
        df_sorted = df.sort_values('timestamp')
        sequences = dict(tuple(df_sorted.groupby('actor')))
        
        # TODO: remove
        # # Encode each actor's sequence progressively
        # progressive_embeddings = {}
        # for actor, actor_df in sequences.items():
        #     progressive_embeddings[actor] = self.encode_progressive_sequence(actor_df)
        
        
        # Encode each actor's sequence progressively
        all_embeddings = []
        metadata = []
        df_columns = df.columns.tolist()
        metadata_header = ['step'] + df_columns
        for actor, actor_df in sequences.items():
            progressive_embeddings = self.encode_progressive_sequence(actor_df)
            for step, row, embedding in progressive_embeddings:
                all_embeddings.append(embedding.detach().cpu())
                metadata_row = [str(step)] + [str(row[col]) if col in row else '' for col in df_columns]
                metadata.append(metadata_row)
            
        return all_embeddings, metadata, metadata_header
    
def log_embeddings_to_tensorboard(embeddings: List[torch.Tensor], metadata: List[List[str]], metadata_header: List[str], stepped: bool = False, log_dir: str = './runs'):
    # Initialize TensorBoard SummaryWriter
    writer = SummaryWriter(log_dir=log_dir)

    if stepped:
        for step, (embeddings_at_step, metadata_at_step) in enumerate(zip(embeddings, metadata), 1):
            embedding_tensor = torch.cat(embeddings[:step], dim=0)
            writer.add_embedding(
                mat=embedding_tensor,
                metadata=metadata[:step],
                metadata_header=metadata_header,
                global_step=int(step),
                tag='EventEmbeddings'
            )
    else:
        # Stack embeddings into a single tensor
        embedding_tensor = torch.cat(embeddings, dim=0)
        # Write embeddings to TensorBoard
        writer.add_embedding(
            mat=embedding_tensor,
            metadata=metadata,
            metadata_header=metadata_header,
            tag='EventEmbeddings'
        )
        
    writer.close()