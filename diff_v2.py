import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
from typing import Dict, List, Union, Tuple
import hashlib

def deterministic_hash(s):
    return int(hashlib.sha256(s.encode('utf-8')).hexdigest(), 16)

class EventEncoder(nn.Module):
    def __init__(
        self,
        categorical_columns: List[str],
        numeric_columns: List[str],
        temporal_columns: List[str],
        embedding_dim: int = 256,
        num_heads: int = 4
    ):
        super().__init__()
        
        # Assign the passed columns
        self.categorical_columns = categorical_columns
        self.numeric_columns = numeric_columns
        self.temporal_columns = temporal_columns
        
        # Create embeddings for each categorical column
        self.categorical_embeddings = nn.ModuleDict()
        for col in self.categorical_columns:
            self.categorical_embeddings[col] = nn.Embedding(10000, embedding_dim, padding_idx=0)
        
        # Numeric feature projections
        self.numeric_projection = nn.Linear(len(self.numeric_columns), embedding_dim)
        
        # Temporal encoding for each temporal column
        self.temporal_projections = nn.ModuleDict()
        for col in self.temporal_columns:
            self.temporal_projections[col] = nn.Linear(64, embedding_dim)
        
        # Fusion layer
        self.fusion_layer = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Final projection
        self.final_projection = nn.Linear(embedding_dim, embedding_dim)
    
    def timestamp_to_float(self, timestamp) -> float:
        """Convert datetime to float seconds since epoch."""
        if isinstance(timestamp, pd.Timestamp):
            return timestamp.timestamp()
        elif isinstance(timestamp, np.datetime64):
            return timestamp.astype('datetime64[s]').astype('float64')
        return float(timestamp)
    
    def encode_timestamp(self, timestamp, d_model: int = 64) -> torch.Tensor:
        """
        Convert timestamp to positional encoding.
        
        Args:
            timestamp: pandas.Timestamp or numpy.datetime64 timestamp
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
                # Deterministically hash the string value to get an index
                idx = deterministic_hash(str(row[col])) % 9999  # Keep within embedding size
                tensor_idx = torch.tensor([idx])
                emb = self.categorical_embeddings[col](tensor_idx)
                embeddings.append(emb)
        
        # Encode numeric features
        numeric_values = []
        for col in self.numeric_columns:
            if col in row:
                numeric_values.append(float(row[col]) if pd.notnull(row[col]) else 0.0)
            else:
                numeric_values.append(0.0)  # Default value if column is missing
        if numeric_values:
            numeric_tensor = torch.tensor([numeric_values]).float()
            numeric_emb = self.numeric_projection(numeric_tensor)
            embeddings.append(numeric_emb)
        
        # Encode temporal features
        for col in self.temporal_columns:
            if col in row:
                time_encoding = self.encode_timestamp(row[col])
                time_emb = self.temporal_projections[col](time_encoding)
                embeddings.append(time_emb)
        
        # Stack all embeddings
        if embeddings:
            all_embeddings = torch.stack(embeddings)
        else:
            raise ValueError("No embeddings were created. Check if your columns are correct.")
        
        # Fuse embeddings using multi-head attention
        fused_embedding, _ = self.fusion_layer(
            all_embeddings,
            all_embeddings,
            all_embeddings
        )
        
        # Mean pooling and final projection
        final_embedding = self.final_projection(fused_embedding.mean(dim=0))
        return final_embedding

class EventSequenceEncoder(nn.Module):
    def __init__(
        self,
        categorical_columns: List[str],
        numeric_columns: List[str],
        temporal_columns: List[str],
        embedding_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        # Create the event encoder internally
        self.event_encoder = EventEncoder(
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
            temporal_columns=temporal_columns,
            embedding_dim=embedding_dim,
            num_heads=num_heads
        )
        
        # Transformer for sequence encoding
        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dropout=0.0,  # eliminate randomness
                batch_first=True
            ),
            num_layers=num_layers
        )
    
    def encode_single_row(self, row: pd.Series) -> torch.Tensor:
        """Encode a single row into an embedding vector."""
        return self.event_encoder(row)
    
    def encode_progressive_sequence(self, sequence_df: pd.DataFrame, level) -> List[Tuple[int, pd.Series, torch.Tensor]]:
        """
        Encode a sequence progressively, returning embeddings at each step.
        
        Args:
            sequence_df: DataFrame containing ordered sequence of events for one actor
                
        Returns:
            List[Tuple[int, pd.Series, torch.Tensor]]: List of (step, row, embedding) tuples
        """
        progressive_embeddings = []
        event_embeddings = []
        
        # Process events in order
        for i, (_, row) in enumerate(sequence_df.iterrows(), 1):
            # Encode current event
            event_emb = self.encode_single_row(row)
            
            if level == 'sequence':
                event_embeddings.append(event_emb)
                
                # Create sequence up to current event
                current_sequence = torch.stack(event_embeddings).unsqueeze(0)
                
                # Process through transformer
                sequence_embedding = self.transformer(current_sequence)
            
                # Get current sequence embedding (mean pooling)
                current_embedding = sequence_embedding.mean(dim=1)
            else:
                current_embedding = self.transformer(event_emb.unsqueeze(0).unsqueeze(0)).squeeze(0)
            
            # Store step, row, and embedding
            progressive_embeddings.append((i, row, current_embedding))
        
        return progressive_embeddings

    def encode_all_progressive_sequences(self, df: pd.DataFrame, level: str = 'sequence') -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[List[str]]], List[str]]:
        """
        Encode all event sequences progressively, grouped by actor and ordered by temporal columns.
        
        Args:
            df: DataFrame containing events from multiple actors
                
        Returns:
            Tuple containing embeddings per actor, metadata per actor, and metadata header
        """
        # Validate level parameter
        valid_levels = ['event', 'sequence']
        if level not in valid_levels:
            raise ValueError(f"'level' parameter must be one of {valid_levels}, got '{level}'")
        
        # Ensure temporal columns are datetime type
        for col in self.event_encoder.temporal_columns:
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col])
        
        # Sort by temporal columns, assuming the first one is primary
        primary_temporal_col = self.event_encoder.temporal_columns[0]
        df_sorted = df.sort_values(primary_temporal_col)
        
        # Group by actor
        sequences = dict(tuple(df_sorted.groupby('actor')))
        
       