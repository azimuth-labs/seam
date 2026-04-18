"""Batch-capable event and sequence encoders for SEAM.

Two-stage architecture:
  1. EventEncoder: fuses categorical, numeric, temporal, and duration features
     per event via multi-head attention → embedding_dim vector per event.
  2. EventSequenceEncoder: processes ordered event embeddings through a causal
     transformer → one embedding per sequence position.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from seam.config import ColumnConfig, DurationBinConfig, EncoderConfig
from seam.duration import DurationBinner
from seam.utils import deterministic_hash


class EventEncoder(nn.Module):
    """Encodes individual events into dense embeddings.

    Operates on batched, pre-tensorized inputs. Each event is represented by:
    - categorical_ids: hashed indices into per-column embedding tables
    - numeric_values: raw (or normalized) numeric feature values
    - duration_bins: logarithmic inter-event duration bin index

    These are independently embedded, stacked, fused via multi-head self-attention,
    mean-pooled, and projected to the final embedding dimension.
    """

    def __init__(self, config: EncoderConfig, columns: ColumnConfig):
        super().__init__()
        self.config = config
        self.columns = columns
        dim = config.embedding_dim

        # Per-column categorical embedding tables
        self.categorical_embeddings = nn.ModuleDict({
            col: nn.Embedding(config.vocab_size, dim, padding_idx=0)
            for col in columns.categorical
        })

        # Numeric projection
        self.numeric_projection = nn.Linear(max(len(columns.numeric), 1), dim)

        # Duration bin embedding
        self.duration_embedding = nn.Embedding(
            DurationBinConfig().num_bins + 2,  # +1 for bin 0, +1 for overflow
            dim,
            padding_idx=0,
        )

        # Number of feature slots: categoricals + 1 numeric + 1 duration
        self.num_feature_slots = len(columns.categorical) + 2

        # Fusion via multi-head self-attention across feature slots
        self.fusion_layer = nn.MultiheadAttention(
            embed_dim=dim, num_heads=config.num_heads, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(dim)
        self.final_projection = nn.Linear(dim, dim)

    def forward(
        self,
        categorical_ids: torch.LongTensor,
        numeric_values: torch.FloatTensor,
        duration_bins: torch.LongTensor,
        padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Encode a batch of event sequences into per-event embeddings.

        Args:
            categorical_ids: (batch, seq_len, num_cat_cols)
            numeric_values: (batch, seq_len, num_num_cols)
            duration_bins: (batch, seq_len)
            padding_mask: (batch, seq_len) — True where padded

        Returns:
            (batch, seq_len, embedding_dim)
        """
        B, S, num_cat = categorical_ids.shape
        dim = self.config.embedding_dim

        # --- Categorical embeddings: (B, S, num_cat, dim) ---
        cat_embs = []
        for i, col in enumerate(self.columns.categorical):
            emb = self.categorical_embeddings[col](categorical_ids[:, :, i])  # (B, S, dim)
            cat_embs.append(emb)
        cat_embs = torch.stack(cat_embs, dim=2)  # (B, S, num_cat, dim)

        # --- Numeric embedding: (B, S, 1, dim) ---
        num_emb = self.numeric_projection(numeric_values)  # (B, S, dim)
        num_emb = num_emb.unsqueeze(2)  # (B, S, 1, dim)

        # --- Duration embedding: (B, S, 1, dim) ---
        dur_emb = self.duration_embedding(duration_bins)  # (B, S, dim)
        dur_emb = dur_emb.unsqueeze(2)  # (B, S, 1, dim)

        # --- Stack all feature slots: (B, S, F, dim) where F = num_cat + 2 ---
        all_features = torch.cat([cat_embs, num_emb, dur_emb], dim=2)

        # --- Fuse per-event via self-attention ---
        # Reshape to (B*S, F, dim) for attention
        F = all_features.shape[2]
        features_flat = all_features.reshape(B * S, F, dim)
        fused, _ = self.fusion_layer(features_flat, features_flat, features_flat)
        # Mean pool across feature slots: (B*S, dim)
        pooled = fused.mean(dim=1)
        # Reshape back: (B, S, dim)
        pooled = pooled.reshape(B, S, dim)

        # --- LayerNorm + projection ---
        normed = self.layer_norm(pooled)
        output = self.final_projection(normed)

        # Zero out padded positions
        output = output.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return output


class EventSequenceEncoder(nn.Module):
    """Encodes ordered event sequences via a causal transformer.

    Uses a causal attention mask so that position i only attends to
    positions 1..i. This produces the same result as the original
    progressive re-encoding approach but in a single O(N) forward pass
    instead of O(N²).
    """

    def __init__(
        self,
        config: EncoderConfig,
        columns: ColumnConfig,
        duration_config: DurationBinConfig | None = None,
    ):
        super().__init__()
        self.config = config
        self.columns = columns
        self.duration_config = duration_config or DurationBinConfig()
        self.duration_binner = DurationBinner(self.duration_config)

        self.event_encoder = EventEncoder(config, columns)

        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=config.embedding_dim,
                nhead=config.num_heads,
                dropout=config.dropout,
                batch_first=True,
            ),
            num_layers=config.num_layers,
            enable_nested_tensor=False,
        )

    def forward(
        self,
        categorical_ids: torch.LongTensor,
        numeric_values: torch.FloatTensor,
        duration_bins: torch.LongTensor,
        padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Run full encoder: event encoding → causal transformer.

        Args:
            categorical_ids: (batch, seq_len, num_cat_cols)
            numeric_values: (batch, seq_len, num_num_cols)
            duration_bins: (batch, seq_len)
            padding_mask: (batch, seq_len) — True where padded

        Returns:
            (batch, seq_len, embedding_dim) — contextual sequence embeddings
        """
        event_embs = self.event_encoder(
            categorical_ids, numeric_values, duration_bins, padding_mask
        )
        return self._apply_transformer(event_embs, padding_mask)

    def forward_from_event_embeddings(
        self,
        event_embs: torch.Tensor,
        padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Run only the sequence transformer on pre-computed event embeddings."""
        return self._apply_transformer(event_embs, padding_mask)

    def _apply_transformer(
        self, event_embs: torch.Tensor, padding_mask: torch.BoolTensor
    ) -> torch.Tensor:
        S = event_embs.shape[1]
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            S, device=event_embs.device
        )
        # Convert padding mask to float to match causal_mask dtype.
        # This avoids the nested-tensor fast path which is unsupported on MPS.
        float_padding = padding_mask.float().masked_fill(padding_mask, float("-inf"))
        output = self.transformer(
            event_embs, mask=causal_mask, src_key_padding_mask=float_padding
        )
        output = output.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return output

    # ------------------------------------------------------------------
    # Convenience methods for DataFrame-based inference
    # ------------------------------------------------------------------

    def encode_progressive_from_dataframe(
        self,
        df: pd.DataFrame,
    ) -> dict[str, torch.Tensor]:
        """Encode a DataFrame of events into per-actor sequence embeddings.

        Groups by actor, tensorizes, runs a batch forward pass, and returns
        a dict mapping actor IDs to tensors of shape (num_events, embedding_dim).
        """
        actor_col = self.columns.actor
        ts_col = self.columns.timestamp

        if not pd.api.types.is_datetime64_any_dtype(df[ts_col]):
            df[ts_col] = pd.to_datetime(df[ts_col])

        df_sorted = df.sort_values(ts_col)
        grouped = dict(tuple(df_sorted.groupby(actor_col)))

        results = {}
        self.eval()
        with torch.no_grad():
            for actor_id, actor_df in grouped.items():
                batch = self._tensorize_single_actor(actor_df)
                seq_embs = self.forward(**batch)  # (1, seq_len, dim)
                seq_len = batch["padding_mask"].shape[1] - batch["padding_mask"].sum().item()
                results[str(actor_id)] = seq_embs[0, :seq_len].cpu()

        return results

    def _tensorize_single_actor(self, actor_df: pd.DataFrame) -> dict[str, torch.Tensor]:
        """Convert a single actor's DataFrame into model input tensors."""
        cols = self.columns
        seq_len = len(actor_df)

        # Categorical: hash to indices
        cat_ids = np.zeros((seq_len, len(cols.categorical)), dtype=np.int64)
        for j, col in enumerate(cols.categorical):
            if col in actor_df.columns:
                cat_ids[:, j] = [
                    deterministic_hash(str(v)) % (self.config.vocab_size - 1)
                    for v in actor_df[col].values
                ]

        # Numeric
        num_vals = np.zeros((seq_len, len(cols.numeric)), dtype=np.float32)
        for j, col in enumerate(cols.numeric):
            if col in actor_df.columns:
                vals = pd.to_numeric(actor_df[col], errors="coerce").fillna(0.0).values
                num_vals[:, j] = vals.astype(np.float32)

        # Duration bins
        durations = self.duration_binner.compute_durations(actor_df[cols.timestamp])
        dur_bins = self.duration_binner.bin_durations(durations)

        # No padding for single-actor inference
        padding = np.zeros(seq_len, dtype=bool)

        return {
            "categorical_ids": torch.from_numpy(cat_ids).unsqueeze(0),
            "numeric_values": torch.from_numpy(num_vals).unsqueeze(0),
            "duration_bins": torch.from_numpy(dur_bins).unsqueeze(0),
            "padding_mask": torch.from_numpy(padding).unsqueeze(0),
        }
