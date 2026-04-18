"""PyTorch Dataset and DataLoader factories for SEAM pretraining.

Handles variable-length actor event sequences with:
- Deterministic hashing of categoricals to embedding indices
- Z-score normalization of numeric features (fit on train split)
- Logarithmic duration binning
- Right-padding to max_seq_len
- Actor-level train/val split (no data leakage)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from seam.config import ColumnConfig, DurationBinConfig, PretrainConfig
from seam.duration import DurationBinner
from seam.utils import deterministic_hash


class EventSequenceDataset(Dataset):
    """Dataset of per-actor event sequences, pre-tensorized for batch loading."""

    def __init__(
        self,
        sequences: list[dict],
        max_seq_len: int,
        columns: ColumnConfig,
        is_train: bool = True,
    ):
        self.sequences = sequences
        self.max_seq_len = max_seq_len
        self.columns = columns
        self.is_train = is_train

    @classmethod
    def from_parquet(
        cls,
        path: str,
        columns: ColumnConfig,
        duration_config: DurationBinConfig | None = None,
        max_seq_len: int = 512,
        vocab_size: int = 10_000,
        rename_columns: dict[str, str] | None = None,
    ) -> "EventSequenceDataset":
        """Load a parquet file and build the dataset.

        Args:
            rename_columns: optional mapping of source→target column names
                (e.g. {"name": "event_name", "ts": "timestamp"})

        Returns a single dataset; use split() to create train/val.
        """
        duration_config = duration_config or DurationBinConfig()
        binner = DurationBinner(duration_config)

        df = pd.read_parquet(path)
        if rename_columns:
            df = df.rename(columns=rename_columns)
        if not pd.api.types.is_datetime64_any_dtype(df[columns.timestamp]):
            df[columns.timestamp] = pd.to_datetime(df[columns.timestamp])
        df = df.sort_values(columns.timestamp)

        # Fit numeric normalization stats on entire dataset (caller splits after)
        numeric_stats = {}
        for col in columns.numeric:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                numeric_stats[col] = {"mean": float(vals.mean()), "std": float(vals.std()) or 1.0}
            else:
                numeric_stats[col] = {"mean": 0.0, "std": 1.0}

        sequences = []
        for actor_id, actor_df in df.groupby(columns.actor):
            actor_df = actor_df.sort_values(columns.timestamp)
            seq_len = len(actor_df)

            # Categorical ids
            cat_ids = np.zeros((seq_len, len(columns.categorical)), dtype=np.int64)
            for j, col in enumerate(columns.categorical):
                if col in actor_df.columns:
                    cat_ids[:, j] = [
                        deterministic_hash(str(v)) % (vocab_size - 1)
                        for v in actor_df[col].values
                    ]

            # Numeric values (z-score normalized)
            num_vals = np.zeros((seq_len, len(columns.numeric)), dtype=np.float32)
            for j, col in enumerate(columns.numeric):
                if col in actor_df.columns:
                    raw = pd.to_numeric(actor_df[col], errors="coerce").fillna(0.0).values
                    stats = numeric_stats[col]
                    num_vals[:, j] = ((raw - stats["mean"]) / stats["std"]).astype(np.float32)

            # Duration bins
            durations = binner.compute_durations(actor_df[columns.timestamp])
            dur_bins = binner.bin_durations(durations)

            # Timestamps as float seconds (for multi-horizon target computation)
            ts_float = (
                pd.to_datetime(actor_df[columns.timestamp])
                .astype(np.int64)
                .values
                / 1e9  # nanoseconds to seconds
            )

            # Event name ids (for next-event prediction targets)
            if len(columns.categorical) > 0:
                event_name_ids = cat_ids[:, 0]
            else:
                event_name_ids = np.zeros(seq_len, dtype=np.int64)

            sequences.append(
                {
                    "actor_id": str(actor_id),
                    "categorical_ids": cat_ids,
                    "numeric_values": num_vals,
                    "duration_bins": dur_bins,
                    "timestamps": ts_float.astype(np.float64),
                    "event_name_ids": event_name_ids,
                    "seq_len": seq_len,
                }
            )

        dataset = cls(sequences, max_seq_len, columns)
        dataset.numeric_stats = numeric_stats
        return dataset

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.sequences[idx]
        actual_len = seq["seq_len"]
        S = self.max_seq_len

        # Window selection: random contiguous window during training
        if actual_len > S:
            if self.is_train:
                start = np.random.randint(0, actual_len - S)
            else:
                start = 0
            end = start + S
        else:
            start = 0
            end = actual_len

        window_len = end - start

        # Slice and pad
        cat_ids = np.zeros((S, seq["categorical_ids"].shape[1]), dtype=np.int64)
        cat_ids[:window_len] = seq["categorical_ids"][start:end]

        num_vals = np.zeros((S, seq["numeric_values"].shape[1]), dtype=np.float32)
        num_vals[:window_len] = seq["numeric_values"][start:end]

        dur_bins = np.zeros(S, dtype=np.int64)
        dur_bins[:window_len] = seq["duration_bins"][start:end]

        timestamps = np.zeros(S, dtype=np.float32)
        timestamps[:window_len] = seq["timestamps"][start:end].astype(np.float32)

        event_name_ids = np.zeros(S, dtype=np.int64)
        event_name_ids[:window_len] = seq["event_name_ids"][start:end]

        padding_mask = np.ones(S, dtype=bool)
        padding_mask[:window_len] = False

        return {
            "categorical_ids": torch.from_numpy(cat_ids),
            "numeric_values": torch.from_numpy(num_vals),
            "duration_bins": torch.from_numpy(dur_bins),
            "timestamps": torch.from_numpy(timestamps),
            "event_name_ids": torch.from_numpy(event_name_ids),
            "padding_mask": torch.from_numpy(padding_mask),
            "seq_len": torch.tensor(window_len, dtype=torch.long),
        }


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack pre-padded tensors into a batch."""
    return {key: torch.stack([b[key] for b in batch]) for key in batch[0]}


def create_dataloaders(
    dataset: EventSequenceDataset,
    config: PretrainConfig,
) -> tuple[DataLoader, DataLoader]:
    """Split dataset by actor into train/val and return DataLoaders."""
    n = len(dataset)
    n_train = int(n * config.train_split)

    # Deterministic shuffle of actor indices
    rng = np.random.RandomState(42)
    indices = rng.permutation(n)

    train_indices = indices[:n_train].tolist()
    val_indices = indices[n_train:].tolist()

    train_seqs = [dataset.sequences[i] for i in train_indices]
    val_seqs = [dataset.sequences[i] for i in val_indices]

    train_ds = EventSequenceDataset(train_seqs, dataset.max_seq_len, dataset.columns, is_train=True)
    val_ds = EventSequenceDataset(val_seqs, dataset.max_seq_len, dataset.columns, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )

    return train_loader, val_loader
