"""Tests for the dataset and data loading pipeline."""

import numpy as np
import pandas as pd
import torch

from seam.config import ColumnConfig, PretrainConfig
from seam.dataset import EventSequenceDataset, collate_fn, create_dataloaders


def _make_dummy_df(n_actors: int = 5, events_per_actor: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n_actors):
        actor_id = f"actor_{i}"
        base_ts = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        for j in range(events_per_actor):
            rows.append(
                {
                    "actor": actor_id,
                    "timestamp": base_ts + pd.Timedelta(minutes=j * 5),
                    "event_name": np.random.choice(["click", "view", "purchase"]),
                    "browser": "chrome",
                    "rating": np.random.uniform(1, 10),
                    "volume": np.random.uniform(0, 100),
                }
            )
    return pd.DataFrame(rows)


def test_dataset_from_parquet(tmp_path):
    df = _make_dummy_df()
    path = str(tmp_path / "test.parquet")
    df.to_parquet(path)

    cols = ColumnConfig(
        categorical=["event_name", "browser"],
        numeric=["rating", "volume"],
        temporal=["timestamp"],
    )
    ds = EventSequenceDataset.from_parquet(path, cols, max_seq_len=32)
    assert len(ds) == 5  # 5 actors


def test_getitem_shapes(tmp_path):
    df = _make_dummy_df(n_actors=2, events_per_actor=10)
    path = str(tmp_path / "test.parquet")
    df.to_parquet(path)

    cols = ColumnConfig(
        categorical=["event_name", "browser"],
        numeric=["rating", "volume"],
        temporal=["timestamp"],
    )
    ds = EventSequenceDataset.from_parquet(path, cols, max_seq_len=16)
    item = ds[0]

    assert item["categorical_ids"].shape == (16, 2)
    assert item["numeric_values"].shape == (16, 2)
    assert item["duration_bins"].shape == (16,)
    assert item["padding_mask"].shape == (16,)
    assert item["timestamps"].shape == (16,)


def test_padding_mask_correct(tmp_path):
    df = _make_dummy_df(n_actors=1, events_per_actor=5)
    path = str(tmp_path / "test.parquet")
    df.to_parquet(path)

    cols = ColumnConfig(
        categorical=["event_name"],
        numeric=["rating"],
        temporal=["timestamp"],
    )
    ds = EventSequenceDataset.from_parquet(path, cols, max_seq_len=10)
    item = ds[0]

    # First 5 positions should not be padded, last 5 should be
    assert not item["padding_mask"][:5].any()
    assert item["padding_mask"][5:].all()


def test_create_dataloaders_no_actor_overlap(tmp_path):
    df = _make_dummy_df(n_actors=10, events_per_actor=10)
    path = str(tmp_path / "test.parquet")
    df.to_parquet(path)

    cols = ColumnConfig(
        categorical=["event_name"],
        numeric=["rating"],
        temporal=["timestamp"],
    )
    ds = EventSequenceDataset.from_parquet(path, cols, max_seq_len=16)
    config = PretrainConfig(batch_size=2, train_split=0.8)
    train_loader, val_loader = create_dataloaders(ds, config)

    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 2


def test_collate_fn():
    item1 = {
        "categorical_ids": torch.randint(0, 100, (4, 2)),
        "padding_mask": torch.tensor([False, False, True, True]),
    }
    item2 = {
        "categorical_ids": torch.randint(0, 100, (4, 2)),
        "padding_mask": torch.tensor([False, False, False, True]),
    }
    batch = collate_fn([item1, item2])
    assert batch["categorical_ids"].shape == (2, 4, 2)
    assert batch["padding_mask"].shape == (2, 4)
