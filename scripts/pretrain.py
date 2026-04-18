"""CLI entry point for SEAM pretraining.

Usage:
    uv run python -m scripts.pretrain --data "Motiflix extended.parquet"
    uv run python -m scripts.pretrain --data data.parquet --config config.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seam.config import (
    ColumnConfig,
    DurationBinConfig,
    EncoderConfig,
    PretrainConfig,
)
from seam.dataset import EventSequenceDataset, create_dataloaders
from seam.encoder import EventSequenceEncoder
from seam.pretrain.objectives import PretrainLoss
from seam.pretrain.trainer import PretrainTrainer
from seam.utils import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser(description="SEAM Pretraining")
    parser.add_argument("--data", required=True, help="Path to parquet data file")
    parser.add_argument(
        "--config", default=None, help="JSON file with config overrides"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load config overrides
    overrides = {}
    if args.config:
        with open(args.config) as f:
            overrides = json.load(f)

    columns = ColumnConfig(**overrides.get("columns", {}))
    enc_config = EncoderConfig(**overrides.get("encoder", {}))
    dur_config = DurationBinConfig(**overrides.get("duration", {}))
    pre_config = PretrainConfig(**overrides.get("pretrain", {}))
    rename_columns = overrides.get("rename_columns", None)

    seed_everything(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Build dataset and dataloaders
    print(f"Loading data from {args.data}...")
    dataset = EventSequenceDataset.from_parquet(
        args.data,
        columns,
        dur_config,
        max_seq_len=pre_config.max_seq_len,
        vocab_size=enc_config.vocab_size,
        rename_columns=rename_columns,
    )
    print(f"  {len(dataset)} actor sequences loaded")

    train_loader, val_loader = create_dataloaders(dataset, pre_config)
    print(
        f"  Train: {len(train_loader.dataset)} actors, "
        f"Val: {len(val_loader.dataset)} actors"
    )

    # Build model
    encoder = EventSequenceEncoder(enc_config, columns, dur_config)
    loss_fn = PretrainLoss(encoder, enc_config, columns, dur_config, pre_config)

    n_params = sum(p.numel() for p in loss_fn.parameters())
    print(f"  Model parameters: {n_params:,}")

    # Train
    trainer = PretrainTrainer(loss_fn, train_loader, val_loader, pre_config, device)
    best_metrics = trainer.train()

    print("\n=== Training complete ===")
    print(f"Best val loss: {best_metrics.get('loss', 'N/A'):.4f}")

    # Save config alongside checkpoint for reproducibility
    config_path = Path(pre_config.checkpoint_dir) / "config.json"
    with open(config_path, "w") as f:
        json.dump(
            {
                "columns": columns.model_dump(),
                "encoder": enc_config.model_dump(),
                "duration": dur_config.model_dump(),
                "pretrain": pre_config.model_dump(),
            },
            f,
            indent=2,
        )
    print(f"Config saved to {config_path}")


if __name__ == "__main__":
    main()
