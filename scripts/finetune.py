"""CLI entry point for SEAM fine-tuning on downstream tasks.

Usage:
    uv run python -m scripts.finetune --checkpoint checkpoints/best.pt \
        --task next_event --data "Motiflix extended.parquet"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from seam.config import (
    ColumnConfig,
    DownstreamConfig,
    DurationBinConfig,
    EncoderConfig,
    PretrainConfig,
)
from seam.dataset import EventSequenceDataset, create_dataloaders
from seam.downstream.finetune import FineTuneTrainer, build_head
from seam.encoder import EventSequenceEncoder
from seam.pretrain.objectives import PretrainLoss
from seam.utils import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser(description="SEAM Fine-tuning")
    parser.add_argument("--checkpoint", required=True, help="Path to pretrained checkpoint")
    parser.add_argument("--task", required=True, choices=["next_event", "churn", "retention"])
    parser.add_argument("--data", required=True, help="Path to parquet data")
    parser.add_argument("--config", default=None, help="JSON config file")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-encoder", action="store_true", default=True)
    args = parser.parse_args()

    seed_everything(42)
    device = get_device()

    # Load config
    config_path = args.config
    if config_path is None:
        config_path = Path(args.checkpoint).parent / "config.json"
    overrides = {}
    if Path(config_path).exists():
        with open(config_path) as f:
            overrides = json.load(f)

    columns = ColumnConfig(**overrides.get("columns", {}))
    enc_config = EncoderConfig(**overrides.get("encoder", {}))
    dur_config = DurationBinConfig(**overrides.get("duration", {}))
    pre_config = PretrainConfig(**overrides.get("pretrain", {}))
    rename_columns = overrides.get("rename_columns", None)
    ds_config = DownstreamConfig(
        task=args.task, epochs=args.epochs, freeze_encoder=args.freeze_encoder
    )

    # Load pretrained model
    encoder = EventSequenceEncoder(enc_config, columns, dur_config)
    loss_fn = PretrainLoss(encoder, enc_config, columns, dur_config, pre_config)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    loss_fn.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded pretrained encoder from {args.checkpoint}")

    # Build downstream head
    head = build_head(args.task, enc_config)
    print(f"Task: {args.task}, Head params: {sum(p.numel() for p in head.parameters()):,}")

    # Load data
    dataset = EventSequenceDataset.from_parquet(
        args.data, columns, dur_config,
        max_seq_len=pre_config.max_seq_len,
        vocab_size=enc_config.vocab_size,
        rename_columns=rename_columns,
    )
    train_loader, val_loader = create_dataloaders(dataset, pre_config)
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")

    # Fine-tune
    trainer = FineTuneTrainer(
        encoder, head, train_loader, val_loader, ds_config, enc_config, device
    )
    best_val = trainer.train()
    print(f"\nBest val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
