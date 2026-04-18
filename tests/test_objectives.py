"""Tests for pretraining objectives."""

import torch

from seam.config import (
    ColumnConfig,
    DurationBinConfig,
    EncoderConfig,
    PretrainConfig,
)
from seam.encoder import EventSequenceEncoder
from seam.pretrain.objectives import (
    DurationPrediction,
    MaskedEventModeling,
    MultiHorizonForecasting,
    PretrainLoss,
)


def _make_batch(
    batch_size: int = 2,
    seq_len: int = 16,
    num_cat: int = 2,
    num_num: int = 2,
):
    """Create a synthetic batch."""
    return {
        "categorical_ids": torch.randint(1, 999, (batch_size, seq_len, num_cat)),
        "numeric_values": torch.randn(batch_size, seq_len, num_num),
        "duration_bins": torch.randint(0, 20, (batch_size, seq_len)),
        "padding_mask": torch.zeros(batch_size, seq_len, dtype=torch.bool),
        "timestamps": torch.arange(seq_len).float().unsqueeze(0).expand(batch_size, -1) * 60.0,
        "event_name_ids": torch.randint(1, 999, (batch_size, seq_len)),
        "seq_len": torch.full((batch_size,), seq_len, dtype=torch.long),
    }


COLS = ColumnConfig(categorical=["a", "b"], numeric=["x", "y"], temporal=[])
ENC_CFG = EncoderConfig(embedding_dim=32, num_heads=2, num_layers=1)
DUR_CFG = DurationBinConfig(num_bins=20)
PRE_CFG = PretrainConfig(
    forecast_horizons=[5, 30],
    mem_mask_prob=0.3,
    batch_size=2,
)


def test_mem_mask_creation():
    mem = MaskedEventModeling(ENC_CFG, COLS, DUR_CFG)
    pad = torch.zeros(2, 16, dtype=torch.bool)
    positions, types = mem.create_masks(2, 16, pad, 0.15)
    # At least one mask per sequence
    assert positions[0].any()
    assert positions[1].any()
    # Types are in {0, 1, 2}
    assert (types >= 0).all() and (types <= 2).all()


def test_mem_loss_is_positive():
    mem = MaskedEventModeling(ENC_CFG, COLS, DUR_CFG)
    batch = _make_batch()
    pad = batch["padding_mask"]
    positions, _ = mem.create_masks(2, 16, pad, 0.3)
    # Fake sequence embeddings
    seq_embs = torch.randn(2, 16, 32, requires_grad=True)
    losses = mem.compute_loss(
        seq_embs, positions,
        batch["categorical_ids"], batch["numeric_values"], batch["duration_bins"],
    )
    assert losses["mem_loss"].item() > 0


def test_mhf_targets_and_loss():
    mhf = MultiHorizonForecasting(ENC_CFG, PRE_CFG)
    event_embs = torch.randn(2, 16, 32)
    # Timestamps: one event per minute
    timestamps = torch.arange(16).float().unsqueeze(0).expand(2, -1) * 60.0
    pad = torch.zeros(2, 16, dtype=torch.bool)

    targets = mhf.compute_targets(event_embs, timestamps, pad)
    assert "h_5" in targets
    assert "h_30" in targets

    seq_embs = torch.randn(2, 16, 32, requires_grad=True)
    losses = mhf.compute_loss(seq_embs, targets)
    assert "mhf_loss" in losses
    assert losses["mhf_loss"].item() >= 0


def test_duration_prediction_loss():
    dur = DurationPrediction(ENC_CFG, DUR_CFG)
    seq_embs = torch.randn(2, 16, 32, requires_grad=True)
    dur_bins = torch.randint(0, 20, (2, 16))
    pad = torch.zeros(2, 16, dtype=torch.bool)

    losses = dur.compute_loss(seq_embs, dur_bins, pad)
    assert losses["dur_loss"].item() > 0


def test_pretrain_loss_end_to_end():
    encoder = EventSequenceEncoder(ENC_CFG, COLS, DUR_CFG)
    loss_fn = PretrainLoss(encoder, ENC_CFG, COLS, DUR_CFG, PRE_CFG)

    batch = _make_batch()
    result = loss_fn(batch)

    assert "loss" in result
    assert result["loss"].item() > 0
    assert result["loss"].requires_grad

    # Verify gradients flow
    result["loss"].backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in encoder.parameters()
    )
    assert has_grad, "Gradients should flow to encoder parameters"
