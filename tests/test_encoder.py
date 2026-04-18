"""Tests for the batch-capable encoder."""

import torch

from seam.config import ColumnConfig, EncoderConfig
from seam.encoder import EventEncoder, EventSequenceEncoder


def _make_dummy_batch(
    batch_size: int = 2, seq_len: int = 8, num_cat: int = 3, num_num: int = 2
) -> dict[str, torch.Tensor]:
    return {
        "categorical_ids": torch.randint(1, 9999, (batch_size, seq_len, num_cat)),
        "numeric_values": torch.randn(batch_size, seq_len, num_num),
        "duration_bins": torch.randint(0, 20, (batch_size, seq_len)),
        "padding_mask": torch.zeros(batch_size, seq_len, dtype=torch.bool),
    }


def test_event_encoder_output_shape():
    cols = ColumnConfig(categorical=["a", "b", "c"], numeric=["x", "y"], temporal=[])
    config = EncoderConfig(embedding_dim=64, num_heads=2)
    encoder = EventEncoder(config, cols)

    batch = _make_dummy_batch(batch_size=2, seq_len=8, num_cat=3, num_num=2)
    output = encoder(**batch)
    assert output.shape == (2, 8, 64)


def test_sequence_encoder_output_shape():
    cols = ColumnConfig(categorical=["a", "b", "c"], numeric=["x", "y"], temporal=[])
    config = EncoderConfig(embedding_dim=64, num_heads=2, num_layers=1)
    encoder = EventSequenceEncoder(config, cols)

    batch = _make_dummy_batch(batch_size=2, seq_len=8, num_cat=3, num_num=2)
    output = encoder(**batch)
    assert output.shape == (2, 8, 64)


def test_padding_mask_zeros_output():
    cols = ColumnConfig(categorical=["a"], numeric=["x"], temporal=[])
    config = EncoderConfig(embedding_dim=32, num_heads=2, num_layers=1)
    encoder = EventSequenceEncoder(config, cols)

    batch = _make_dummy_batch(batch_size=1, seq_len=4, num_cat=1, num_num=1)
    # Pad the last 2 positions
    batch["padding_mask"][0, 2:] = True
    output = encoder(**batch)
    # Padded positions should be zero
    assert (output[0, 2:] == 0.0).all()


def test_causal_masking():
    """Changing a later event should not affect earlier embeddings."""
    cols = ColumnConfig(categorical=["a"], numeric=["x"], temporal=[])
    config = EncoderConfig(embedding_dim=32, num_heads=2, num_layers=1, dropout=0.0)
    encoder = EventSequenceEncoder(config, cols)
    encoder.eval()

    batch1 = _make_dummy_batch(batch_size=1, seq_len=4, num_cat=1, num_num=1)
    batch2 = {k: v.clone() for k, v in batch1.items()}
    # Change event at position 3
    batch2["categorical_ids"][0, 3, 0] = 999

    with torch.no_grad():
        out1 = encoder(**batch1)
        out2 = encoder(**batch2)

    # Positions 0-2 should be identical
    torch.testing.assert_close(out1[0, :3], out2[0, :3])
    # Position 3 should differ
    assert not torch.allclose(out1[0, 3], out2[0, 3])
