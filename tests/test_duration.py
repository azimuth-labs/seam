"""Tests for duration binning."""

import numpy as np
import pandas as pd

from seam.config import DurationBinConfig
from seam.duration import DurationBinner


def test_boundaries_are_logarithmic():
    config = DurationBinConfig(num_bins=10, min_seconds=1.0, scale_factor=2.0)
    binner = DurationBinner(config)
    boundaries = binner.boundaries
    # Each boundary should be ~2x the previous
    ratios = boundaries[1:] / boundaries[:-1]
    np.testing.assert_allclose(ratios, 2.0, atol=1e-10)


def test_first_event_gets_bin_zero():
    binner = DurationBinner()
    ts = pd.Series(pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:01:00"]))
    durations = binner.compute_durations(ts)
    bins = binner.bin_durations(durations)
    assert bins[0] == 0


def test_increasing_durations_get_increasing_bins():
    binner = DurationBinner()
    durations = np.array([0.0, 0.5, 5.0, 60.0, 3600.0, 86400.0])
    bins = binner.bin_durations(durations)
    # After the first zero, bins should be non-decreasing
    assert all(bins[i] <= bins[i + 1] for i in range(1, len(bins) - 1))


def test_num_bins_total():
    config = DurationBinConfig(num_bins=32)
    binner = DurationBinner(config)
    # num_bins_total includes the reserved bin 0
    assert binner.num_bins_total == len(binner.boundaries) + 1
