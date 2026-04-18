"""Logarithmic inter-event duration binning as described in the GLEAM paper.

Bin boundaries follow: boundary[i] = min_seconds * (scale_factor ** i),
giving 2-5x scaling between consecutive boundaries. This encodes time gaps
from sub-second (rapid clicks) to multi-week (re-engagement) on a compact
discrete scale.
"""

import numpy as np
import pandas as pd

from seam.config import DurationBinConfig


class DurationBinner:
    """Assigns inter-event durations to logarithmic bins.

    Bin 0 is reserved for the first event in a sequence (no prior event)
    and for padding positions. Bins 1..num_bins cover increasing durations.
    """

    def __init__(self, config: DurationBinConfig | None = None):
        if config is None:
            config = DurationBinConfig()
        self.config = config
        self._boundaries = self._build_boundaries()

    def _build_boundaries(self) -> np.ndarray:
        boundaries = []
        val = self.config.min_seconds
        while val < self.config.max_seconds and len(boundaries) < self.config.num_bins:
            boundaries.append(val)
            val *= self.config.scale_factor
        return np.array(boundaries, dtype=np.float64)

    @property
    def boundaries(self) -> np.ndarray:
        """Bin boundary values in seconds."""
        return self._boundaries

    @property
    def num_bins_total(self) -> int:
        """Total number of bins including the reserved bin 0."""
        return len(self._boundaries) + 1

    def compute_durations(self, timestamps: pd.Series) -> np.ndarray:
        """Compute inter-event durations in seconds from a sorted timestamp series.

        The first event gets duration 0.
        """
        ts = pd.to_datetime(timestamps)
        diffs = ts.diff().dt.total_seconds().fillna(0.0).values
        return np.maximum(diffs, 0.0)

    def bin_durations(self, durations_seconds: np.ndarray) -> np.ndarray:
        """Assign each duration to its logarithmic bin index.

        Returns bin indices where 0 = first event / no duration,
        and 1..N map to increasing duration ranges.
        """
        # searchsorted gives 0 for values < boundaries[0], which maps to bin 1
        # We add 1 so that bin 0 stays reserved for first-event / padding
        indices = np.searchsorted(self._boundaries, durations_seconds, side="right")
        # First event (duration == 0) stays at bin 0
        indices[durations_seconds == 0.0] = 0
        return indices.astype(np.int64)
