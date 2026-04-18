"""Shared utilities for SEAM."""

import hashlib
import random

import numpy as np
import torch


def deterministic_hash(s: str) -> int:
    """Hash a string deterministically using SHA-256."""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def seed_everything(seed: int = 42) -> None:
    """Set seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Auto-detect the best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
