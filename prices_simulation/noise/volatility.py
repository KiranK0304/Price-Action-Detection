from __future__ import annotations

import numpy as np


def generate_volatility_profile(
    length: int,
    low: float,
    high: float,
    smooth_window: int,
    seed: int | None = None,
) -> np.ndarray:
    """Generate smooth volatility regimes between low and high multipliers."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if not (0 < low <= high):
        raise ValueError("volatility bounds must satisfy 0 < low <= high")

    rng = np.random.default_rng(seed)
    base = rng.uniform(low, high, size=length)

    window = max(3, int(smooth_window))
    kernel = np.ones(window, dtype=float) / window
    smooth = np.convolve(base, kernel, mode="same")

    return np.clip(smooth, low, high)


def apply_volatility_clustering(signal: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """Scale a stochastic signal by a smooth volatility profile."""
    if len(signal) != len(profile):
        raise ValueError("signal and profile must have same length")
    return signal * profile
