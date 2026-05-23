from __future__ import annotations

import numpy as np


def generate_autocorrelated_returns(
    length: int,
    phi: float,
    scale: float,
    seed: int | None = None,
) -> np.ndarray:
    """Generate AR(1)-style correlated returns and cumulative trajectory."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if not (-0.99 < phi < 0.99):
        raise ValueError("phi must be between -0.99 and 0.99")
    if scale < 0:
        raise ValueError("scale must be >= 0")

    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, scale, size=length)
    returns = np.zeros(length, dtype=float)

    for i in range(1, length):
        returns[i] = phi * returns[i - 1] + eps[i]

    signal = np.cumsum(returns)
    signal = signal - signal.mean()
    std = signal.std()
    if std > 1e-12:
        signal = signal / std

    return signal
