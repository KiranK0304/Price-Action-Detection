from __future__ import annotations

import numpy as np


def generate_brownian_motion(length: int, scale: float, seed: int | None = None) -> np.ndarray:
    """Generate smooth Brownian-like stochastic movement."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if scale < 0:
        raise ValueError("scale must be >= 0")

    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, scale, size=length)
    brownian = np.cumsum(increments)

    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    brownian = np.convolve(brownian, kernel, mode="same")

    brownian = brownian - np.linspace(brownian[0], brownian[-1], num=length)
    brownian = brownian - brownian.mean()
    std = brownian.std()
    if std > 1e-12:
        brownian = brownian / std

    return brownian
