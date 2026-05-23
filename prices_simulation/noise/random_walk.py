from __future__ import annotations

import numpy as np


def generate_random_walk(length: int, scale: float, seed: int | None = None) -> np.ndarray:
    """Generate a centered random-walk style trajectory."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if scale < 0:
        raise ValueError("scale must be >= 0")

    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, scale, size=length)
    walk = np.cumsum(steps)

    walk = walk - np.linspace(walk[0], walk[-1], num=length)
    walk = walk - walk.mean()
    std = walk.std()
    if std > 1e-12:
        walk = walk / std

    return walk
