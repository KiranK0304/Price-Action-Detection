from __future__ import annotations

import numpy as np

from .difficulty import clamp_difficulty, scale_parameter


def blend_pattern_with_randomness(
    pattern: np.ndarray,
    stochastic_process: np.ndarray,
    difficulty: float,
) -> np.ndarray:
    """Interpolate between latent pattern and stochastic trajectory."""
    if len(pattern) != len(stochastic_process):
        raise ValueError("pattern and stochastic_process must have same length")

    d = clamp_difficulty(difficulty)
    w = scale_parameter(d, 0.0, 1.0)

    pattern_centered = pattern - pattern.mean()
    stochastic_centered = stochastic_process - stochastic_process.mean()

    p_std = max(pattern_centered.std(), 1e-12)
    s_std = max(stochastic_centered.std(), 1e-12)

    normalized_pattern = pattern_centered / p_std
    normalized_stochastic = stochastic_centered / s_std

    blended = (1.0 - w) * normalized_pattern + w * normalized_stochastic
    blended = blended - blended.mean()

    return blended
