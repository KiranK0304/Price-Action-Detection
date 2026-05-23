from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoiseProfile:
    """Difficulty-scaled controls for stochastic realism modules."""

    blend_weight: float
    walk_scale: float
    brownian_scale: float
    ar_scale: float
    ar_phi: float
    vol_low: float
    vol_high: float
    vol_smooth: int
    wick_min: float
    wick_max: float


def clamp_difficulty(difficulty: float) -> float:
    """Clamp difficulty into normalized [0, 1] range."""
    return float(np.clip(difficulty, 0.0, 1.0))


def scale_parameter(difficulty: float, min_value: float, max_value: float) -> float:
    """Linear interpolation controlled by normalized difficulty."""
    d = clamp_difficulty(difficulty)
    return min_value + d * (max_value - min_value)


def get_noise_profile(difficulty: float, noise_level: float = 1.0) -> NoiseProfile:
    """Return centralized realism controls derived from difficulty."""
    d = clamp_difficulty(difficulty)
    nlevel = max(0.0, float(noise_level))

    return NoiseProfile(
        blend_weight=scale_parameter(d, 0.02, 0.97),
        walk_scale=scale_parameter(d, 0.0005, 0.028) * nlevel,
        brownian_scale=scale_parameter(d, 0.0004, 0.022) * nlevel,
        ar_scale=scale_parameter(d, 0.0003, 0.018) * nlevel,
        ar_phi=scale_parameter(d, 0.20, 0.88),
        vol_low=scale_parameter(d, 0.85, 0.55),
        vol_high=scale_parameter(d, 1.10, 2.50),
        vol_smooth=int(round(scale_parameter(d, 35, 7))),
        wick_min=scale_parameter(d, 0.0015, 0.0010),
        wick_max=scale_parameter(d, 0.0080, 0.0180),
    )
