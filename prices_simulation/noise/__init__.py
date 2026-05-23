from __future__ import annotations

import numpy as np
import pandas as pd

from ..ohlc import rebuild_ohlc
from .autocorrelation import generate_autocorrelated_returns
from .blending import blend_pattern_with_randomness
from .brownian import generate_brownian_motion
from .difficulty import clamp_difficulty, get_noise_profile
from .random_walk import generate_random_walk
from .volatility import apply_volatility_clustering, generate_volatility_profile


def apply_stochastic_realism(
    df: pd.DataFrame,
    difficulty: float,
    noise_level: float = 1.0,
    destroy_structure_threshold: float = 0.85,
    seed: int | None = None,
) -> pd.DataFrame:
    """Apply modular stochastic realism to an OHLC frame using master difficulty."""
    d = clamp_difficulty(difficulty)
    profile = get_noise_profile(difficulty=d, noise_level=noise_level)

    close = df["Close"].to_numpy(dtype=float)
    n = len(close)
    close_std = max(close.std(), 1e-12)

    seed_seq = np.random.SeedSequence(seed)
    child = seed_seq.spawn(4)
    s0, s1, s2, s3 = [int(x.generate_state(1)[0]) for x in child]

    rw = generate_random_walk(n, profile.walk_scale, seed=s0)
    bm = generate_brownian_motion(n, profile.brownian_scale, seed=s1)
    ar = generate_autocorrelated_returns(n, profile.ar_phi, profile.ar_scale, seed=s2)

    stochastic = 0.45 * rw + 0.30 * bm + 0.25 * ar
    vol_profile = generate_volatility_profile(n, profile.vol_low, profile.vol_high, profile.vol_smooth, seed=s3)
    stochastic = apply_volatility_clustering(stochastic, vol_profile)

    # At extreme difficulty, push stochastic dominance harder.
    extreme_boost = 1.0
    if d > destroy_structure_threshold:
        excess = (d - destroy_structure_threshold) / max(1e-9, 1.0 - destroy_structure_threshold)
        extreme_boost = 1.0 + 1.5 * excess

    stochastic = stochastic * close_std * extreme_boost
    blended = blend_pattern_with_randomness(close, stochastic, profile.blend_weight)

    # Rescale blended signal back to market-like amplitude around original level.
    out_close = close.mean() + blended * close_std
    return rebuild_ohlc(
        df,
        out_close,
        min_wick_ratio=profile.wick_min,
        max_wick_ratio=profile.wick_max,
        seed=seed,
    )


__all__ = [
    "apply_stochastic_realism",
    "clamp_difficulty",
    "get_noise_profile",
    "generate_random_walk",
    "generate_brownian_motion",
    "generate_autocorrelated_returns",
    "generate_volatility_profile",
    "apply_volatility_clustering",
    "blend_pattern_with_randomness",
]
