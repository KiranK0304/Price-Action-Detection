from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import CupHandleParameterRanges, CupHandleSampleConfig
from .generators import generate_cup_and_handle_path
from .noise import apply_stochastic_realism
from .ohlc import add_time_index, prices_to_ohlc
from .perturbations import apply_structural_perturbations


def _spawn_seeds(seed: int | None, count: int) -> list[int]:
    seed_seq = np.random.SeedSequence(seed)
    return [int(s.generate_state(1)[0]) for s in seed_seq.spawn(count)]


def _with_length(config: CupHandleSampleConfig, length: int | None) -> CupHandleSampleConfig:
    if length is None:
        return config

    pattern_len = config.cup_width + config.handle_width
    if pattern_len >= length:
        raise ValueError("length must be greater than cup_width + handle_width")

    right_padding = length - pattern_len - config.left_padding
    if right_padding < 0:
        raise ValueError("left_padding leaves no room for requested length")

    return replace(config, right_padding=right_padding)


def _validate_config(config: CupHandleSampleConfig) -> None:
    if config.cup_width < 20:
        raise ValueError("cup_width must be >= 20")
    if config.handle_width < 10:
        raise ValueError("handle_width must be >= 10")
    if config.left_padding < 0 or config.right_padding < 0:
        raise ValueError("left_padding and right_padding must be >= 0")


def generate_cup_handle_sample(
    length: int | None = None,
    difficulty: float = 0.3,
    seed: int | None = None,
    cup_width: int = 180,
    cup_depth: float = 0.22,
    handle_width: int = 48,
    handle_depth: float = 0.08,
    left_padding: int = 40,
    right_padding: int = 60,
    left_peak: float = 120.0,
    breakout_pct: float = 0.04,
    cup_asymmetry: float = 0.0,
    right_lip_offset: float = -0.01,
    recovery_curve: float = 1.0,
    handle_slope: float = 0.0,
    handle_oscillation: float = 0.0,
    pad_drift: float = 0.0002,
    pad_volatility: float = 0.008,
    left_heavy_prob: float = 0.2,
    noise_level: float = 1.0,
    wick_scale: float = 0.01,
    start: str = "2025-01-01",
    freq: str = "D",
    use_structural_perturbation: bool = True,
    use_stochastic_realism: bool = True,
) -> dict[str, object]:
    """Generate one fully controlled Phase 1 cup-and-handle sample."""
    config = CupHandleSampleConfig(
        difficulty=difficulty,
        noise_level=noise_level,
        cup_width=cup_width,
        cup_depth=cup_depth,
        handle_width=handle_width,
        handle_depth=handle_depth,
        left_padding=left_padding,
        right_padding=right_padding,
        left_peak=left_peak,
        breakout_pct=breakout_pct,
        cup_asymmetry=cup_asymmetry,
        right_lip_offset=right_lip_offset,
        recovery_curve=recovery_curve,
        handle_slope=handle_slope,
        handle_oscillation=handle_oscillation,
        pad_drift=pad_drift,
        pad_volatility=pad_volatility,
        wick_scale=wick_scale,
        start=start,
        freq=freq,
        use_structural_perturbation=use_structural_perturbation,
        use_stochastic_realism=use_stochastic_realism,
    )
    config = _with_length(config, length)
    _validate_config(config)
    s_pattern, s_ohlc, s_struct, s_noise = _spawn_seeds(seed, 4)

    down_points = max(5, config.handle_width // 2)
    up_points = max(5, config.handle_width - down_points)
    base_signal = generate_cup_and_handle_path(
        cup_points=config.cup_width,
        handle_down_points=down_points,
        handle_up_points=up_points,
        left_peak=config.left_peak,
        cup_depth=config.cup_depth,
        handle_depth=config.handle_depth,
        breakout_pct=config.breakout_pct,
        cup_asymmetry=config.cup_asymmetry,
        right_lip_offset=config.right_lip_offset,
        recovery_curve=config.recovery_curve,
        handle_slope=config.handle_slope,
        handle_oscillation=config.handle_oscillation,
        with_random_padding=True,
        left_padding=config.left_padding,
        right_padding=config.right_padding,
        pad_drift=config.pad_drift,
        pad_volatility=config.pad_volatility,
        seed=s_pattern,
        left_heavy_prob=left_heavy_prob,
    )

    ohlc = add_time_index(prices_to_ohlc(base_signal, wick_scale=config.wick_scale, seed=s_ohlc), config.start, config.freq)
    if config.use_structural_perturbation:
        ohlc = apply_structural_perturbations(ohlc, difficulty=config.difficulty, noise_level=config.noise_level, seed=s_struct)
    if config.use_stochastic_realism:
        ohlc = apply_stochastic_realism(ohlc, difficulty=config.difficulty, noise_level=config.noise_level, seed=s_noise)

    return {
        "ohlc": ohlc,
        "latent_signal": ohlc["Close"].to_numpy(dtype=float),
        "base_latent_signal": base_signal,
        "difficulty": config.difficulty,
        "parameters": config.to_dict(),
        "metadata": {"seed": seed, "length": len(ohlc), "pattern": "cup_and_handle"},
    }


def generate_random_cup_handle_sample(
    difficulty: float | None = None,
    seed: int | None = None,
    ranges: CupHandleParameterRanges | None = None,
    **overrides: object,
) -> dict[str, object]:
    """Generate one randomized but reproducible cup-and-handle sample."""
    rng = np.random.default_rng(seed)
    ranges = ranges or CupHandleParameterRanges()
    params = {
        "difficulty": ranges.difficulty.sample_float(rng) if difficulty is None else difficulty,
        "seed": seed,
        "noise_level": ranges.noise_level.sample_float(rng),
        "cup_width": ranges.cup_width.sample_int(rng),
        "cup_depth": ranges.cup_depth.sample_float(rng),
        "handle_width": ranges.handle_width.sample_int(rng),
        "handle_depth": ranges.handle_depth.sample_float(rng),
        "left_padding": ranges.left_padding.sample_int(rng),
        "right_padding": ranges.right_padding.sample_int(rng),
        "left_peak": ranges.left_peak.sample_float(rng),
        "breakout_pct": ranges.breakout_pct.sample_float(rng),
        "cup_asymmetry": ranges.cup_asymmetry.sample_float(rng),
        "right_lip_offset": ranges.right_lip_offset.sample_float(rng),
        "recovery_curve": ranges.recovery_curve.sample_float(rng),
        "handle_slope": ranges.handle_slope.sample_float(rng),
        "handle_oscillation": ranges.handle_oscillation.sample_float(rng),
        "pad_volatility": ranges.pad_volatility.sample_float(rng),
    }
    params.update(overrides)
    return generate_cup_handle_sample(**params)
