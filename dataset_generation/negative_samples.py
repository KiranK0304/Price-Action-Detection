from __future__ import annotations

from typing import Any

import numpy as np

from prices_simulation.generators import generate_cup_and_handle_path, generate_random_price_path
from prices_simulation.noise import apply_stochastic_realism
from prices_simulation.ohlc import add_time_index, prices_to_ohlc

_NEGATIVE_TYPES = (
    "random_walk",
    "trend_pullback",
    "random_reversal",
    "noisy_valley",
    "partial_cup",
    "broken_cup",
)


def _random_walk_negative(length: int, rng: np.random.Generator, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    drift = float(rng.uniform(-0.0005, 0.0008))
    volatility = float(rng.uniform(0.004, 0.02))
    start_price = float(rng.uniform(80.0, 140.0))
    close = generate_random_price_path(
        length=length,
        start_price=start_price,
        drift=drift,
        volatility=volatility,
        seed=seed,
    )
    return close, {"generator": "random_walk", "drift": drift, "volatility": volatility, "start_price": start_price}


def _trend_pullback_negative(length: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    start_price = float(rng.uniform(90.0, 130.0))
    trend = np.linspace(start_price, start_price * float(rng.uniform(1.03, 1.18)), num=length)
    pullback_center = int(rng.integers(max(10, length // 3), max(11, 2 * length // 3)))
    pullback_width = int(rng.integers(max(8, length // 12), max(9, length // 5)))
    pullback_depth = start_price * float(rng.uniform(0.01, 0.08))

    x = np.arange(length)
    pullback = np.exp(-0.5 * ((x - pullback_center) / max(1, pullback_width / 3)) ** 2)
    noise = rng.normal(0.0, start_price * rng.uniform(0.001, 0.006), size=length)

    close = trend - pullback * pullback_depth + noise
    close = np.clip(close, 1e-6, None)
    return close.astype(float), {
        "generator": "trend_pullback",
        "start_price": start_price,
        "pullback_center": pullback_center,
        "pullback_width": pullback_width,
        "pullback_depth": float(pullback_depth),
    }


def _random_reversal_negative(length: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    pivot = int(rng.integers(max(12, length // 4), max(13, 3 * length // 4)))
    start_price = float(rng.uniform(85.0, 145.0))
    rise = np.linspace(start_price, start_price * float(rng.uniform(1.04, 1.2)), num=pivot, endpoint=False)
    fall = np.linspace(rise[-1], rise[-1] * float(rng.uniform(0.85, 0.98)), num=length - pivot)
    close = np.concatenate([rise, fall])
    close += rng.normal(0.0, start_price * rng.uniform(0.001, 0.008), size=length)
    close = np.clip(close, 1e-6, None)
    return close.astype(float), {"generator": "random_reversal", "pivot": pivot, "start_price": start_price}


def _noisy_valley_negative(length: int, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    start_price = float(rng.uniform(90.0, 125.0))
    x = np.linspace(-1.0, 1.0, num=length)
    depth = float(rng.uniform(0.03, 0.18))
    skew = float(rng.uniform(-0.5, 0.5))

    valley = start_price * (1.0 - depth * (1.0 - x**2))
    valley += start_price * 0.03 * skew * x
    valley += rng.normal(0.0, start_price * rng.uniform(0.0015, 0.01), size=length)

    # Intentionally prevent breakout-like right-edge dominance.
    valley[-max(4, length // 8):] *= float(rng.uniform(0.96, 0.995))
    close = np.clip(valley, 1e-6, None)
    return close.astype(float), {"generator": "noisy_valley", "start_price": start_price, "depth": depth, "skew": skew}


def _partial_cup_negative(length: int, rng: np.random.Generator, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    cup_points = int(rng.integers(max(24, length // 3), max(25, length - 8)))
    base = generate_cup_and_handle_path(
        cup_points=cup_points,
        handle_down_points=5,
        handle_up_points=5,
        left_peak=float(rng.uniform(90.0, 130.0)),
        cup_depth=float(rng.uniform(0.06, 0.2)),
        handle_depth=float(rng.uniform(0.01, 0.03)),
        breakout_pct=float(rng.uniform(-0.05, -0.01)),
        with_random_padding=False,
        seed=seed,
    )
    keep = int(rng.integers(max(12, len(base) // 2), len(base)))
    truncated = base[:keep]

    if len(truncated) < length:
        tail = np.linspace(truncated[-1], truncated[-1] * float(rng.uniform(0.96, 1.02)), num=length - len(truncated))
        close = np.concatenate([truncated, tail])
    else:
        close = truncated[:length]

    close += rng.normal(0.0, np.mean(close) * rng.uniform(0.001, 0.006), size=length)
    close = np.clip(close, 1e-6, None)
    return close.astype(float), {"generator": "partial_cup", "cup_points": cup_points, "kept_points": keep}


def _broken_cup_negative(length: int, rng: np.random.Generator, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    cup_points = max(30, length - 20)
    handle_down = int(rng.integers(6, 14))
    handle_up = int(rng.integers(6, 14))
    base = generate_cup_and_handle_path(
        cup_points=cup_points,
        handle_down_points=handle_down,
        handle_up_points=handle_up,
        left_peak=float(rng.uniform(95.0, 135.0)),
        cup_depth=float(rng.uniform(0.08, 0.25)),
        handle_depth=float(rng.uniform(0.02, 0.12)),
        breakout_pct=float(rng.uniform(-0.08, 0.01)),
        with_random_padding=False,
        seed=seed,
    )

    close = base[:length].copy()
    if len(close) < length:
        close = np.pad(close, (0, length - len(close)), mode="edge")

    # Break pattern by injecting sharp discontinuity and late sell-off.
    jump_idx = int(rng.integers(max(10, length // 3), max(11, 4 * length // 5)))
    jump_scale = float(rng.uniform(0.03, 0.15))
    close[jump_idx:] *= 1.0 + jump_scale * rng.choice([-1.0, 1.0])
    close[-max(6, length // 10):] *= float(rng.uniform(0.86, 0.98))
    close += rng.normal(0.0, np.mean(close) * rng.uniform(0.001, 0.009), size=length)
    close = np.clip(close, 1e-6, None)

    return close.astype(float), {"generator": "broken_cup", "jump_idx": jump_idx, "jump_scale": jump_scale}


def _build_negative_close(length: int, seed: int, negative_type: str | None = None) -> tuple[np.ndarray, str, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    kind = negative_type or str(rng.choice(_NEGATIVE_TYPES))

    if kind == "random_walk":
        close, params = _random_walk_negative(length, rng, seed)
    elif kind == "trend_pullback":
        close, params = _trend_pullback_negative(length, rng)
    elif kind == "random_reversal":
        close, params = _random_reversal_negative(length, rng)
    elif kind == "noisy_valley":
        close, params = _noisy_valley_negative(length, rng)
    elif kind == "partial_cup":
        close, params = _partial_cup_negative(length, rng, seed)
    elif kind == "broken_cup":
        close, params = _broken_cup_negative(length, rng, seed)
    else:
        raise ValueError(f"unknown negative_type: {kind}")

    return close, kind, params


def generate_negative_sample(
    *,
    sequence_length: int,
    seed: int,
    start: str = "2025-01-01",
    freq: str = "D",
    negative_type: str | None = None,
) -> dict[str, Any]:
    """Generate one hard-negative OHLC sample for binary classification."""
    if sequence_length < 20:
        raise ValueError("sequence_length must be >= 20")

    close, chosen_type, neg_params = _build_negative_close(sequence_length, seed, negative_type)
    wick_scale = float(np.random.default_rng(seed + 17).uniform(0.004, 0.016))
    ohlc = prices_to_ohlc(close, wick_scale=wick_scale, seed=seed + 23)
    ohlc = add_time_index(ohlc, start=start, freq=freq)

    difficulty = float(np.random.default_rng(seed + 29).uniform(0.35, 0.9))
    noise_level = float(np.random.default_rng(seed + 31).uniform(0.8, 1.8))
    ohlc = apply_stochastic_realism(
        ohlc,
        difficulty=difficulty,
        noise_level=noise_level,
        destroy_structure_threshold=0.85,
        seed=seed + 37,
    )

    return {
        "ohlc": ohlc,
        "latent_signal": ohlc["Close"].to_numpy(dtype=float),
        "base_latent_signal": close,
        "difficulty": difficulty,
        "parameters": {
            "negative_type": chosen_type,
            "sequence_length": sequence_length,
            "wick_scale": wick_scale,
            "noise_level": noise_level,
            **neg_params,
        },
        "metadata": {
            "seed": seed,
            "length": len(ohlc),
            "pattern": "non_cup_handle",
            "negative_type": chosen_type,
        },
    }


def available_negative_types() -> tuple[str, ...]:
    return _NEGATIVE_TYPES
