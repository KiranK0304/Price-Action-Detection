import numpy as np


def generate_random_price_path(
    length: int = 228,
    start_price: float = 100.0,
    drift: float = 0.0003,
    volatility: float = 0.015,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a random close-price path using a geometric random walk."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if start_price <= 0:
        raise ValueError("start_price must be > 0")
    if volatility <= 0:
        raise ValueError("volatility must be > 0")

    rng = np.random.default_rng(seed)

    # Log returns keep the path strictly positive after exponentiation.
    log_returns = rng.normal(loc=drift, scale=volatility, size=length - 1)
    path = np.empty(length, dtype=float)
    path[0] = start_price

    for i in range(1, length):
        path[i] = path[i - 1] * np.exp(log_returns[i - 1])

    return path


def pad_pattern_with_random_context(
    pattern: np.ndarray,
    min_pad: int = 20,
    max_pad: int = 80,
    drift: float = 0.0002,
    volatility: float = 0.008,
    seed: int | None = None,
) -> np.ndarray:
    """Pad a pattern with random candles before and after using random lengths."""
    if len(pattern) < 2:
        raise ValueError("pattern must contain at least 2 points")
    if min_pad < 0 or max_pad < 0:
        raise ValueError("min_pad and max_pad must be >= 0")
    if min_pad > max_pad:
        raise ValueError("min_pad must be <= max_pad")

    rng = np.random.default_rng(seed)
    pattern = np.asarray(pattern, dtype=float)

    front_len = int(rng.integers(min_pad*8, max_pad*8 + 1)) 
    back_len = int(rng.integers(min_pad, max_pad + 1)) //4

    front = np.array([], dtype=float)
    if front_len > 0:
        front_raw = generate_random_price_path(
            length=front_len,
            start_price=float(pattern[0]),
            drift=drift,
            volatility=volatility,
            seed=int(rng.integers(0, 2**32 - 1)),
        )
        front = front_raw[:-1]

    back = np.array([], dtype=float)
    if back_len > 0:
        back_raw = generate_random_price_path(
            length=back_len + 1,
            start_price=float(pattern[-1]),
            drift=drift,
            volatility=volatility,
            seed=int(rng.integers(0, 2**32 - 1)),
        )
        back = back_raw[1:]

    return np.concatenate([front, pattern, back])


def generate_cup_and_handle_path(
    cup_points: int = 180,
    handle_down_points: int = 24,
    handle_up_points: int = 24,
    left_peak: float = 120.0,
    cup_depth: float = 0.22,
    handle_depth: float = 0.08,
    breakout_pct: float = 0.04,
    with_random_padding: bool = True,
    min_pad: int = 20,
    max_pad: int = 80,
    pad_drift: float = 0.0002,
    pad_volatility: float = 0.008,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a synthetic close-price path that contains a cup-and-handle pattern."""
    if cup_points < 20:
        raise ValueError("cup_points must be >= 20")
    if handle_down_points < 5 or handle_up_points < 5:
        raise ValueError("handle points must be >= 5")
    if left_peak <= 0:
        raise ValueError("left_peak must be > 0")
    if not (0 < cup_depth < 1):
        raise ValueError("cup_depth must be between 0 and 1")
    if not (0 < handle_depth < 1):
        raise ValueError("handle_depth must be between 0 and 1")

    # Cup: U-shape from left peak, down to bottom, back near right peak.
    x_cup = np.linspace(-1.0, 1.0, cup_points)
    cup_profile = x_cup**2
    cup_bottom = left_peak * (1 - cup_depth)
    cup_prices = cup_bottom + (left_peak - cup_bottom) * cup_profile

    # Ensure right side returns close to peak (slightly lower than left peak).
    right_peak = left_peak * (1 - 0.01)
    cup_prices[-1] = right_peak

    # Handle: mild pullback then breakout.
    handle_low = right_peak * (1 - handle_depth)
    handle_down = np.linspace(right_peak, handle_low, handle_down_points)
    handle_up = np.linspace(handle_low, right_peak * (1 + breakout_pct), handle_up_points)

    pattern = np.concatenate([cup_prices, handle_down, handle_up])

    if not with_random_padding:
        return pattern

    return pad_pattern_with_random_context(
        pattern,
        min_pad=min_pad,
        max_pad=max_pad,
        drift=pad_drift,
        volatility=pad_volatility,
        seed=seed,
    )

# a = generate_cup_and_handle_path()
# b = generate_random_price_path()

# print(a.shape, b.shape)
# c = np.add(a,b)
# print('c', c.shape)

# import mplfinance as mpf
# import pandas as pd
# from visualization import plot_ohlc
# plot_ohlc(c)
