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
    left_padding: int | None = None,
    right_padding: int | None = None,
    drift: float = 0.0002,
    volatility: float = 0.008,
    seed: int | None = None,
    left_heavy_prob: float = 0.2,
) -> np.ndarray:
    """Pad a pattern with random market context before and after it."""
    if len(pattern) < 2:
        raise ValueError("pattern must contain at least 2 points")
    if min_pad < 0 or max_pad < 0:
        raise ValueError("min_pad and max_pad must be >= 0")
    if min_pad > max_pad:
        raise ValueError("min_pad must be <= max_pad")

    rng = np.random.default_rng(seed)
    pattern = np.asarray(pattern, dtype=float)

    # Optionally bias left padding to be much longer some fraction of the time.
    if left_padding is not None:
        front_len = int(left_padding)
    else:
        if rng.random() < float(left_heavy_prob):
            front_len = int(rng.integers(max(min_pad, (min_pad + max_pad) // 2), max_pad + 1))
        else:
            front_len = int(rng.integers(min_pad, max_pad + 1))

    back_len = int(right_padding) if right_padding is not None else int(rng.integers(min_pad, max_pad + 1))
    if front_len < 0 or back_len < 0:
        raise ValueError("left_padding and right_padding must be >= 0")

    front = np.array([], dtype=float)
    if front_len > 0:
        front_raw = generate_random_price_path(
            length=front_len + 1,
            start_price=float(pattern[0]),
            drift=drift,
            volatility=volatility,
            seed=int(rng.integers(0, 2**32 - 1)),
        )
        front = front_raw[1:][::-1]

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
    cup_asymmetry: float = 0.0,
    right_lip_offset: float = -0.01,
    recovery_curve: float = 1.0,
    handle_slope: float = 0.0,
    handle_oscillation: float = 0.0,
    with_random_padding: bool = True,
    min_pad: int = 20,
    max_pad: int = 80,
    left_padding: int | None = None,
    right_padding: int | None = None,
    pad_drift: float = 0.0002,
    pad_volatility: float = 0.008,
    seed: int | None = None,
    left_heavy_prob: float = 0.2,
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
    if not (-0.8 < cup_asymmetry < 0.8):
        raise ValueError("cup_asymmetry must be between -0.8 and 0.8")
    if recovery_curve <= 0:
        raise ValueError("recovery_curve must be > 0")
    if handle_oscillation < 0:
        raise ValueError("handle_oscillation must be >= 0")

    cup_bottom = left_peak * (1 - cup_depth)
    right_peak = left_peak * (1 + right_lip_offset)

    left_count = max(2, int(cup_points * (0.5 + 0.25 * cup_asymmetry)))
    right_count = max(2, cup_points - left_count)

    left_profile = np.linspace(1.0, 0.0, left_count) ** max(0.2, 2.0 * (1.0 + cup_asymmetry))
    right_profile = np.linspace(0.0, 1.0, right_count) ** recovery_curve

    left_cup = cup_bottom + (left_peak - cup_bottom) * left_profile
    right_cup = cup_bottom + (right_peak - cup_bottom) * right_profile
    cup_prices = np.concatenate([left_cup, right_cup])

    # Handle: mild pullback then breakout.
    handle_low = right_peak * (1 - handle_depth)
    handle_down = np.linspace(right_peak, handle_low, handle_down_points)
    handle_target = right_peak * (1 + breakout_pct + handle_slope)
    handle_up = np.linspace(handle_low, handle_target, handle_up_points)
    if handle_oscillation > 0:
        handle = np.concatenate([handle_down, handle_up])
        x = np.linspace(0.0, 2.0 * np.pi, len(handle))
        handle = handle + np.sin(x) * handle_oscillation * right_peak
        handle_down = handle[:handle_down_points]
        handle_up = handle[handle_down_points:]

    pattern = np.concatenate([cup_prices, handle_down, handle_up])

    if not with_random_padding:
        return pattern

    return pad_pattern_with_random_context(
        pattern,
        min_pad=min_pad,
        max_pad=max_pad,
        left_padding=left_padding,
        right_padding=right_padding,
        drift=pad_drift,
        volatility=pad_volatility,
        seed=seed,
        left_heavy_prob=left_heavy_prob,
    )
