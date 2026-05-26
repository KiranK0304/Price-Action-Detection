import numpy as np
import pandas as pd

from .utils import validate_ohlc_df


def prices_to_ohlc(
    close_prices: np.ndarray,
    wick_scale: float = 0.01,
    seed: int | None = None,
) -> pd.DataFrame:
    """Convert a close-price path into OHLC candles."""
    if len(close_prices) < 2:
        raise ValueError("close_prices must contain at least 2 points")
    if wick_scale <= 0:
        raise ValueError("wick_scale must be > 0")

    rng = np.random.default_rng(seed)
    close_base = np.asarray(close_prices, dtype=float)

    # Local movement drives volatility-aware texture.
    local_move = np.abs(np.diff(close_base, prepend=close_base[0]))
    move_baseline = np.maximum(1e-12, np.median(local_move) + 1e-12)
    move_factor = 1.0 + np.minimum(3.0, local_move / move_baseline)

    # Smooth volatility profile to create clustered intensity.
    raw_vol = rng.uniform(0.7, 1.3, size=len(close_base))
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
    vol_cluster = np.convolve(raw_vol, kernel, mode="same")

    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []

    price_floor = max(1e-6, 0.2 * np.min(close_base))
    previous_close = float(close_base[0])

    for i, target_close in enumerate(close_base):
        target_close = float(target_close)
        base_scale = max(1e-6, abs(target_close))
        candle_scale = wick_scale * base_scale * move_factor[i] * vol_cluster[i]

        # Small body randomization keeps continuity but avoids rigid chaining.
        open_jitter = rng.normal(0.0, 0.12 * candle_scale)
        close_jitter = rng.normal(0.0, 0.08 * candle_scale)

        open_price = max(price_floor, previous_close + open_jitter)
        close_price = max(price_floor, target_close + close_jitter)

        # Independent wick generation removes unrealistic symmetry.
        upper_wick = abs(rng.normal(0.0, 0.55 * candle_scale)) + rng.uniform(0.0, 0.15 * candle_scale)
        lower_wick = abs(rng.normal(0.0, 0.65 * candle_scale)) + rng.uniform(0.0, 0.15 * candle_scale)

        body_high = max(open_price, close_price)
        body_low = min(open_price, close_price)
        high_price = body_high + upper_wick
        low_price = max(1e-6, body_low - lower_wick)

        # Enforce OHLC validity under all conditions.
        high_price = max(high_price, body_high)
        low_price = min(low_price, body_low)

        opens.append(open_price)
        highs.append(high_price)
        lows.append(low_price)
        closes.append(close_price)

        previous_close = close_price

    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
        }
    )


def rebuild_ohlc(
    df: pd.DataFrame,
    modified_close: np.ndarray,
    min_wick_ratio: float = 0.0015,
    max_wick_ratio: float = 0.008,
    seed: int | None = None,
) -> pd.DataFrame:
    """Rebuild OHLC from modified close prices while preserving index continuity."""
    validate_ohlc_df(df)

    if len(modified_close) != len(df):
        raise ValueError("modified_close length must match DataFrame length")
    if min_wick_ratio <= 0 or max_wick_ratio <= 0:
        raise ValueError("wick ratios must be > 0")
    if min_wick_ratio >= max_wick_ratio:
        raise ValueError("min_wick_ratio must be < max_wick_ratio")

    rng = np.random.default_rng(seed)
    close = np.asarray(modified_close, dtype=float)

    floor = max(1e-6, 0.2 * np.nanmin(df["Close"].to_numpy(dtype=float)))
    close = np.clip(close, floor, None)

    opens = np.empty_like(close)
    highs = np.empty_like(close)
    lows = np.empty_like(close)

    opens[0] = close[0]
    for i in range(1, len(close)):
        opens[i] = close[i - 1]

    wick_ratio = rng.uniform(min_wick_ratio, max_wick_ratio, size=len(close))

    for i in range(len(close)):
        body_high = max(opens[i], close[i])
        body_low = min(opens[i], close[i])
        wick = wick_ratio[i] * max(1e-6, close[i])
        highs[i] = body_high + wick
        lows[i] = max(1e-6, body_low - wick)

    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": close,
        },
        index=df.index.copy(),
    )


def add_time_index(
    df: pd.DataFrame,
    start: str = "2025-01-01",
    freq: str = "D",
) -> pd.DataFrame:
    """Attach a datetime index to OHLC data."""
    out = df.copy()
    out.index = pd.date_range(start=start, periods=len(out), freq=freq)
    return out
