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

    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []

    previous_close = float(close_prices[0])

    for close_price in close_prices:
        close_price = float(close_price)
        open_price = previous_close

        wick = abs(rng.normal(loc=0.0, scale=wick_scale * close_price))
        high_price = max(open_price, close_price) + wick
        low_price = min(open_price, close_price) - wick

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
