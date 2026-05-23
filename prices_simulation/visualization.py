import mplfinance as mpf
import pandas as pd

from .utils import validate_ohlc_df


def plot_ohlc(
    df: pd.DataFrame,
    title: str = "Synthetic OHLC",
    style: str = "charles",
    figsize: tuple[int, int] = (14, 6),
) -> None:
    """Render OHLC DataFrame as a candlestick chart."""
    validate_ohlc_df(df)
    mpf.plot(df, type="candle", style=style, figsize=figsize, title=title)


def plot_comparison(
    base_df: pd.DataFrame,
    perturbed_df: pd.DataFrame,
    base_title: str = "Base Cup and Handle",
    perturbed_title: str = "Perturbed Cup and Handle",
    style: str = "charles",
    figsize: tuple[int, int] = (14, 6),
) -> None:
    """Plot base and perturbed OHLC charts sequentially for visual comparison."""
    plot_ohlc(base_df, title=base_title, style=style, figsize=figsize)
    plot_ohlc(perturbed_df, title=perturbed_title, style=style, figsize=figsize)
