import numpy as np
import pandas as pd


def validate_ohlc_df(df: pd.DataFrame) -> None:
    """Validate that a DataFrame has the required OHLC schema."""
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if len(df) < 20:
        raise ValueError("DataFrame must have at least 20 rows for perturbations")


def segment_indices(n: int) -> dict[str, tuple[int, int]]:
    """Heuristic segmentation for cup/handle regions using fixed proportions."""
    cup_end = max(10, int(n * 0.75))
    handle_mid = max(cup_end + 2, cup_end + int((n - cup_end) * 0.45))
    return {
        "left_cup": (0, cup_end // 2),
        "right_cup": (cup_end // 2, cup_end),
        "recovery": (max(0, cup_end - int(0.20 * cup_end)), cup_end),
        "handle": (cup_end, n),
        "handle_up": (handle_mid, n),
    }


def smooth_edges(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    """Blend perturbation boundaries to avoid visible jumps."""
    out = arr.copy()
    if start > 0:
        out[start] = 0.5 * out[start - 1] + 0.5 * out[start]
    if end < len(out):
        out[end - 1] = 0.5 * out[end - 1] + 0.5 * out[end]
    return out
