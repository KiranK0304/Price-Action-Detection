from __future__ import annotations

import numpy as np


def normalize_ohlc_sample(ohlc: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-sample z-score normalization over all OHLC values."""
    arr = np.asarray(ohlc, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("ohlc must have shape (sequence_length, 4)")

    mean = float(arr.mean())
    std = float(arr.std())
    if std < eps:
        return arr - mean
    return (arr - mean) / std


def batch_normalize(samples: list[np.ndarray]) -> list[np.ndarray]:
    return [normalize_ohlc_sample(sample) for sample in samples]
