from __future__ import annotations

import numpy as np
import pandas as pd


def validate_sample(sample: dict[str, object], max_price_ratio: float = 100.0) -> list[str]:
    """Return validation errors for a generated sample; empty list means valid."""
    errors: list[str] = []
    df = sample.get("ohlc")
    if not isinstance(df, pd.DataFrame):
        return ["missing or invalid ohlc DataFrame"]

    required = ["Open", "High", "Low", "Close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
        return errors

    values = df[required].to_numpy(dtype=float)
    if np.isnan(values).any():
        errors.append("contains NaN values")
    if not np.isfinite(values).all():
        errors.append("contains non-finite values")
    if (values <= 0).any():
        errors.append("contains non-positive prices")

    body_high = df[["Open", "Close"]].max(axis=1)
    body_low = df[["Open", "Close"]].min(axis=1)
    if not (df["High"] >= body_high).all():
        errors.append("High is below candle body")
    if not (df["Low"] <= body_low).all():
        errors.append("Low is above candle body")

    min_price = float(np.nanmin(values))
    max_price = float(np.nanmax(values))
    if min_price > 0 and max_price / min_price > max_price_ratio:
        errors.append("price range is unusually large")

    if len(df) < 20:
        errors.append("sample is too short")

    return errors


def sample_summary(sample: dict[str, object]) -> dict[str, object]:
    """Extract compact metadata useful for logs and grid labels."""
    params = sample.get("parameters", {})
    metadata = sample.get("metadata", {})
    return {
        "seed": metadata.get("seed"),
        "length": metadata.get("length"),
        "difficulty": params.get("difficulty"),
        "noise_level": params.get("noise_level"),
        "cup_width": params.get("cup_width"),
        "handle_width": params.get("handle_width"),
        "left_padding": params.get("left_padding"),
        "right_padding": params.get("right_padding"),
    }
