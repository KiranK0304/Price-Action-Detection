from __future__ import annotations

from typing import Any


def compute_pattern_regions(
    *,
    total_length: int,
    cup_width: int,
    handle_width: int,
    left_padding: int,
    cup_asymmetry: float = 0.0,
) -> dict[str, tuple[int, int]]:
    """Compute half-open index ranges for the cup-and-handle pattern."""
    if total_length <= 0:
        raise ValueError("total_length must be > 0")
    if cup_width < 2:
        raise ValueError("cup_width must be >= 2")
    if handle_width < 1:
        raise ValueError("handle_width must be >= 1")
    if left_padding < 0:
        raise ValueError("left_padding must be >= 0")

    cup_start = min(int(left_padding), max(0, total_length - 2))
    cup_end = min(cup_start + int(cup_width), total_length)
    handle_start = cup_end
    handle_end = min(handle_start + int(handle_width), total_length)

    cup_len = max(2, cup_end - cup_start)
    left_count = max(2, int(cup_len * (0.5 + 0.25 * cup_asymmetry)))
    left_count = min(left_count, cup_len - 1)

    left_cup = (cup_start, cup_start + left_count)
    right_cup = (cup_start + left_count, cup_end)
    recovery_width = max(1, int(0.2 * cup_len))
    recovery = (max(cup_start, cup_end - recovery_width), cup_end)

    handle_len = max(1, handle_end - handle_start)
    handle_up_start = handle_start + max(1, handle_len // 2)
    handle_up = (handle_up_start, handle_end)

    return {
        "cup": (cup_start, cup_end),
        "left_cup": left_cup,
        "right_cup": right_cup,
        "recovery": recovery,
        "handle": (handle_start, handle_end),
        "handle_up": handle_up,
    }


def infer_pattern_regions(sample: dict[str, Any]) -> dict[str, tuple[int, int]] | None:
    """Return regions from a sample, computing them from parameters if needed."""
    existing = sample.get("regions")
    if isinstance(existing, dict) and existing:
        return {
            key: (int(value[0]), int(value[1]))
            for key, value in existing.items()
            if isinstance(value, (list, tuple)) and len(value) == 2
        }

    params = sample.get("parameters", {})
    if not isinstance(params, dict):
        return None

    required_keys = ("cup_width", "handle_width", "left_padding")
    if any(key not in params for key in required_keys):
        return None

    try:
        length = int(sample.get("metadata", {}).get("length", 0))
        if length <= 0:
            df = sample.get("ohlc")
            length = len(df) if hasattr(df, "__len__") else 0
        if length <= 0:
            return None

        return compute_pattern_regions(
            total_length=length,
            cup_width=int(params["cup_width"]),
            handle_width=int(params["handle_width"]),
            left_padding=int(params["left_padding"]),
            cup_asymmetry=float(params.get("cup_asymmetry", 0.0)),
        )
    except Exception:
        return None
