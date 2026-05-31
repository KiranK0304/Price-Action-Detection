from __future__ import annotations

from typing import Any


def build_sample_metadata(
    *,
    index: int,
    label: int,
    sample_type: str,
    seed: int,
    difficulty: float | None,
    parameters: dict[str, Any],
    source_pattern: str,
) -> dict[str, Any]:
    return {
        "index": index,
        "label": label,
        "sample_type": sample_type,
        "source_pattern": source_pattern,
        "seed": int(seed),
        "difficulty": None if difficulty is None else float(difficulty),
        "parameters": parameters,
    }
