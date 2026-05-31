from __future__ import annotations

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def validate_label(label: int) -> None:
    if label not in (NEGATIVE_LABEL, POSITIVE_LABEL):
        raise ValueError(f"invalid label: {label}")
