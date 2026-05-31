from __future__ import annotations

from typing import Any

import numpy as np

from prices_simulation.sampling import generate_random_cup_handle_sample


def generate_positive_sample(
    *,
    sequence_length: int,
    seed: int,
    difficulty: float | None = None,
    start: str = "2025-01-01",
    freq: str = "D",
) -> dict[str, Any]:
    """Generate one positive cup-and-handle sample using existing simulator APIs."""
    if sequence_length < 20:
        raise ValueError("sequence_length must be >= 20")

    rng = np.random.default_rng(seed)
    sampled_difficulty = float(rng.uniform(0.12, 0.92)) if difficulty is None else float(difficulty)

    return generate_random_cup_handle_sample(
        length=sequence_length,
        difficulty=sampled_difficulty,
        seed=seed,
        start=start,
        freq=freq,
    )
