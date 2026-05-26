from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ValueRange:
    """Numeric range used for reproducible random parameter sampling."""

    low: float
    high: float

    def sample_float(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def sample_int(self, rng: np.random.Generator) -> int:
        return int(rng.integers(int(self.low), int(self.high) + 1))


@dataclass(frozen=True)
class CupHandleParameterRanges:
    """Default Phase 1 ranges for randomized cup-and-handle samples."""

    difficulty: ValueRange = ValueRange(0.12, 0.16)
    noise_level: ValueRange = ValueRange(4.0, 6.0)
    cup_width: ValueRange = ValueRange(90, 220)
    cup_depth: ValueRange = ValueRange(0.12, 0.42)
    handle_width: ValueRange = ValueRange(18, 70)
    handle_depth: ValueRange = ValueRange(0.03, 0.16)
    left_padding: ValueRange = ValueRange(20, 140)
    right_padding: ValueRange = ValueRange(20, 180)
    left_peak: ValueRange = ValueRange(90, 140)
    breakout_pct: ValueRange = ValueRange(-0.02, 0.08)
    cup_asymmetry: ValueRange = ValueRange(-0.35, 0.35)
    right_lip_offset: ValueRange = ValueRange(-0.06, 0.03)
    recovery_curve: ValueRange = ValueRange(0.65, 1.85)
    handle_slope: ValueRange = ValueRange(-0.04, 0.05)
    handle_oscillation: ValueRange = ValueRange(0.0, 0.018)
    pad_volatility: ValueRange = ValueRange(0.003, 0.018)


@dataclass(frozen=True)
class CupHandleSampleConfig:
    """Explicit geometry and realism controls for one generated sample."""

    difficulty: float = 0.3
    noise_level: float = 1.0
    cup_width: int = 180
    cup_depth: float = 0.22
    handle_width: int = 48
    handle_depth: float = 0.08
    left_padding: int = 40
    right_padding: int = 60
    left_peak: float = 120.0
    breakout_pct: float = 0.04
    cup_asymmetry: float = 0.0
    right_lip_offset: float = -0.01
    recovery_curve: float = 1.0
    handle_slope: float = 0.0
    handle_oscillation: float = 0.0
    pad_drift: float = 0.0002
    pad_volatility: float = 0.008
    wick_scale: float = 0.01
    start: str = "2025-01-01"
    freq: str = "D"
    use_structural_perturbation: bool = True
    use_stochastic_realism: bool = True
    destroy_structure_threshold: float = 0.85

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
