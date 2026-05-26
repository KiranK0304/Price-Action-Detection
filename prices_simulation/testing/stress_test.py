from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import CupHandleParameterRanges
from ..sampling import generate_random_cup_handle_sample
from .grid_visualization import save_sample_grid
from .validation import sample_summary, validate_sample


def _json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _next_run_dir(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = [p for p in root.glob("run_*") if p.is_dir()]
    run_number = len(existing) + 1
    return root / f"run_{run_number:03d}"


def _write_jsonl(path: Path, payload: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_json_default) + "\n")


def _progress(index: int, total_samples: int) -> float:
    if total_samples <= 1:
        return 0.0
    return index / (total_samples - 1)


def _scheduled_float(
    index: int,
    total_samples: int,
    rng: np.random.Generator,
    low: float,
    high: float,
    direction: str,
    jitter_ratio: float = 0.04,
) -> float:
    progress = _progress(index, total_samples)
    if direction == "decrease":
        progress = 1.0 - progress

    jitter = rng.uniform(-jitter_ratio, jitter_ratio)
    scaled = low + np.clip(progress + jitter, 0.0, 1.0) * (high - low)
    return float(np.clip(scaled, low, high))


def _scheduled_int(
    index: int,
    total_samples: int,
    rng: np.random.Generator,
    low: float,
    high: float,
    direction: str,
) -> int:
    value = _scheduled_float(index, total_samples, rng, low, high, direction)
    return int(round(value))


def run_stress_test(
    total_samples: int = 10_000,
    grid_interval: int = 1_000,
    grid_size: tuple[int, int] = (10, 10),
    output_dir: str = "stress_test_outputs",
    seed: int = 42,
) -> dict[str, object]:
    """Generate many samples, validate them, and save periodic inspection grids."""
    if total_samples <= 0:
        raise ValueError("total_samples must be > 0")
    if grid_interval <= 0:
        raise ValueError("grid_interval must be > 0")

    run_dir = _next_run_dir(output_dir)
    grids_dir = run_dir / "grids"
    logs_dir = run_dir / "logs"
    metadata_dir = run_dir / "metadata"
    for directory in [grids_dir, logs_dir, metadata_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    metadata_path = metadata_dir / "samples.jsonl"
    failure_path = logs_dir / "failures.jsonl"
    summary_path = logs_dir / "summary.json"
    rng = np.random.default_rng(seed)
    ranges = CupHandleParameterRanges()
    grid_buffer: list[dict[str, object]] = []
    saved_grids: list[str] = []
    failure_count = 0
    valid_count = 0

    for idx in range(total_samples):
        sample_seed = int(rng.integers(0, 2**32 - 1))
        difficulty = _scheduled_float(idx, total_samples, rng, ranges.difficulty.low, ranges.difficulty.high, "decrease")
        noise_level = _scheduled_float(idx, total_samples, rng, ranges.noise_level.low, ranges.noise_level.high, "increase")
        left_padding = _scheduled_int(idx, total_samples, rng, ranges.left_padding.low, ranges.left_padding.high, "decrease")
        right_padding = _scheduled_int(idx, total_samples, rng, ranges.right_padding.low, ranges.right_padding.high, "decrease")
        try:
            sample = generate_random_cup_handle_sample(
                difficulty=difficulty,
                seed=sample_seed,
                ranges=ranges,
                noise_level=noise_level,
                left_padding=left_padding,
                right_padding=right_padding,
            )
            errors = validate_sample(sample)
            record = {"index": idx, "errors": errors, **sample_summary(sample)}

            if errors:
                failure_count += 1
                _write_jsonl(failure_path, {"index": idx, "parameters": sample.get("parameters"), "errors": errors})
            else:
                valid_count += 1
                grid_buffer.append(sample)

            _write_jsonl(metadata_path, record)
        except Exception as exc:
            failure_count += 1
            _write_jsonl(failure_path, {"index": idx, "seed": sample_seed, "exception": repr(exc)})
            continue

        checkpoint = idx + 1
        if checkpoint % grid_interval == 0 and grid_buffer:
            output_path = grids_dir / f"grid_{checkpoint}.png"
            saved_path = save_sample_grid(
                grid_buffer[-grid_size[0] * grid_size[1]:],
                output_path,
                grid_size=grid_size,
                title=f"Stress Test Checkpoint {checkpoint}",
            )
            saved_grids.append(str(saved_path))

    final_checkpoint = total_samples
    final_grid_due = final_checkpoint % grid_interval != 0
    if final_grid_due and grid_buffer:
        output_path = grids_dir / f"grid_{final_checkpoint}.png"
        saved_path = save_sample_grid(
            grid_buffer[-grid_size[0] * grid_size[1]:],
            output_path,
            grid_size=grid_size,
            title=f"Stress Test Final {final_checkpoint}",
        )
        saved_grids.append(str(saved_path))

    summary = {
        "run_dir": str(run_dir),
        "total_samples": total_samples,
        "valid_samples": valid_count,
        "failed_samples": failure_count,
        "grid_interval": grid_interval,
        "grid_size": grid_size,
        "saved_grids": saved_grids,
        "seed": seed,
        "sampling_schedule": {
            "difficulty": "decrease",
            "noise_level": "increase",
            "left_padding": "decrease",
            "right_padding": "decrease",
        },
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
