from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..labeling import infer_pattern_regions
from ..sampling import generate_random_cup_handle_sample
from .grid_visualization import save_labeled_sample_grid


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


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=_json_default) + "\n")


def generate_labeled_visualization_runs(
    *,
    total_outputs: int = 5,
    grid_size: tuple[int, int] = (4, 4),
    output_dir: str = "labeled_visualization_outputs",
    seed: int = 42,
    sequence_length: int = 256,
) -> dict[str, Any]:
    """Generate labeled cup-and-handle samples and save 4x4 visual grids."""
    if total_outputs <= 0:
        raise ValueError("total_outputs must be > 0")
    if grid_size[0] <= 0 or grid_size[1] <= 0:
        raise ValueError("grid_size dimensions must be > 0")
    if sequence_length < 20:
        raise ValueError("sequence_length must be >= 20")

    run_dir = _next_run_dir(output_dir)
    grids_dir = run_dir / "grids"
    logs_dir = run_dir / "logs"
    metadata_dir = run_dir / "metadata"
    for directory in (grids_dir, logs_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    total_samples = grid_size[0] * grid_size[1]
    grid_paths: list[str] = []
    sample_records: list[dict[str, Any]] = []

    for output_index in range(total_outputs):
        samples: list[dict[str, Any]] = []
        for sample_index in range(total_samples):
            sample_seed = int(rng.integers(0, 2**32 - 1))
            sample = generate_random_cup_handle_sample(seed=sample_seed)
            regions = infer_pattern_regions(sample)
            if regions is not None:
                sample["regions"] = regions
            sample["metadata"] = {**sample.get("metadata", {}), "grid_index": output_index, "sample_index": sample_index}
            samples.append(sample)
            sample_records.append(
                {
                    "grid_index": output_index,
                    "sample_index": sample_index,
                    "seed": sample_seed,
                    "difficulty": sample.get("difficulty"),
                    "regions": regions,
                    "parameters": sample.get("parameters", {}),
                    "metadata": sample.get("metadata", {}),
                }
            )

        output_path = grids_dir / f"grid_{output_index + 1:03d}.png"
        saved_path = save_labeled_sample_grid(
            samples,
            output_path,
            grid_size=grid_size,
            title=f"Labeled Cup-and-Handle Grid {output_index + 1}",
        )
        grid_paths.append(str(saved_path))

    manifest = {
        "run_dir": str(run_dir),
        "output_dir": str(Path(output_dir)),
        "total_outputs": total_outputs,
        "grid_size": list(grid_size),
        "samples_per_grid": total_samples,
        "seed": seed,
        "sequence_length": sequence_length,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "grid_paths": grid_paths,
    }

    (logs_dir / "summary.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
    _save_jsonl(metadata_dir / "samples.jsonl", sample_records)
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate labeled visualization grids")
    parser.add_argument("--total-outputs", type=int, default=5)
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument("--grid-cols", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="labeled_visualization_outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = generate_labeled_visualization_runs(
        total_outputs=args.total_outputs,
        grid_size=(args.grid_rows, args.grid_cols),
        output_dir=args.output_dir,
        seed=args.seed,
        sequence_length=args.sequence_length,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
