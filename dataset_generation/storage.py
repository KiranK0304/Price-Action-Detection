from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def ensure_output_dirs(output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    arrays_dir = root / "arrays"
    labels_dir = root / "labels"
    metadata_dir = root / "metadata"
    logs_dir = root / "logs"

    for d in (arrays_dir, labels_dir, metadata_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "root": root,
        "arrays": arrays_dir,
        "labels": labels_dir,
        "metadata": metadata_dir,
        "logs": logs_dir,
    }


def save_dataset_npz(
    *,
    arrays: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    filename: str = "dataset.npz",
) -> Path:
    path = Path(output_dir) / "arrays" / filename
    np.savez_compressed(path, X=arrays.astype(np.float32), y=labels.astype(np.int8))
    return path


def save_labels_parquet(labels: np.ndarray, output_dir: str | Path, filename: str = "labels.parquet") -> Path:
    path = Path(output_dir) / "labels" / filename
    df = pd.DataFrame({"label": labels.astype(np.int8)})
    try:
        df.to_parquet(path, index=False)
        return path
    except Exception:
        fallback = path.with_suffix(".csv")
        df.to_csv(fallback, index=False)
        return fallback


def save_metadata_jsonl(records: list[dict[str, Any]], output_dir: str | Path, filename: str = "samples.jsonl") -> Path:
    path = Path(output_dir) / "metadata" / filename
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, default=_json_default) + "\n")
    return path


def append_failure_log(record: dict[str, Any], output_dir: str | Path, filename: str = "failures.jsonl") -> Path:
    path = Path(output_dir) / "logs" / filename
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=_json_default) + "\n")
    return path


def save_run_summary(summary: dict[str, Any], output_dir: str | Path, filename: str = "summary.json") -> Path:
    path = Path(output_dir) / "logs" / filename
    path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    return path
