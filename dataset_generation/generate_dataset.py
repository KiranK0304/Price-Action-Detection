from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .labels import NEGATIVE_LABEL, POSITIVE_LABEL, validate_label
from .metadata import build_sample_metadata
from .negative_samples import available_negative_types, generate_negative_sample
from .normalization import normalize_ohlc_sample
from .positive_samples import generate_positive_sample
from .storage import (
    append_failure_log,
    ensure_output_dirs,
    save_dataset_npz,
    save_labels_parquet,
    save_metadata_jsonl,
    save_run_summary,
)


def _extract_ohlc_array(sample: dict[str, Any]) -> np.ndarray:
    df = sample["ohlc"]
    values = df[["Open", "High", "Low", "Close"]].to_numpy(dtype=np.float32)
    return values


def _validate_ohlc_array(arr: np.ndarray, sequence_length: int) -> list[str]:
    errors: list[str] = []
    if arr.ndim != 2 or arr.shape[1] != 4:
        errors.append(f"invalid shape {arr.shape}, expected (N, 4)")
        return errors

    if arr.shape[0] != sequence_length:
        errors.append(f"invalid sequence length {arr.shape[0]}, expected {sequence_length}")

    if np.isnan(arr).any():
        errors.append("contains NaN")
    if not np.isfinite(arr).all():
        errors.append("contains non-finite values")
    if (arr <= 0).any():
        errors.append("contains non-positive values")

    opens = arr[:, 0]
    highs = arr[:, 1]
    lows = arr[:, 2]
    closes = arr[:, 3]
    body_high = np.maximum(opens, closes)
    body_low = np.minimum(opens, closes)

    if np.any(highs < body_high):
        errors.append("High below candle body")
    if np.any(lows > body_low):
        errors.append("Low above candle body")

    return errors


def _planned_label(idx: int, total_samples: int, positive_target: int) -> int:
    if idx < positive_target:
        return POSITIVE_LABEL
    return NEGATIVE_LABEL


def generate_dataset(
    *,
    total_samples: int = 100_000,
    positive_ratio: float = 0.5,
    sequence_length: int = 256,
    output_dir: str = "datasets/raw",
    seed: int = 42,
    log_interval: int = 500,
) -> dict[str, Any]:
    """Generate a binary OHLC dataset with per-sample normalization and metadata."""
    if total_samples <= 0:
        raise ValueError("total_samples must be > 0")
    if not (0.0 < positive_ratio < 1.0):
        raise ValueError("positive_ratio must be between 0 and 1")
    if sequence_length < 20:
        raise ValueError("sequence_length must be >= 20")
    if log_interval <= 0:
        raise ValueError("log_interval must be > 0")

    dirs = ensure_output_dirs(output_dir)
    rng = np.random.default_rng(seed)

    positive_target = int(round(total_samples * positive_ratio))
    negative_target = total_samples - positive_target

    data_arrays: list[np.ndarray] = []
    labels: list[int] = []
    metadata_rows: list[dict[str, Any]] = []

    failures = 0
    positive_count = 0
    negative_count = 0

    for idx in range(total_samples):
        label = _planned_label(idx, total_samples, positive_target)
        validate_label(label)

        sample_seed = int(rng.integers(0, 2**32 - 1))
        try:
            if label == POSITIVE_LABEL:
                difficulty = float(rng.uniform(0.12, 0.92))
                sample = generate_positive_sample(
                    sequence_length=sequence_length,
                    seed=sample_seed,
                    difficulty=difficulty,
                )
                sample_type = "positive"
                source_pattern = "cup_and_handle"
                positive_count += 1
            else:
                negative_type = str(rng.choice(available_negative_types()))
                sample = generate_negative_sample(
                    sequence_length=sequence_length,
                    seed=sample_seed,
                    negative_type=negative_type,
                )
                sample_type = "negative"
                source_pattern = negative_type
                negative_count += 1

            ohlc_raw = _extract_ohlc_array(sample)
            validation_errors = _validate_ohlc_array(ohlc_raw, sequence_length)
            if validation_errors:
                failures += 1
                append_failure_log(
                    {
                        "index": idx,
                        "seed": sample_seed,
                        "label": label,
                        "sample_type": sample_type,
                        "errors": validation_errors,
                    },
                    dirs["root"],
                )
                if label == POSITIVE_LABEL:
                    positive_count -= 1
                else:
                    negative_count -= 1
                continue

            ohlc_norm = normalize_ohlc_sample(ohlc_raw)
            data_arrays.append(ohlc_norm)
            labels.append(label)

            metadata_rows.append(
                build_sample_metadata(
                    index=idx,
                    label=label,
                    sample_type=sample_type,
                    seed=sample_seed,
                    difficulty=sample.get("difficulty"),
                    parameters=sample.get("parameters", {}),
                    source_pattern=source_pattern,
                )
            )

        except Exception as exc:
            failures += 1
            append_failure_log(
                {
                    "index": idx,
                    "seed": sample_seed,
                    "label": label,
                    "exception": repr(exc),
                },
                dirs["root"],
            )
            if label == POSITIVE_LABEL:
                positive_count -= 1
            else:
                negative_count -= 1
            continue

        checkpoint = idx + 1
        if checkpoint % log_interval == 0 or checkpoint == total_samples:
            print(
                f"[dataset_generation] {checkpoint}/{total_samples} "
                f"accepted={len(data_arrays)} pos={positive_count} neg={negative_count} failures={failures}"
            )

    if not data_arrays:
        raise RuntimeError("no valid samples were generated")

    X = np.stack(data_arrays).astype(np.float32)
    y = np.asarray(labels, dtype=np.int8)

    # Shuffle dataset to avoid ordered positives/negatives causing train-time bias.
    # Use the same RNG so the shuffle is reproducible given the provided `seed`.
    if len(X) > 1:
        perm = rng.permutation(len(X))
        X = X[perm]
        y = y[perm]
        metadata_rows = [metadata_rows[i] for i in perm]

    npz_path = save_dataset_npz(arrays=X, labels=y, output_dir=dirs["root"])
    labels_path = save_labels_parquet(y, dirs["root"])
    metadata_path = save_metadata_jsonl(metadata_rows, dirs["root"])

    summary = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "output_dir": str(dirs["root"]),
        "requested_total_samples": total_samples,
        "accepted_samples": int(len(X)),
        "failed_samples": int(failures),
        "requested_positive_ratio": float(positive_ratio),
        "requested_positive_samples": int(positive_target),
        "requested_negative_samples": int(negative_target),
        "accepted_positive_samples": int((y == POSITIVE_LABEL).sum()),
        "accepted_negative_samples": int((y == NEGATIVE_LABEL).sum()),
        "sequence_length": int(sequence_length),
        "feature_dim": int(X.shape[2]),
        "seed": int(seed),
        "files": {
            "dataset_npz": str(npz_path),
            "labels_parquet": str(labels_path),
            "metadata_jsonl": str(metadata_path),
            "failure_log_jsonl": str(Path(dirs["root"]) / "logs" / "failures.jsonl"),
        },
    }
    summary_path = save_run_summary(summary, dirs["root"])
    summary["files"]["summary_json"] = str(summary_path)

    print("[dataset_generation] completed")
    print(f"[dataset_generation] dataset_npz={npz_path}")
    print(f"[dataset_generation] metadata_jsonl={metadata_path}")
    print(f"[dataset_generation] summary_json={summary_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate binary cup-and-handle dataset")
    parser.add_argument("--total-samples", type=int, default=10_000)
    parser.add_argument("--positive-ratio", type=float, default=0.5)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--output-dir", type=str, default="datasets/raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_dataset(
        total_samples=args.total_samples,
        positive_ratio=args.positive_ratio,
        sequence_length=args.sequence_length,
        output_dir=args.output_dir,
        seed=args.seed,
        log_interval=args.log_interval,
    )


if __name__ == "__main__":
    main()
