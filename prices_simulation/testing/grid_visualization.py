from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd

from ..labeling import infer_pattern_regions


def _plot_tiny_candles(ax: plt.Axes, df: pd.DataFrame) -> None:
    x_values = range(len(df))
    for x, row in zip(x_values, df.itertuples(index=False), strict=False):
        color = "#197a50" if row.Close >= row.Open else "#a23a3a"
        ax.vlines(x, row.Low, row.High, color=color, linewidth=0.35)
        ax.vlines(x, row.Open, row.Close, color=color, linewidth=1.1)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.25)
        spine.set_alpha(0.35)


def _shade_regions(ax: plt.Axes, regions: dict[str, tuple[int, int]], ymin: float, ymax: float) -> None:
    colors = {
        "cup": "#2d6cdf",
        "left_cup": "#4f8cff",
        "right_cup": "#7ab8ff",
        "recovery": "#39a96b",
        "handle": "#f1a340",
        "handle_up": "#cc5c2a",
    }
    for name, (start, end) in regions.items():
        if end <= start:
            continue
        ax.axvspan(start, end - 1, color=colors.get(name, "#777777"), alpha=0.08, linewidth=0)
        ax.text(
            (start + end - 1) / 2,
            ymax,
            name,
            fontsize=4.8,
            ha="center",
            va="bottom",
            color=colors.get(name, "#555555"),
            clip_on=True,
        )


def _annotate_sample(ax: plt.Axes, sample: dict[str, Any]) -> None:
    params = sample.get("parameters", {})
    metadata = sample.get("metadata", {})
    regions = infer_pattern_regions(sample)

    df = sample["ohlc"]
    ymin = float(df["Low"].min())
    ymax = float(df["High"].max())

    if regions:
        _shade_regions(ax, regions, ymin, ymax)

    label = metadata.get("pattern", "sample")
    if "negative_type" in metadata:
        label = metadata["negative_type"]

    ax.set_title(
        f"{label} | d={params.get('difficulty', 0):.2f} seed={metadata.get('seed')}",
        fontsize=6,
        pad=1.5,
    )


def save_sample_grid(
    samples: list[dict[str, object]],
    output_path: str | Path,
    grid_size: tuple[int, int] = (10, 10),
    title: str | None = None,
) -> Path:
    """Save a grid image of generated OHLC samples."""
    rows, cols = grid_size
    capacity = rows * cols
    selected = samples[:capacity]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 1.45), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if idx >= len(selected):
            continue

        sample = selected[idx]
        df = sample["ohlc"]

        _plot_tiny_candles(ax, df)
        ax.set_axis_on()
        _annotate_sample(ax, sample)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(pad=0.35)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def save_labeled_sample_grid(
    samples: list[dict[str, object]],
    output_path: str | Path,
    grid_size: tuple[int, int] = (4, 4),
    title: str | None = None,
) -> Path:
    """Save a compact grid image that overlays the inferred pattern regions."""
    return save_sample_grid(samples, output_path, grid_size=grid_size, title=title)
