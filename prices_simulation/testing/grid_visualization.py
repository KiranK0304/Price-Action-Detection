from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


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
        params = sample.get("parameters", {})
        metadata = sample.get("metadata", {})

        _plot_tiny_candles(ax, df)
        ax.set_axis_on()
        ax.set_title(
            f"d={params.get('difficulty', 0):.2f} seed={metadata.get('seed')}",
            fontsize=6,
            pad=1.5,
        )

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(pad=0.35)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
