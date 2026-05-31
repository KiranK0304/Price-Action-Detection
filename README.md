# Price Action Detection

This repository contains a synthetic market simulation engine that generates OHLC time series with embedded cup-and-handle structures.

Current scope:
- controlled latent cup-and-handle geometry generation
- configurable random context padding before/after the pattern
- OHLC projection from latent close paths
- structural perturbations that degrade idealized pattern symmetry
- stochastic realism layers (random walk, Brownian motion, AR(1), volatility clustering)
- stress testing with validation, logging, and grid visualization

This project is currently focused on data generation (not model training).

## Project Structure

```text
prices_simulation/
  __init__.py
  config.py                 # Parameter ranges + sample config dataclasses
  generators.py             # Latent close-path generation + padding
  ohlc.py                   # Close-path -> OHLC conversion helpers
  perturbations.py          # Structural pattern deformation modules
  sampling.py               # Main sample generation APIs (recommended)
  pipeline.py               # Legacy orchestration wrappers
  visualization.py          # Single-sample plotting helpers (mplfinance)
  noise/
    __init__.py             # Stochastic realism pipeline
    random_walk.py
    brownian.py
    autocorrelation.py
    volatility.py
    blending.py
    difficulty.py           # Difficulty-scaled realism profile
  testing/
    stress_test.py          # Batch generation + validation + artifact output
    validation.py           # Sample-level validation checks
    grid_visualization.py   # Grid image renderer for sample inspection
```

## Main APIs

### 1) Randomized sample generation (primary)

```python
from prices_simulation import generate_random_cup_handle_sample

sample = generate_random_cup_handle_sample(seed=42)
```

### 2) Fully controlled sample generation

```python
from prices_simulation import generate_cup_handle_sample

sample = generate_cup_handle_sample(
    seed=42,
    difficulty=0.14,
    noise_level=7.0,
    cup_width=100,
    handle_width=30,
)
```

### Returned sample schema

```python
{
    "ohlc": pd.DataFrame,              # Open/High/Low/Close with datetime index
    "latent_signal": np.ndarray,       # final close values after enabled transforms
    "base_latent_signal": np.ndarray,  # raw generated cup-and-handle close path
    "difficulty": float,
    "parameters": dict,                # resolved config used for this sample
    "metadata": {
        "seed": int | None,
        "length": int,
        "pattern": "cup_and_handle",
    },
}
```

## Generation Pipeline

For `generate_random_cup_handle_sample(...)`:

1. Sample parameters from `CupHandleParameterRanges`.
2. Build latent cup-and-handle close path with optional context padding.
3. Convert close path to OHLC candles.
4. Optionally apply structural perturbations.
5. Optionally apply stochastic realism.
6. Return OHLC + metadata + resolved parameters.

## Current Default Randomization Ranges

Defined in `prices_simulation/config.py` (`CupHandleParameterRanges`):

- `difficulty`: `0.12` to `0.16`
- `noise_level`: `6.0` to `8.0`
- `cup_width`: `70` to `120`
- `cup_depth`: `0.04` to `0.20`
- `handle_width`: `10` to `50`
- `handle_depth`: `0.01` to `0.10`
- `left_padding`: `5` to `290`
- `right_padding`: `5` to `190`
- `left_peak`: `90` to `140`
- `breakout_pct`: `-0.02` to `0.08`
- `cup_asymmetry`: `-0.45` to `0.45`
- `right_lip_offset`: `-0.06` to `0.03`
- `recovery_curve`: `0.65` to `2.85`
- `handle_slope`: `-0.04` to `0.09`
- `handle_oscillation`: `0.0` to `0.018`
- `pad_volatility`: `0.003` to `0.018`

## Difficulty and Noise Behavior

- Difficulty is normalized/clamped to `[0, 1]` for module scaling.
- At low difficulty, stochastic blending is weak and pattern geometry remains clearer.
- As difficulty increases, perturbation amplitude and realism noise increase.
- A high-difficulty threshold can trigger additional structure degradation.

## Running a Basic Sample

From repo root:

```bash
python main.py
```

This generates one reproducible sample (`seed=42`) and prints metadata plus OHLC head.

## Visualization

Single sample:

```python
from prices_simulation import generate_random_cup_handle_sample
from prices_simulation.visualization import plot_ohlc

sample = generate_random_cup_handle_sample(seed=42)
plot_ohlc(sample["ohlc"], title="Synthetic Cup and Handle")
```

## Stress Testing

```python
from prices_simulation.testing import run_stress_test

summary = run_stress_test(
    total_samples=1000,
    grid_interval=100,
    grid_size=(10, 10),
    output_dir="stress_test_outputs",
    seed=42,
)

print(summary)
```

Artifacts are written to:

```text
stress_test_outputs/
  run_001/
    grids/                 # periodic and final grid PNGs
    logs/
      failures.jsonl       # validation errors / exceptions
      summary.json         # run-level summary metadata
    metadata/
      samples.jsonl        # per-sample compact records
```

## Validation Rules (Stress Test)

Validation checks include:
- OHLC DataFrame existence and required columns
- no NaN or non-finite values
- strictly positive prices
- OHLC body/wick consistency
- bounded price-range ratio (default max 100x)
- minimum sample length

Invalid samples are logged; the run continues.

## Notes and Limitations

- `pipeline.py` provides older helper wrappers; `sampling.py` is the recommended interface.
- Segment boundaries used by structural perturbations are heuristic (proportion-based), not label-aware.
- The system does not yet emit explicit supervised labels (cup start/end, handle window, breakout index).

## Roadmap

1. Add explicit pattern labels for supervised training.
2. Improve segmentation from heuristic regions to geometry-aware labeling.
3. Generate large labeled datasets.
4. Train and evaluate initial pattern detection models.
5. Compare synthetic-to-real transfer performance.

## Disclaimer

This repository is a synthetic data generation project for research/development. It is not financial advice and not a trading system.
