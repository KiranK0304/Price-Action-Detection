# Price Action Detection

This project is a synthetic market simulation system for generating cup-and-handle style OHLC price data. The current focus is building controllable synthetic samples that can later be labelled and used to train a detection model.

The simulator currently supports:

- latent cup-and-handle pattern generation
- configurable geometry such as cup width, cup depth, handle width, handle depth, and padding
- structural perturbations that make patterns less perfect
- stochastic noise and market realism layers
- OHLC candle projection
- randomized sample generation for dataset creation
- stress testing and visualization grids for quality inspection

## Current Goal

The main goal is to generate many synthetic cup-and-handle market samples with enough variation that a future model can learn useful pattern structure instead of memorizing a few ideal curves.

This is still Phase 1. We are not training the model yet. We are building the data engine first.

## Project Structure

```text
prices_simulation/
  config.py                 # Parameter ranges and sample config objects
  generators.py             # Latent price pattern generation
  ohlc.py                   # Convert latent prices into OHLC candles
  perturbations.py          # Structural deformation of patterns
  sampling.py               # Main sample generation API
  pipeline.py               # Older orchestration helpers
  visualization.py          # Single-chart visualization helpers
  noise/                    # Stochastic realism modules
  testing/                  # Stress testing, validation, and grid visualization
```

## Main Sample API

Generate one randomized sample:

```python
from prices_simulation import generate_random_cup_handle_sample

sample = generate_random_cup_handle_sample(seed=42)

df = sample["ohlc"]
params = sample["parameters"]
metadata = sample["metadata"]
```

The returned `sample` contains:

```python
{
    "ohlc": df,
    "latent_signal": signal,
    "base_latent_signal": base_signal,
    "difficulty": difficulty,
    "parameters": {...},
    "metadata": {...},
}
```

## Current Randomization

Randomized samples currently vary:

- cup width
- cup depth
- handle width
- handle depth
- left and right padding
- asymmetry
- recovery curve
- handle slope
- handle oscillation
- noise level
- difficulty

The default ranges live in:

```text
prices_simulation/config.py
```

Currently:

```python
difficulty = 0.12 to 0.16
noise_level = 4.0 to 6.0
```

## Running The Basic Pipeline

From the project root:

```bash
python main.py
```

This generates one randomized sample and prints metadata plus the first few OHLC rows.

## Visualizing One Sample

```python
from prices_simulation import generate_random_cup_handle_sample
from prices_simulation.visualization import plot_ohlc

sample = generate_random_cup_handle_sample(seed=42)
plot_ohlc(sample["ohlc"], title="Synthetic Cup and Handle")
```

## Stress Testing

Stress testing is used to inspect simulator quality before generating training data.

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

Stress test outputs are written to:

```text
stress_test_outputs/
  run_001/
    grids/
    logs/
    metadata/
```

`stress_test_outputs/` is ignored by Git.

## Validation

The testing layer validates generated samples for:

- valid OHLC structure
- no NaNs
- finite values only
- positive prices
- reasonable price ranges
- minimum sample length

Invalid samples are logged and the stress test continues.

## Data Labelling Plan

Data labelling is the next major step. We will need labels that tell the future model where the cup-and-handle pattern exists inside the full padded sequence.

Planned labels may include:

- pattern present or not present
- cup start index
- cup bottom index
- cup right lip index
- handle start index
- handle end index
- breakout index
- bounding window for the full pattern
- difficulty and noise metadata

The current generator already returns metadata and parameters, but it does not yet emit full training labels. That will be added soon.

## Model Plan

The long-term plan is to train a model that can detect cup-and-handle patterns in OHLC market data.

Near-term roadmap:

1. Stabilize synthetic sample generation.
2. Add explicit pattern labels.
3. Generate large labelled datasets.
4. Train an initial detection model.
5. Evaluate model performance on synthetic stress cases.
6. Later compare against real market data.

## Notes

This project is currently a simulator and data-generation framework. It is not financial advice and is not a trading system.
