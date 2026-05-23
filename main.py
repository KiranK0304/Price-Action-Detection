import argparse

from prices_simulation.pipeline import build_perturbed_cup_handle_ohlc
from prices_simulation.visualization import plot_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic cup-and-handle simulation pipeline")
    parser.add_argument("--difficulty", type=float, default=0.3, help="Difficulty in [0.0, 1.0]")
    parser.add_argument(
        "--noise-level",
        type=float,
        default=1.0,
        help="Noise multiplier (0 disables noise-driven randomness)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()

    base_df, perturbed_df = build_perturbed_cup_handle_ohlc(
        difficulty=args.difficulty,
        noise_level=args.noise_level,
        seed=args.seed,
    )
    plot_comparison(base_df, perturbed_df)


if __name__ == "__main__":
    main()
