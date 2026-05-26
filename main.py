from prices_simulation import generate_random_cup_handle_sample


def build_dataset_sample(seed: int = 42) -> dict[str, object]:
    """Generate one reproducible sample for model ingestion."""
    return generate_random_cup_handle_sample(seed=seed)


def main() -> None:
    sample = build_dataset_sample(seed=42)
    ohlc = sample["ohlc"]

    print("Generated sample")
    print("metadata:", sample["metadata"])
    print(
        "difficulty/noise:",
        sample["parameters"]["difficulty"],
        sample["parameters"]["noise_level"],
    )
    print(ohlc.head())


if __name__ == "__main__":
    main()
