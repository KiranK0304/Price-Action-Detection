import pandas as pd

from .generators import generate_cup_and_handle_path, generate_random_price_path
from .noise import apply_stochastic_realism
from .ohlc import add_time_index, prices_to_ohlc
from .perturbations import apply_structural_perturbations


def build_random_ohlc(
    seed: int | None = None,
    start: str = "2025-01-01",
    freq: str = "D",
) -> pd.DataFrame:
    """Create synthetic random OHLC data from a random close-price path."""
    close_prices = generate_random_price_path(seed=seed)
    ohlc = prices_to_ohlc(close_prices, seed=seed)
    return add_time_index(ohlc, start=start, freq=freq)


def build_cup_handle_ohlc(
    seed: int | None = None,
    start: str = "2025-01-01",
    freq: str = "D",
    with_random_padding: bool = True,
    min_pad: int = 20,
    max_pad: int = 80,
) -> pd.DataFrame:
    """Create base synthetic cup-and-handle OHLC data."""
    close_prices = generate_cup_and_handle_path(
        with_random_padding=with_random_padding,
        min_pad=min_pad,
        max_pad=max_pad,
        seed=seed,
    )
    ohlc = prices_to_ohlc(close_prices, seed=seed)
    return add_time_index(ohlc, start=start, freq=freq)


def build_perturbed_cup_handle_ohlc(
    difficulty: float = 0.3,
    noise_level: float = 1.0,
    seed: int | None = None,
    start: str = "2025-01-01",
    freq: str = "D",
    use_local_noise: bool = True,
    use_asymmetry: bool = True,
    use_imperfect_recovery: bool = True,
    use_handle_variation: bool = True,
    use_stochastic_realism: bool = True,
    destroy_structure_threshold: float = 0.85,
    with_random_padding: bool = True,
    min_pad: int = 20,
    max_pad: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build base and structurally perturbed cup-and-handle OHLC DataFrames."""
    base = build_cup_handle_ohlc(
        seed=seed,
        start=start,
        freq=freq,
        with_random_padding=with_random_padding,
        min_pad=min_pad,
        max_pad=max_pad,
    )
    perturbed = apply_structural_perturbations(
        base,
        difficulty=difficulty,
        noise_level=noise_level,
        use_local_noise=use_local_noise,
        use_asymmetry=use_asymmetry,
        use_imperfect_recovery=use_imperfect_recovery,
        use_handle_variation=use_handle_variation,
        destroy_structure_threshold=destroy_structure_threshold,
        seed=seed,
    )

    if use_stochastic_realism:
        perturbed = apply_stochastic_realism(
            perturbed,
            difficulty=difficulty,
            noise_level=noise_level,
            destroy_structure_threshold=destroy_structure_threshold,
            seed=seed,
        )

    return base, perturbed
