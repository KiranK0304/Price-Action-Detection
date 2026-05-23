import numpy as np
import pandas as pd

from .noise.difficulty import clamp_difficulty, scale_parameter
from .ohlc import rebuild_ohlc
from .utils import segment_indices, smooth_edges, validate_ohlc_df


def apply_local_noise(
    df: pd.DataFrame,
    noise_std_ratio: float = 0.003,
    seed: int | None = None,
) -> pd.DataFrame:
    """Add tiny local Gaussian perturbations to close prices."""
    validate_ohlc_df(df)
    if noise_std_ratio <= 0:
        raise ValueError("noise_std_ratio must be > 0")

    close = df["Close"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    sigma = noise_std_ratio * np.mean(close)
    noise = rng.normal(0.0, sigma, size=len(close))

    kernel = np.array([0.2, 0.6, 0.2])
    noise = np.convolve(noise, kernel, mode="same")

    modified_close = close + noise
    return rebuild_ohlc(df, modified_close, seed=seed)


def apply_asymmetry(
    df: pd.DataFrame,
    left_scale: float = 0.985,
    right_scale: float = 1.01,
    right_tilt: float = 0.01,
    seed: int | None = None,
) -> pd.DataFrame:
    """Introduce mild left-right cup asymmetry through section-wise scaling and tilt."""
    validate_ohlc_df(df)

    close = df["Close"].to_numpy(dtype=float)
    n = len(close)
    seg = segment_indices(n)

    l0, l1 = seg["left_cup"]
    r0, r1 = seg["right_cup"]
    anchor = np.median(close[max(0, l1 - 5):min(n, l1 + 5)])

    modified = close.copy()
    modified[l0:l1] = anchor + (modified[l0:l1] - anchor) * left_scale

    right_slice = modified[r0:r1].copy()
    ramp = np.linspace(0.0, 1.0, len(right_slice))
    right_slice = anchor + (right_slice - anchor) * right_scale
    right_slice = right_slice * (1.0 - right_tilt * (1.0 - ramp))
    modified[r0:r1] = right_slice

    modified = smooth_edges(modified, l0, l1)
    modified = smooth_edges(modified, r0, r1)

    return rebuild_ohlc(df, modified, seed=seed)


def apply_imperfect_recovery(
    df: pd.DataFrame,
    recovery_offset_ratio: float = -0.012,
    taper_strength: float = 0.4,
    seed: int | None = None,
) -> pd.DataFrame:
    """Reduce or boost right-lip recovery so it does not match left lip perfectly."""
    validate_ohlc_df(df)

    close = df["Close"].to_numpy(dtype=float)
    n = len(close)
    seg = segment_indices(n)
    r0, r1 = seg["recovery"]

    modified = close.copy()
    recovery = modified[r0:r1].copy()

    offset = recovery_offset_ratio * np.mean(close)
    taper = np.linspace(0.0, 1.0, len(recovery)) ** max(1e-6, taper_strength)
    recovery = recovery + offset * taper

    modified[r0:r1] = recovery
    modified = smooth_edges(modified, r0, r1)

    return rebuild_ohlc(df, modified, seed=seed)


def apply_handle_variation(
    df: pd.DataFrame,
    oscillation_ratio: float = 0.004,
    slope_bias: float = -0.006,
    depth_jitter_ratio: float = 0.006,
    seed: int | None = None,
) -> pd.DataFrame:
    """Add oscillation, slope bias, and depth jitter to the handle region."""
    validate_ohlc_df(df)

    close = df["Close"].to_numpy(dtype=float)
    n = len(close)
    seg = segment_indices(n)
    h0, h1 = seg["handle"]

    modified = close.copy()
    handle = modified[h0:h1].copy()
    m = len(handle)

    if m < 8:
        return rebuild_ohlc(df, modified, seed=seed)

    rng = np.random.default_rng(seed)
    amp = oscillation_ratio * np.mean(close)

    x = np.linspace(0.0, 2.0 * np.pi, m)
    osc = amp * np.sin(2.3 * x + 0.35)

    trend = slope_bias * np.mean(close) * np.linspace(0.0, 1.0, m)
    depth_jitter = rng.normal(0.0, depth_jitter_ratio * np.mean(close), size=m)
    depth_jitter = np.convolve(depth_jitter, np.array([0.25, 0.5, 0.25]), mode="same")

    handle = handle + osc + trend + depth_jitter
    modified[h0:h1] = handle
    modified = smooth_edges(modified, h0, h1)

    return rebuild_ohlc(df, modified, seed=seed)


def apply_structural_perturbations(
    df: pd.DataFrame,
    difficulty: float = 0.3,
    noise_level: float = 1.0,
    use_local_noise: bool = True,
    use_asymmetry: bool = True,
    use_imperfect_recovery: bool = True,
    use_handle_variation: bool = True,
    destroy_structure_threshold: float = 0.85,
    seed: int | None = None,
) -> pd.DataFrame:
    """Composable perturbation pipeline with unified difficulty control."""
    d = clamp_difficulty(difficulty)
    nlevel = max(0.0, float(noise_level))
    out = df.copy()
    seed_seq = np.random.SeedSequence(seed)
    child_seeds = seed_seq.spawn(5)
    module_seeds = [int(s.generate_state(1)[0]) for s in child_seeds]

    # Smooth strength growth across modules.
    local_noise_std = scale_parameter(d, 0.00005, 0.012) * nlevel

    left_scale = scale_parameter(d, 0.9995, 0.94)
    right_scale = scale_parameter(d, 1.0005, 1.08)
    right_tilt = scale_parameter(d, 0.0005, 0.05)

    rec_mag = scale_parameter(d, 0.001, 0.06)
    rec_sign = -1.0 if (seed is None or int(seed) % 2 == 0) else 1.0
    recovery_offset_ratio = rec_sign * rec_mag
    taper_strength = scale_parameter(d, 0.85, 0.2)

    oscillation_ratio = scale_parameter(d, 0.0002, 0.02)
    slope_mag = scale_parameter(d, 0.0005, 0.04)
    slope_sign = -1.0 if (seed is None or int(seed) % 3 != 0) else 1.0
    slope_bias = slope_sign * slope_mag
    depth_jitter_ratio = scale_parameter(d, 0.0003, 0.025) * nlevel

    if use_local_noise:
        out = apply_local_noise(out, noise_std_ratio=local_noise_std, seed=module_seeds[0])
    if use_asymmetry:
        out = apply_asymmetry(
            out,
            left_scale=left_scale,
            right_scale=right_scale,
            right_tilt=right_tilt,
            seed=module_seeds[1],
        )
    if use_imperfect_recovery:
        out = apply_imperfect_recovery(
            out,
            recovery_offset_ratio=recovery_offset_ratio,
            taper_strength=taper_strength,
            seed=module_seeds[2],
        )
    if use_handle_variation:
        out = apply_handle_variation(
            out,
            oscillation_ratio=oscillation_ratio,
            slope_bias=slope_bias,
            depth_jitter_ratio=depth_jitter_ratio,
            seed=module_seeds[3],
        )

    # Additional late-stage degradation only at extreme difficulty.
    if d > destroy_structure_threshold:
        intensity = (d - destroy_structure_threshold) / max(1e-9, 1.0 - destroy_structure_threshold)
        extra_noise = scale_parameter(intensity, 0.0, 0.025) * nlevel
        out = apply_local_noise(out, noise_std_ratio=extra_noise, seed=module_seeds[4])

        close = out["Close"].to_numpy(dtype=float)
        rng = np.random.default_rng(module_seeds[4])
        driftless_jitter = rng.normal(
            0.0,
            scale_parameter(intensity, 0.0, 0.03) * nlevel * np.mean(close),
            size=len(close),
        )
        driftless_jitter = np.convolve(driftless_jitter, np.array([0.15, 0.7, 0.15]), mode="same")
        out = rebuild_ohlc(out, close + driftless_jitter, seed=module_seeds[4])

    return out
