"""Spectral feature extraction and processed-artifact aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import dft
from scipy.integrate import trapezoid
from scipy.signal import fftconvolve, get_window, welch
from scipy.stats import kurtosis, skew


ENTROPY_FEATURE_NAMES = ["spectral_entropy"]
STATISTICAL_FEATURE_NAMES = ["variance_uv2", "rms_uv", "peak_to_peak_uv", "skewness", "kurtosis"]
PAPER_ENTROPY_FEATURE_NAMES = [
    "shannon_entropy",
    "log_energy_entropy",
    "tsallis_q2_entropy",
    "tsallis_q3_entropy",
    "renyi_alpha2_entropy",
    "renyi_alpha3_entropy",
]
PAPER_STATISTICAL_FEATURE_NAMES = [
    "mean_uv", "median_uv", "std_uv", "skewness", "kurtosis", "maximum_uv", "minimum_uv",
    "first_difference", "normalized_first_difference", "second_difference", "normalized_second_difference",
    "mean_energy", "mean_teager_energy", "log_root_sequential_variation",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
]
PAPER_FREQUENCY_FEATURE_NAMES = [
    *[f"ar_{index:02d}" for index in range(1, 11)],
    "delta_power", "theta_power", "alpha_power", "beta_power", "alpha_theta_ratio",
]
PAPER_FEATURE_NAMES = PAPER_ENTROPY_FEATURE_NAMES + PAPER_STATISTICAL_FEATURE_NAMES + PAPER_FREQUENCY_FEATURE_NAMES
PAPER_CISSA_COMPONENTS = 9
CONNECTIVITY_GLOBAL_FEATURE_NAMES = [
    "mean_wpli",
    "std_wpli",
    "global_efficiency",
    "characteristic_path_length",
    "weighted_clustering",
]
CONNECTIVITY_REGIONS = ("frontal", "frontocentral", "central", "temporal", "parietal", "occipital")


def extract_bandpower(
    windows: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
    total_frequency_range: Sequence[float] = (1.0, 40.0),
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return log-absolute and relative Welch power."""
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    nperseg = min(values.shape[-1], max(8, int(round(segment_seconds * sfreq))))
    noverlap = min(nperseg - 1, int(round(nperseg * overlap_fraction)))
    frequencies, psd = welch(values, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    total_low, total_high = map(float, total_frequency_range)
    total_mask = (frequencies >= total_low) & (frequencies <= total_high)
    total = trapezoid(psd[..., total_mask], frequencies[total_mask], axis=-1)
    names = list(bands)
    absolute = []
    relative = []
    epsilon = np.finfo(np.float64).tiny
    for name in names:
        low, high = map(float, bands[name])
        is_last = name == names[-1]
        mask = (frequencies >= low) & (frequencies <= high if is_last else frequencies < high)
        power = trapezoid(psd[..., mask], frequencies[mask], axis=-1)
        absolute.append(np.log10(np.maximum(power, epsilon)))
        relative.append(power / np.maximum(total, epsilon))
    return (
        np.stack(absolute, axis=-1).astype(np.float32),
        np.stack(relative, axis=-1).astype(np.float32),
        names,
    )


def extract_entropy_and_statistics(
    windows: np.ndarray,
    sfreq: float,
    *,
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
    frequency_range: Sequence[float] = (1.0, 40.0),
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Extract compact per-window entropy and time-domain statistics.

    Spectral entropy is normalized to [0, 1]. Amplitude statistics are stored
    in microvolt-derived units, while skewness and excess kurtosis are
    dimensionless.
    """
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    nperseg = min(values.shape[-1], max(8, int(round(segment_seconds * sfreq))))
    noverlap = min(nperseg - 1, int(round(nperseg * overlap_fraction)))
    frequencies, psd = welch(values, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    low, high = map(float, frequency_range)
    mask = (frequencies >= low) & (frequencies <= high)
    selected = np.maximum(psd[..., mask], np.finfo(np.float64).tiny)
    probabilities = selected / selected.sum(axis=-1, keepdims=True)
    denominator = np.log(max(2, selected.shape[-1]))
    spectral_entropy = -np.sum(probabilities * np.log(probabilities), axis=-1) / denominator
    entropy = spectral_entropy[..., np.newaxis]

    microvolts = values * 1e6
    statistics = np.stack(
        [
            np.var(microvolts, axis=-1),
            np.sqrt(np.mean(microvolts**2, axis=-1)),
            np.ptp(microvolts, axis=-1),
            skew(microvolts, axis=-1, bias=False),
            kurtosis(microvolts, axis=-1, fisher=True, bias=False),
        ],
        axis=-1,
    )
    statistics = np.nan_to_num(statistics, nan=0.0, posinf=0.0, neginf=0.0)
    return (
        entropy.astype(np.float32),
        statistics.astype(np.float32),
        list(ENTROPY_FEATURE_NAMES),
        list(STATISTICAL_FEATURE_NAMES),
    )


def _paper_entropy(values: np.ndarray) -> np.ndarray:
    """Six amplitude-distribution entropy features used in the ciSSA paper."""
    epsilon = np.finfo(np.float64).tiny
    energy = np.square(values)
    probabilities = energy / np.maximum(energy.sum(axis=-1, keepdims=True), epsilon)
    log_probabilities = np.log(np.maximum(probabilities, epsilon))
    shannon = -np.sum(probabilities * log_probabilities, axis=-1)
    log_energy = np.sum(np.log(np.maximum(energy, epsilon)), axis=-1)
    tsallis_q2 = (1.0 - np.sum(np.square(probabilities), axis=-1))
    tsallis_q3 = (1.0 - np.sum(np.power(probabilities, 3.0), axis=-1)) / 2.0
    renyi_a2 = -np.log(np.maximum(np.sum(np.square(probabilities), axis=-1), epsilon))
    renyi_a3 = -0.5 * np.log(np.maximum(np.sum(np.power(probabilities, 3.0), axis=-1), epsilon))
    return np.stack([shannon, log_energy, tsallis_q2, tsallis_q3, renyi_a2, renyi_a3], axis=-1)


def _autoregressive_coefficients(values: np.ndarray, order: int = 10) -> np.ndarray:
    """Return Yule-Walker AR coefficients, vectorized across all EEG signals."""
    signals = np.asarray(values, dtype=np.float64)
    if signals.shape[-1] <= order:
        raise ValueError("AR order must be smaller than the number of samples")
    epsilon = np.finfo(np.float64).eps
    centered = signals - signals.mean(axis=-1, keepdims=True)
    scale = centered.std(axis=-1, keepdims=True)
    normalized = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > epsilon)
    spectrum = np.fft.rfft(normalized, n=2 * signals.shape[-1] - 1, axis=-1)
    autocovariance = np.fft.irfft(np.abs(spectrum) ** 2, n=2 * signals.shape[-1] - 1, axis=-1)[..., :order + 1]
    autocovariance /= float(signals.shape[-1])
    indices = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    system = autocovariance[..., indices]
    system += np.eye(order) * 1e-8
    coefficients = np.linalg.solve(system, autocovariance[..., 1:, np.newaxis])[..., 0]
    return np.where(scale > epsilon, coefficients, 0.0)


def _paper_frequency_features(
    values: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    *,
    segment_seconds: float,
    overlap_fraction: float,
) -> np.ndarray:
    nperseg = min(values.shape[-1], max(8, int(round(segment_seconds * sfreq))))
    noverlap = min(nperseg - 1, int(round(nperseg * overlap_fraction)))
    frequencies, psd = welch(values, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    powers = []
    for name in ("delta", "theta", "alpha", "beta"):
        low, high = map(float, bands[name])
        mask = (frequencies >= low) & (frequencies <= high if name == "beta" else frequencies < high)
        powers.append(trapezoid(psd[..., mask], frequencies[mask], axis=-1))
    band_powers = np.stack(powers, axis=-1)
    ratio = band_powers[..., 2] / np.maximum(band_powers[..., 1], np.finfo(np.float64).tiny)
    return np.concatenate([_autoregressive_coefficients(values), band_powers, ratio[..., np.newaxis]], axis=-1)


def extract_paper_features(
    windows: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    *,
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Extract the paper's 6 entropy, 17 statistical and 15 frequency features.

    Features are calculated per valid EEG window and channel. Amplitude-derived
    statistics use microvolts, while AR coefficients are fitted to standardized
    signals so they are scale invariant.
    """
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    microvolts = values * 1e6
    epsilon = np.finfo(np.float64).eps
    first = np.diff(microvolts, axis=-1)
    second = np.diff(microvolts, n=2, axis=-1)
    standard_deviation = np.std(microvolts, axis=-1)
    first_difference = np.mean(np.abs(first), axis=-1)
    second_difference = np.mean(np.abs(second), axis=-1)
    activity = np.var(microvolts, axis=-1)
    derivative_activity = np.var(first, axis=-1)
    second_derivative_activity = np.var(second, axis=-1)
    mobility = np.sqrt(derivative_activity / np.maximum(activity, epsilon))
    complexity = np.sqrt(second_derivative_activity / np.maximum(derivative_activity, epsilon)) / np.maximum(mobility, epsilon)
    teager = microvolts[..., 1:-1] ** 2 - microvolts[..., :-2] * microvolts[..., 2:]
    statistics = np.stack(
        [
            np.mean(microvolts, axis=-1), np.median(microvolts, axis=-1), standard_deviation,
            skew(microvolts, axis=-1, bias=False), kurtosis(microvolts, axis=-1, fisher=True, bias=False),
            np.max(microvolts, axis=-1), np.min(microvolts, axis=-1),
            first_difference, first_difference / np.maximum(standard_deviation, epsilon),
            second_difference, second_difference / np.maximum(standard_deviation, epsilon),
            np.mean(np.square(microvolts), axis=-1), np.mean(teager, axis=-1),
            np.log(np.maximum(np.sqrt(np.sum(np.square(first), axis=-1)), epsilon)),
            activity, mobility, complexity,
        ],
        axis=-1,
    )
    features = np.concatenate(
        [_paper_entropy(microvolts), statistics, _paper_frequency_features(values, sfreq, bands, segment_seconds=segment_seconds, overlap_fraction=overlap_fraction)],
        axis=-1,
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if features.shape[-1] != len(PAPER_FEATURE_NAMES):
        raise RuntimeError("Paper feature extraction produced an unexpected feature count")
    return features.astype(np.float32), list(PAPER_FEATURE_NAMES)


def cissa_components(
    windows: np.ndarray,
    *,
    n_components: int = PAPER_CISSA_COMPONENTS,
    embedding_length: int | None = None,
) -> np.ndarray:
    """CiSSA reconstruction following the method authors' MATLAB implementation.

    Uses no series extension (their H=2 option), the trajectory matrix,
    circulant lag-covariance eigenvectors, anti-diagonal averaging, and grouping
    of conjugate frequency pairs. The FFT-bin mask shortcut is not CiSSA.
    """
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    samples = values.shape[-1]
    length = int(embedding_length or min(samples // 2, 250))
    if n_components < 2 or length < n_components or length >= samples / 2:
        raise ValueError("Embedding length must support at least two ciSSA components")
    # Author code accepts a vector; flatten independent channel/window signals
    # and apply the same reference transform to each one.
    leading = values.shape[:-1]
    flattened = values.reshape(-1, samples)
    result = np.zeros((len(flattened), n_components, samples), dtype=np.float64)
    n_columns = samples - length + 1
    fourier = dft(length) / np.sqrt(length)
    representatives = np.arange(0, length // 2 + 1)
    groups = np.array_split(representatives, n_components)

    # Diagonal averaging of rank-one matrices is a linear convolution. This is
    # the reconstruction step in the authors' diagaver.m without materializing
    # each full L x N matrix.
    diagonal_lengths = np.convolve(np.ones(length), np.ones(n_columns))
    for signal_index, signal in enumerate(flattened):
        trajectory = np.lib.stride_tricks.sliding_window_view(signal, length)
        projected = np.fft.ifft(trajectory, axis=-1).T * np.sqrt(length)
        for component, group in enumerate(groups):
            reconstructed = np.zeros(samples, dtype=np.complex128)
            for frequency_index in group:
                reconstructed += fftconvolve(fourier[:, frequency_index], projected[frequency_index], mode="full")[:samples]
                partner = (-int(frequency_index)) % length
                if partner != frequency_index and partner not in group:
                    reconstructed += fftconvolve(fourier[:, partner], projected[partner], mode="full")[:samples]
            result[signal_index, component] = (reconstructed / diagonal_lengths).real
    result = result.reshape(*leading, n_components, samples)
    reconstructed = result.sum(axis=-2)
    if not np.allclose(reconstructed, values, rtol=1e-6, atol=1e-10):
        raise RuntimeError("ciSSA components do not reconstruct the input windows")
    return result.astype(np.float32)


def extract_paper_cissa_features(
    windows: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    *,
    n_components: int = PAPER_CISSA_COMPONENTS,
    embedding_length: int | None = None,
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Extract the paper's feature family for each ciSSA component."""
    components = cissa_components(windows, n_components=n_components, embedding_length=embedding_length)
    component_windows = components.reshape(-1, 1, components.shape[-1])
    extracted, names = extract_paper_features(
        component_windows, sfreq, bands, segment_seconds=segment_seconds, overlap_fraction=overlap_fraction
    )
    output = extracted.reshape(components.shape[0], components.shape[1], components.shape[-2], len(names))
    return output, names


def extract_debiased_wpli(
    windows: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    *,
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Estimate participant-level debiased squared wPLI matrices.

    Independent observations are Welch-style tapered segments pooled across all
    valid windows and frequency bins within a band. The debiased estimator can
    be slightly negative in finite samples; values are clipped to [0, 1] for
    stable weighted-graph construction. The returned shape is
    ``(bands, channels, channels)`` with a zero diagonal.
    """
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    if values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("wPLI requires at least two windows and two channels")
    nperseg = min(values.shape[-1], max(8, int(round(segment_seconds * sfreq))))
    noverlap = min(nperseg - 1, int(round(nperseg * overlap_fraction)))
    step = nperseg - noverlap
    starts = np.arange(0, values.shape[-1] - nperseg + 1, step, dtype=int)
    if len(starts) == 0:
        raise ValueError("No complete spectral segments for wPLI")
    segments = np.stack([values[..., start:start + nperseg] for start in starts], axis=2)
    segments = segments - segments.mean(axis=-1, keepdims=True)
    taper = get_window("hann", nperseg, fftbins=True)
    spectra = np.fft.rfft(segments * taper, axis=-1)
    # Observations x channels x frequencies.
    spectra = spectra.transpose(0, 2, 1, 3).reshape(-1, values.shape[1], spectra.shape[-1])
    frequencies = np.fft.rfftfreq(nperseg, d=1.0 / float(sfreq))
    names = list(bands)
    matrices = []
    epsilon = np.finfo(np.float64).eps
    for band_index, name in enumerate(names):
        low, high = map(float, bands[name])
        is_last = band_index == len(names) - 1
        selected = np.flatnonzero((frequencies >= low) & (frequencies <= high if is_last else frequencies < high))
        if len(selected) == 0:
            raise ValueError(f"No FFT bins available for connectivity band {name}")
        numerator = np.zeros((values.shape[1], values.shape[1]), dtype=np.float64)
        denominator = np.zeros_like(numerator)
        for frequency_index in selected:
            coefficients = spectra[:, :, frequency_index]
            imaginary = np.imag(coefficients[:, :, None] * coefficients[:, None, :].conj())
            sum_imag = imaginary.sum(axis=0)
            sum_abs = np.abs(imaginary).sum(axis=0)
            sum_squared = np.square(imaginary).sum(axis=0)
            # Pool frequency-specific debiased estimates using their denominator
            # as reliability weight; this avoids cancellation of opposite phase
            # directions between frequency bins in the same canonical band.
            numerator += np.square(sum_imag) - sum_squared
            denominator += np.square(sum_abs) - sum_squared
        matrix = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > epsilon)
        matrix = np.clip(matrix, 0.0, 1.0)
        matrix = 0.5 * (matrix + matrix.T)
        np.fill_diagonal(matrix, 0.0)
        matrices.append(matrix.astype(np.float32))
    return np.stack(matrices), names


def _channel_region(channel: str) -> str | None:
    name = str(channel).upper()
    if name.startswith(("FP", "AF")) or (name.startswith("F") and not name.startswith(("FC", "FT"))):
        return "frontal"
    if name.startswith("FC"):
        return "frontocentral"
    if name.startswith("C") and not name.startswith("CP"):
        return "central"
    if name.startswith(("FT", "TP", "T")):
        return "temporal"
    if name.startswith("CP") or (name.startswith("P") and not name.startswith("PO")):
        return "parietal"
    if name.startswith(("PO", "O", "I")):
        return "occipital"
    return None


def connectivity_graph_features(
    matrices: np.ndarray,
    bands: Sequence[str],
    channels: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Convert band-wise wPLI matrices into compact threshold-free summaries."""
    values = np.asarray(matrices, dtype=np.float64)
    n_bands, n_channels = len(bands), len(channels)
    if values.shape != (n_bands, n_channels, n_channels):
        raise ValueError("Connectivity matrices must have shape (bands, channels, channels)")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Connectivity matrices must be finite and bounded by [0, 1]")
    region_indices = {
        region: np.asarray([index for index, channel in enumerate(channels) if _channel_region(channel) == region])
        for region in CONNECTIVITY_REGIONS
    }
    metric_names = CONNECTIVITY_GLOBAL_FEATURE_NAMES + [f"{region}_strength" for region in CONNECTIVITY_REGIONS]
    rows = []
    upper = np.triu_indices(n_channels, 1)
    for matrix in values:
        weight = 0.5 * (matrix + matrix.T)
        np.fill_diagonal(weight, 0.0)
        edges = weight[upper]
        distance = np.full_like(weight, np.inf)
        positive = weight > 0
        distance[positive] = 1.0 / weight[positive]
        np.fill_diagonal(distance, 0.0)
        for intermediate in range(n_channels):
            distance = np.minimum(distance, distance[:, intermediate, None] + distance[None, intermediate, :])
        path_values = distance[upper]
        finite_paths = path_values[np.isfinite(path_values)]
        efficiency = np.divide(1.0, path_values, out=np.zeros_like(path_values), where=np.isfinite(path_values) & (path_values > 0))
        root_weight = np.cbrt(weight)
        triangle_strength = np.diag(root_weight @ root_weight @ root_weight)
        degree = np.count_nonzero(weight > 0, axis=1)
        clustering = np.divide(
            triangle_strength,
            degree * (degree - 1),
            out=np.zeros_like(triangle_strength),
            where=degree > 1,
        )
        node_strength = weight.sum(axis=1) / max(1, n_channels - 1)
        row = [
            float(edges.mean()) if len(edges) else 0.0,
            float(edges.std()) if len(edges) else 0.0,
            float(efficiency.mean()) if len(efficiency) else 0.0,
            float(finite_paths.mean()) if len(finite_paths) else 0.0,
            float(clustering.mean()),
        ]
        row.extend(float(node_strength[index].mean()) if len(index) else 0.0 for index in region_indices.values())
        rows.append(row)
    feature_names = [f"{band}__{metric}__connectivity" for band in bands for metric in metric_names]
    return np.asarray(rows, dtype=np.float32).reshape(-1), feature_names


def feature_names(channels: Sequence[str], bands: Sequence[str], feature_set: str) -> list[str]:
    return [f"{channel}__{band}__{feature_set}" for channel in channels for band in bands]


def artifact_is_current(path: str | Path, expected_hash: str) -> bool:
    artifact = Path(path)
    if not artifact.exists():
        return False
    try:
        with np.load(artifact, allow_pickle=False) as data:
            return str(data["config_hash"].item()) == expected_hash
    except (OSError, KeyError, ValueError):
        return False


def load_subject_artifact(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def aggregate_subject_artifacts(
    manifest: pd.DataFrame,
    artifact_root: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Create one model-ready row per QC-passing participant."""
    root = Path(artifact_root)
    rows: list[dict[str, Any]] = []
    expected_schema: tuple[list[str], list[str]] | None = None
    for record in manifest.to_dict("records"):
        path_value = record.get("artifact_path")
        path = Path(path_value) if isinstance(path_value, (str, Path)) and str(path_value) else root / record["cohort"] / f"{record['participant_id']}.npz"
        if not path.exists():
            path = root / record["cohort"] / f"{record['participant_id']}.npz"
        if not path.exists():
            continue
        artifact = load_subject_artifact(path)
        qc_pass = bool(artifact["qc_pass"].item())
        base = {
            "participant_id": record["participant_id"],
            "cohort": record["cohort"],
            "role": record["role"],
            "label": int(record["label"]),
            "diagnosis": record["diagnosis"],
            "acquisition": record["acquisition"],
            "age": record.get("age", np.nan),
            "sex": record.get("sex", np.nan),
            "medication_cpz": record.get("medication_cpz", np.nan),
            "qc_pass": qc_pass,
            "exclusion_reason": str(artifact["exclusion_reason"].item()),
            "artifact_path": str(path),
            "n_valid_windows": int(artifact["n_valid_windows"].item()),
        }
        if qc_pass:
            channels = [str(value) for value in artifact["channels"]]
            bands = [str(value) for value in artifact["bands"]]
            schema = (channels, bands)
            if expected_schema is None:
                expected_schema = schema
            elif schema != expected_schema:
                raise ValueError(f"Feature schema mismatch for {record['participant_id']}")
            for key, suffix in (("x_relative", "rel"), ("x_log_absolute", "logabs")):
                tensor = np.asarray(artifact[key])
                expected_shape = (len(channels), len(bands))
                if tensor.ndim != 3 or tensor.shape[1:] != expected_shape or tensor.shape[0] == 0:
                    raise ValueError(f"Invalid {key} tensor shape for {record['participant_id']}: {tensor.shape}")
                if not np.isfinite(tensor).all():
                    raise ValueError(f"Non-finite {key} values for {record['participant_id']}")
                subject_mean = tensor.mean(axis=0).reshape(-1)
                base.update(dict(zip(feature_names(channels, bands, suffix), subject_mean)))
            for key, names_key, suffix in (
                ("x_entropy", "entropy_names", "entropy"),
                ("x_statistical", "statistical_names", "stat"),
            ):
                tensor = np.asarray(artifact[key])
                names = [str(value) for value in artifact[names_key]]
                expected_shape = (len(channels), len(names))
                if tensor.ndim != 3 or tensor.shape[1:] != expected_shape or tensor.shape[0] == 0:
                    raise ValueError(f"Invalid {key} tensor shape for {record['participant_id']}: {tensor.shape}")
                if not np.isfinite(tensor).all():
                    raise ValueError(f"Non-finite {key} values for {record['participant_id']}")
                subject_mean = tensor.mean(axis=0).reshape(-1)
                base.update(dict(zip(feature_names(channels, names, suffix), subject_mean)))
            if "x_paper_raw" in artifact:
                paper_names = [str(value) for value in artifact["paper_feature_names"]]
                raw = np.asarray(artifact["x_paper_raw"])
                expected_shape = (len(channels), len(paper_names))
                if raw.ndim != 3 or raw.shape[1:] != expected_shape or raw.shape[0] == 0:
                    raise ValueError(f"Invalid x_paper_raw tensor shape for {record['participant_id']}: {raw.shape}")
                if not np.isfinite(raw).all():
                    raise ValueError(f"Non-finite x_paper_raw values for {record['participant_id']}")
                raw_names = [f"{channel}__{name}__paper_raw" for channel in channels for name in paper_names]
                base.update(dict(zip(raw_names, raw.mean(axis=0).reshape(-1))))
                cissa = np.asarray(artifact["x_paper_cissa"])
                expected_cissa_shape = (len(channels), PAPER_CISSA_COMPONENTS, len(paper_names))
                if cissa.ndim != 4 or cissa.shape[1:] != expected_cissa_shape or cissa.shape[0] == 0:
                    raise ValueError(f"Invalid x_paper_cissa tensor shape for {record['participant_id']}: {cissa.shape}")
                if not np.isfinite(cissa).all():
                    raise ValueError(f"Non-finite x_paper_cissa values for {record['participant_id']}")
                cissa_names = [
                    f"{channel}__cissa_{component + 1:02d}__{name}__paper_cissa"
                    for channel in channels
                    for component in range(PAPER_CISSA_COMPONENTS)
                    for name in paper_names
                ]
                base.update(dict(zip(cissa_names, cissa.mean(axis=0).reshape(-1))))
            connectivity = np.asarray(artifact["x_connectivity"])
            connectivity_values, connectivity_names = connectivity_graph_features(connectivity, bands, channels)
            base.update(dict(zip(connectivity_names, connectivity_values)))
        rows.append(base)
    table = pd.DataFrame(rows)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(destination, index=False)
    return table


def save_feature_schema(channels: Sequence[str], bands: Sequence[str], directory: str | Path) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / "channels.json").write_text(json.dumps(list(channels), indent=2), encoding="utf-8")
    (root / "bands.json").write_text(json.dumps(list(bands), indent=2), encoding="utf-8")
    (root / "feature_families.json").write_text(
        json.dumps(
            {
                "primary": ["relative_band_power", "spectral_entropy", "statistical"],
                "connectivity": {
                    "estimator": "debiased_squared_wpli",
                    "bands": list(bands),
                    "global": list(CONNECTIVITY_GLOBAL_FEATURE_NAMES),
                    "regional_strength": list(CONNECTIVITY_REGIONS),
                },
                "band_power": list(bands),
                "entropy": list(ENTROPY_FEATURE_NAMES),
                "statistical": list(STATISTICAL_FEATURE_NAMES),
                "ablation": ["log_absolute_band_power"],
                "paper": {
                    "raw_features_per_channel": list(PAPER_FEATURE_NAMES),
                    "cissa_components": PAPER_CISSA_COMPONENTS,
                    "cissa_embedding_length": 250,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
