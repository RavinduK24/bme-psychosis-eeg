"""Spectral feature extraction and processed-artifact aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import get_window, welch
from scipy.stats import kurtosis, skew


ENTROPY_FEATURE_NAMES = ["spectral_entropy"]
STATISTICAL_FEATURE_NAMES = ["variance_uv2", "rms_uv", "peak_to_peak_uv", "skewness", "kurtosis"]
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
            },
            indent=2,
        ),
        encoding="utf-8",
    )
