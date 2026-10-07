"""Spectral feature extraction and processed-artifact aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch


def extract_bandpower(
    windows: np.ndarray,
    sfreq: float,
    bands: Mapping[str, Sequence[float]],
    segment_seconds: float = 2.0,
    overlap_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return log-absolute and relative Welch power."""
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    nperseg = min(values.shape[-1], max(8, int(round(segment_seconds * sfreq))))
    noverlap = min(nperseg - 1, int(round(nperseg * overlap_fraction)))
    frequencies, psd = welch(values, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    total_mask = (frequencies >= 1.0) & (frequencies <= 45.0)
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
        path = Path(path_value) if path_value else root / record["cohort"] / f"{record['participant_id']}.npz"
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
