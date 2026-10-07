"""Automated, diagnosis-blind EEG preprocessing."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from .config import config_hash
from .data import canonical_channel_name
from .features import artifact_is_current, extract_bandpower


def _robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(values)
    return 0.67448975 * (values - median) / mad


def detect_bad_channels(data: np.ndarray, sfreq: float, settings: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Detect flat, power-outlier, and poorly correlated channels.

    ``data`` must be shaped channels by samples and expressed in volts.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("data must have shape (channels, samples)")
    ranges_uv = np.ptp(values, axis=1) * 1e6
    flat = ranges_uv < float(settings["flat_range_uv"])

    nperseg = min(values.shape[-1], max(256, int(round(2 * sfreq))))
    frequencies, psd = welch(values, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (frequencies >= float(settings["l_freq"])) & (frequencies <= float(settings["h_freq"]))
    power = trapezoid(psd[:, mask], frequencies[mask], axis=-1)
    log_power = np.log10(np.maximum(power, np.finfo(float).tiny))
    power_outlier = np.abs(_robust_z(log_power)) > float(settings["bad_log_power_z"])

    stride = max(1, int(round(sfreq / 100.0)))
    reduced = values[:, ::stride]
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.corrcoef(reduced)
    np.fill_diagonal(correlation, np.nan)
    absolute_correlation = np.abs(correlation)
    median_correlation = np.asarray(
        [np.nanmedian(row) if np.isfinite(row).any() else np.nan for row in absolute_correlation]
    )
    low_correlation = median_correlation < float(settings["low_correlation_threshold"])
    return {
        "flat": flat,
        "power_outlier": power_outlier,
        "low_correlation": low_correlation,
        "combined": flat | power_outlier | low_correlation,
        "log_power": log_power,
        "median_correlation": median_correlation,
    }


def valid_window_mask(windows: np.ndarray, settings: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Apply fixed, label-independent window rejection rules."""
    values = np.asarray(windows, dtype=np.float64)
    peak_to_peak_uv = np.ptp(values, axis=-1).max(axis=1) * 1e6
    min_channel_std_uv = np.std(values, axis=-1).min(axis=1) * 1e6
    rms_uv = np.sqrt(np.mean(values**2, axis=(1, 2))) * 1e6
    rms_z = np.abs(_robust_z(rms_uv))
    amplitude_ok = peak_to_peak_uv <= float(settings["epoch_peak_to_peak_uv"])
    flat_ok = min_channel_std_uv >= float(settings["epoch_flat_std_uv"])
    rms_ok = rms_z <= float(settings["epoch_rms_z"])
    return amplitude_ok & flat_ok & rms_ok, {
        "peak_to_peak_uv": peak_to_peak_uv,
        "min_channel_std_uv": min_channel_std_uv,
        "rms_uv": rms_uv,
        "rms_z": rms_z,
    }


def _ica_component_count(data: np.ndarray, variance_fraction: float, cap: int) -> int:
    covariance = np.cov(data)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)[::-1]
    if eigenvalues.sum() == 0:
        return min(cap, max(2, data.shape[0] - 1))
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    n_components = int(np.searchsorted(cumulative, variance_fraction) + 1)
    return max(2, min(cap, data.shape[0] - 1, n_components))


def _save_artifact(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def _failure_payload(
    channels: Sequence[str], bands: Sequence[str], cfg_hash: str, reason: str
) -> dict[str, Any]:
    shape = (0, len(channels), len(bands))
    return {
        "x_log_absolute": np.empty(shape, dtype=np.float32),
        "x_relative": np.empty(shape, dtype=np.float32),
        "channels": np.asarray(channels),
        "bands": np.asarray(bands),
        "valid_window_indices": np.empty(0, dtype=np.int32),
        "qc_pass": np.asarray(False),
        "exclusion_reason": np.asarray(reason),
        "n_total_windows": np.asarray(0),
        "n_valid_windows": np.asarray(0),
        "bad_channels": np.asarray([], dtype=str),
        "ica_excluded": np.asarray([], dtype=np.int32),
        "config_hash": np.asarray(cfg_hash),
    }


def preprocess_subject(
    record: Mapping[str, Any],
    config: Mapping[str, Any],
    common_channels: Sequence[str],
    output_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Preprocess one BrainVision recording and save a resumable artifact."""
    import mne
    from mne.preprocessing import ICA

    settings = config["preprocessing"]
    cfg_hash = config_hash(config)
    destination = Path(output_path)
    if not force and artifact_is_current(destination, cfg_hash):
        with np.load(destination, allow_pickle=False) as data:
            return {
                "status": "skipped",
                "qc_pass": bool(data["qc_pass"].item()),
                "exclusion_reason": str(data["exclusion_reason"].item()),
                "n_valid_windows": int(data["n_valid_windows"].item()),
                "artifact_path": str(destination),
            }

    bands = list(settings["bands"])
    vhdr_path = Path(str(record["vhdr_path"]))
    if not vhdr_path.exists():
        payload = _failure_payload(common_channels, bands, cfg_hash, "missing_brainvision_header")
        _save_artifact(destination, payload)
        return {"status": "failed", "qc_pass": False, "exclusion_reason": "missing_brainvision_header", "artifact_path": str(destination)}

    mne.set_log_level("WARNING")
    try:
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=False, verbose="ERROR")
        rename = {name: canonical_channel_name(name) for name in raw.ch_names}
        raw.rename_channels(rename)
        supplied_types = json.loads(record.get("channel_types", "{}") or "{}")
        type_mapping = {}
        for name in raw.ch_names:
            kind = str(supplied_types.get(name, "")).upper()
            if kind in {"EOG", "ECG", "MISC"}:
                type_mapping[name] = kind.lower()
            elif name in common_channels:
                type_mapping[name] = "eeg"
        if type_mapping:
            raw.set_channel_types(type_mapping, on_unit_change="ignore")
        auxiliary = [name for name in raw.ch_names if raw.get_channel_types(picks=[name])[0] in {"eog", "ecg"}]
        missing = [name for name in common_channels if name not in raw.ch_names]
        if missing:
            reason = "missing_common_channels:" + ",".join(missing)
            _save_artifact(destination, _failure_payload(common_channels, bands, cfg_hash, reason))
            return {"status": "failed", "qc_pass": False, "exclusion_reason": reason, "artifact_path": str(destination)}
        raw.pick(list(common_channels) + auxiliary)
        raw.load_data()
        raw.set_montage("standard_1005", match_case=False, on_missing="warn")
        raw.filter(float(settings["l_freq"]), float(settings["h_freq"]), picks="eeg", phase="zero")
        raw.resample(float(settings["target_sfreq"]))

        eeg_data = raw.get_data(picks=list(common_channels))
        bad_report = detect_bad_channels(eeg_data, raw.info["sfreq"], settings)
        bad_channels = [channel for channel, bad in zip(common_channels, bad_report["combined"]) if bad]
        if len(bad_channels) / len(common_channels) > float(settings["max_bad_channel_fraction"]):
            reason = f"too_many_bad_channels:{len(bad_channels)}"
            payload = _failure_payload(common_channels, bands, cfg_hash, reason)
            payload["bad_channels"] = np.asarray(bad_channels)
            _save_artifact(destination, payload)
            return {"status": "failed", "qc_pass": False, "exclusion_reason": reason, "artifact_path": str(destination)}
        raw.info["bads"] = bad_channels
        if bad_channels:
            raw.interpolate_bads(reset_bads=True)

        ica_excluded: list[int] = []
        if auxiliary:
            n_components = _ica_component_count(
                raw.get_data(picks=list(common_channels)),
                float(settings["ica_variance_fraction"]),
                int(settings["ica_max_components"]),
            )
            ica = ICA(n_components=n_components, random_state=int(config["project"]["seed"]), max_iter="auto")
            ica.fit(raw, picks=list(common_channels), decim=2, verbose="ERROR")
            scored: dict[int, float] = {}
            for channel in auxiliary:
                channel_type = raw.get_channel_types(picks=[channel])[0]
                try:
                    if channel_type == "eog":
                        indices, scores = ica.find_bads_eog(raw, ch_name=channel, threshold=float(settings["ica_score_threshold"]), verbose="ERROR")
                    else:
                        indices, scores = ica.find_bads_ecg(raw, ch_name=channel, threshold=float(settings["ica_score_threshold"]), method="correlation", verbose="ERROR")
                    for index in indices:
                        scored[index] = max(scored.get(index, 0.0), abs(float(scores[index])))
                except (RuntimeError, ValueError):
                    continue
            limit = int(settings["ica_max_excluded_components"])
            ica_excluded = [index for index, _ in sorted(scored.items(), key=lambda item: item[1], reverse=True)[:limit]]
            if ica_excluded:
                ica.exclude = ica_excluded
                ica.apply(raw, verbose="ERROR")

        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        crop = float(settings["edge_crop_seconds"])
        if raw.times[-1] <= 2 * crop + float(settings["window_seconds"]):
            raise ValueError("recording_too_short_after_edge_crop")
        raw.crop(tmin=crop, tmax=raw.times[-1] - crop)
        epochs = mne.make_fixed_length_epochs(
            raw,
            duration=float(settings["window_seconds"]),
            overlap=0.0,
            preload=True,
            reject_by_annotation=True,
            verbose="ERROR",
        )
        epochs.pick(list(common_channels))
        windows = epochs.get_data(copy=False)
        mask, window_report = valid_window_mask(windows, settings)
        valid = windows[mask]
        n_total = len(windows)
        min_count = int(settings["min_valid_windows"])
        min_fraction = float(settings["min_valid_fraction"])
        qc_pass = len(valid) >= min_count and (len(valid) / max(1, n_total)) >= min_fraction
        reason = "" if qc_pass else f"insufficient_valid_windows:{len(valid)}/{n_total}"
        if qc_pass:
            x_log_absolute, x_relative, band_names = extract_bandpower(
                valid,
                raw.info["sfreq"],
                settings["bands"],
                float(settings["welch_segment_seconds"]),
                float(settings["welch_overlap_fraction"]),
            )
        else:
            band_names = bands
            empty_shape = (0, len(common_channels), len(bands))
            x_log_absolute = np.empty(empty_shape, dtype=np.float32)
            x_relative = np.empty(empty_shape, dtype=np.float32)
        payload = {
            "x_log_absolute": x_log_absolute,
            "x_relative": x_relative,
            "channels": np.asarray(common_channels),
            "bands": np.asarray(band_names),
            "valid_window_indices": np.flatnonzero(mask).astype(np.int32),
            "qc_pass": np.asarray(qc_pass),
            "exclusion_reason": np.asarray(reason),
            "n_total_windows": np.asarray(n_total),
            "n_valid_windows": np.asarray(len(valid)),
            "bad_channels": np.asarray(bad_channels),
            "ica_excluded": np.asarray(ica_excluded, dtype=np.int32),
            "peak_to_peak_uv": window_report["peak_to_peak_uv"].astype(np.float32),
            "epoch_rms_uv": window_report["rms_uv"].astype(np.float32),
            "config_hash": np.asarray(cfg_hash),
        }
        _save_artifact(destination, payload)
        return {
            "status": "processed",
            "qc_pass": qc_pass,
            "exclusion_reason": reason,
            "n_bad_channels": len(bad_channels),
            "n_ica_excluded": len(ica_excluded),
            "n_total_windows": n_total,
            "n_valid_windows": len(valid),
            "artifact_path": str(destination),
        }
    except Exception as error:
        reason = f"preprocessing_error:{type(error).__name__}:{error}"
        _save_artifact(destination, _failure_payload(common_channels, bands, cfg_hash, reason))
        return {"status": "failed", "qc_pass": False, "exclusion_reason": reason, "artifact_path": str(destination)}


def preprocess_manifest(
    manifest: pd.DataFrame,
    config: Mapping[str, Any],
    common_channels: Sequence[str],
    artifact_root: str | Path,
    *,
    limit: int | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process a cohort incrementally; failures do not stop later subjects."""
    updated = manifest.copy()
    reports: list[dict[str, Any]] = []
    selected_indices = list(updated.index[:limit] if limit is not None else updated.index)
    root = Path(artifact_root)
    for index in selected_indices:
        record = updated.loc[index].to_dict()
        destination = root / record["cohort"] / f"{record['participant_id']}.npz"
        report = preprocess_subject(record, config, common_channels, destination, force=force)
        report.update({"participant_id": record["participant_id"], "cohort": record["cohort"]})
        reports.append(report)
        updated.at[index, "artifact_path"] = str(destination)
        updated.at[index, "qc_pass"] = bool(report["qc_pass"])
        updated.at[index, "exclusion_reason"] = report.get("exclusion_reason", "")
    return updated, pd.DataFrame(reports)


def runtime_metadata(config: Mapping[str, Any]) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    import mne
    import scipy
    import sklearn

    packages = {}
    for package in (
        "mne-bids",
        "neuroHarmonize",
        "scikit-learn",
        "shap",
        "xgboost",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "config_hash": config_hash(config),
        "preprocessing_version": str(config["project"]["feature_version"]),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "mne": mne.__version__,
        "scikit_learn": sklearn.__version__,
        "packages": packages,
    }
