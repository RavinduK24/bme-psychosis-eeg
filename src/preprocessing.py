"""Automated, diagnosis-blind EEG preprocessing."""

from __future__ import annotations

import json
import os
import platform
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from .config import config_hash
from .data import canonical_channel_name
from .features import (
    ENTROPY_FEATURE_NAMES,
    PAPER_CISSA_COMPONENTS,
    PAPER_FEATURE_NAMES,
    STATISTICAL_FEATURE_NAMES,
    artifact_is_current,
    extract_bandpower,
    extract_debiased_wpli,
    extract_entropy_and_statistics,
    extract_paper_cissa_features,
    extract_paper_features,
)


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
    method = settings.get("channel_correlation_method", "legacy_median")
    dropout = np.zeros(values.shape[0], dtype=bool)
    if method == "pyprep_windowed":
        import mne
        from pyprep import NoisyChannels

        names = [f"QC{index:03d}" for index in range(len(values))]
        qc_raw = mne.io.RawArray(values.copy(), mne.create_info(names, sfreq, "eeg"), verbose="ERROR")
        detector = NoisyChannels(qc_raw, do_detrend=True, random_state=2026)
        detector.find_bad_by_correlation(
            correlation_secs=float(settings.get("channel_correlation_seconds", 1.0)),
            correlation_threshold=float(settings["low_correlation_threshold"]),
            frac_bad=float(settings.get("channel_correlation_bad_fraction", 0.01)),
        )
        low_correlation = np.isin(names, detector.bad_by_correlation)
        dropout = np.isin(names, detector.bad_by_dropout)
    elif method != "legacy_median":
        raise ValueError(f"Unknown channel_correlation_method: {method}")
    return {
        "flat": flat,
        "power_outlier": power_outlier,
        "low_correlation": low_correlation,
        "combined": flat | power_outlier | low_correlation | dropout,
        "dropout": dropout,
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
        "x_clean_eeg": np.empty((0, len(channels), 0), dtype=np.float32),
        "x_log_absolute": np.empty(shape, dtype=np.float32),
        "x_relative": np.empty(shape, dtype=np.float32),
        "x_entropy": np.empty((0, len(channels), len(ENTROPY_FEATURE_NAMES)), dtype=np.float32),
        "x_statistical": np.empty((0, len(channels), len(STATISTICAL_FEATURE_NAMES)), dtype=np.float32),
        "x_connectivity": np.empty((len(bands), len(channels), len(channels)), dtype=np.float32),
        "x_paper_raw": np.empty((0, len(channels), len(PAPER_FEATURE_NAMES)), dtype=np.float32),
        "x_paper_cissa": np.empty((0, len(channels), PAPER_CISSA_COMPONENTS, len(PAPER_FEATURE_NAMES)), dtype=np.float32),
        "channels": np.asarray(channels),
        "bands": np.asarray(bands),
        "entropy_names": np.asarray(ENTROPY_FEATURE_NAMES),
        "statistical_names": np.asarray(STATISTICAL_FEATURE_NAMES),
        "paper_feature_names": np.asarray(PAPER_FEATURE_NAMES),
        "valid_window_indices": np.empty(0, dtype=np.int32),
        "qc_pass": np.asarray(False),
        "exclusion_reason": np.asarray(reason),
        "n_total_windows": np.asarray(0),
        "n_valid_windows": np.asarray(0),
        "bad_channels": np.asarray([], dtype=str),
        "ica_excluded": np.asarray([], dtype=np.int32),
        "ica_labels": np.asarray([], dtype=str),
        "ica_probabilities": np.asarray([], dtype=np.float32),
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
    from mne_icalabel import label_components
    from mne.preprocessing import ICA

    settings = config["preprocessing"]
    cfg_hash = config_hash(config)
    destination = Path(output_path)
    if not force and artifact_is_current(destination, cfg_hash):
        with np.load(destination, allow_pickle=False) as data:
            cached = {
                "status": "skipped",
                "qc_pass": bool(data["qc_pass"].item()),
                "exclusion_reason": str(data["exclusion_reason"].item()),
                "n_total_windows": int(data["n_total_windows"].item()),
                "n_valid_windows": int(data["n_valid_windows"].item()),
                "n_bad_channels": len(data["bad_channels"]),
                "n_ica_excluded": len(data["ica_excluded"]),
                "artifact_path": str(destination),
            }
        if not cached["exclusion_reason"].startswith(("preprocessing_error:", "missing_brainvision_header")):
            return cached

    bands = list(settings["bands"])
    vhdr_path = Path(str(record["vhdr_path"]))
    if not vhdr_path.exists():
        payload = _failure_payload(common_channels, bands, cfg_hash, "missing_brainvision_header")
        _save_artifact(destination, payload)
        return {"status": "failed", "qc_pass": False, "exclusion_reason": "missing_brainvision_header", "artifact_path": str(destination)}

    mne.set_log_level("WARNING")
    try:
        reader = mne.io.read_raw_edf if vhdr_path.suffix.lower() == ".edf" else mne.io.read_raw_brainvision
        raw = reader(vhdr_path, preload=False, verbose="ERROR")
        supplied_types = json.loads(record.get("channel_types", "{}") or "{}")
        # The released EEGLAB-exported headers use EEG001..EEG064, while
        # channels.tsv supplies electrode names in recording order (BIDS).
        generic = all(re.fullmatch(r"(?:EEG|EOG|ECG)0*" + str(i), name) is not None
                      for i, name in enumerate(raw.ch_names, start=1))
        if generic:
            if len(supplied_types) != len(raw.ch_names):
                raise ValueError("channels.tsv count differs from generic BrainVision header")
            raw.rename_channels(dict(zip(raw.ch_names, supplied_types)))
        rename = {name: canonical_channel_name(name) for name in raw.ch_names}
        raw.rename_channels(rename)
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
        raw.set_montage(str(settings["montage"]), match_case=False, on_missing="warn")
        notch_frequency = float(settings["notch_frequency"])
        if notch_frequency < raw.info["sfreq"] / 2.0:
            raw.notch_filter([notch_frequency], picks="eeg", phase="zero")
        raw.resample(float(settings["target_sfreq"]))
        # Fit and label ICA on 1–100 Hz as recommended by ICLabel. Both copies
        # share channels and reference; model input uses the configured band.
        ica_raw = raw.copy()
        ica_raw.filter(
            float(settings.get("ica_l_freq", 1.0)),
            float(settings["ica_h_freq"]),
            picks="eeg",
            phase="zero",
        )
        raw.filter(float(settings["l_freq"]), float(settings["h_freq"]), picks="eeg", phase="zero")

        eeg_data = raw.get_data(picks=list(common_channels))
        bad_report = detect_bad_channels(eeg_data, raw.info["sfreq"], settings)
        bad_channels = [channel for channel, bad in zip(common_channels, bad_report["combined"]) if bad]
        if len(bad_channels) / len(common_channels) > float(settings["max_bad_channel_fraction"]):
            reason = f"too_many_bad_channels:{len(bad_channels)}"
            payload = _failure_payload(common_channels, bands, cfg_hash, reason)
            payload["bad_channels"] = np.asarray(bad_channels)
            for criterion in ("flat", "power_outlier", "low_correlation", "dropout"):
                payload[f"channel_qc_{criterion}"] = bad_report[criterion]
            _save_artifact(destination, payload)
            return {"status": "failed", "qc_pass": False, "exclusion_reason": reason, "artifact_path": str(destination)}
        raw.info["bads"] = bad_channels
        ica_raw.info["bads"] = bad_channels
        if bad_channels:
            raw.interpolate_bads(reset_bads=True)
            ica_raw.interpolate_bads(reset_bads=True)

        # ICLabel is designed for common-average referenced data and extended
        # Infomax ICA. The reference remains in place after artifact removal.
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        ica_raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        ica_excluded: list[int] = []
        n_components = _ica_component_count(
            ica_raw.get_data(picks=list(common_channels)),
            float(settings["ica_variance_fraction"]),
            int(settings["ica_max_components"]),
        )
        ica = ICA(
            n_components=n_components,
            method="infomax",
            fit_params={"extended": True},
            random_state=int(config["project"]["seed"]),
            max_iter="auto",
        )
        fit_raw = ica_raw.copy()
        fit_seconds = float(settings["ica_fit_max_seconds"])
        if fit_raw.times[-1] > fit_seconds:
            fit_raw.crop(tmin=0.0, tmax=fit_seconds, include_tmax=False)
        # MNE ICA decimation does not apply an anti-alias filter. The optional
        # corrected configuration keeps the 1–100 Hz fit data at 250 Hz.
        ica.fit(fit_raw, picks=list(common_channels),
                decim=int(settings.get("ica_fit_decim", 2)), verbose="ERROR")
        component_labels = label_components(ica_raw, ica, method="iclabel")
        ica_labels = [str(label) for label in component_labels["labels"]]
        ica_probabilities = np.asarray(component_labels["y_pred_proba"], dtype=float)
        rejected_labels = set(settings["iclabel_exclude_labels"])
        threshold = float(settings["iclabel_probability_threshold"])
        candidates = [
            (index, float(probability))
            for index, (label, probability) in enumerate(zip(ica_labels, ica_probabilities))
            if label in rejected_labels and float(probability) >= threshold
        ]
        limit = int(settings["ica_max_excluded_components"])
        ica_excluded = [index for index, _ in sorted(candidates, key=lambda item: item[1], reverse=True)[:limit]]
        if ica_excluded:
            ica.exclude = ica_excluded
            ica.apply(raw, verbose="ERROR")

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
        n_total = len(epochs.selection) + sum(bool(reason) for reason in epochs.drop_log)
        min_count = int(settings["min_valid_windows"])
        min_fraction = float(settings["min_valid_fraction"])
        qc_pass = len(valid) >= min_count and (len(valid) / max(1, n_total)) >= min_fraction
        reason = "" if qc_pass else f"insufficient_valid_windows:{len(valid)}/{n_total}"
        if qc_pass:
            # Preserve the artifact-cleaned waveform for direct time-series
            # models. Values remain in MNE's native volts; scaling is fitted
            # separately inside every training fold.
            x_clean_eeg = valid.astype(np.float32, copy=True)
            x_log_absolute, x_relative, band_names = extract_bandpower(
                valid,
                raw.info["sfreq"],
                settings["bands"],
                float(settings["welch_segment_seconds"]),
                float(settings["welch_overlap_fraction"]),
                (float(settings["l_freq"]), float(settings["h_freq"])),
            )
            x_entropy, x_statistical, entropy_names, statistical_names = extract_entropy_and_statistics(
                valid,
                raw.info["sfreq"],
                segment_seconds=float(settings["welch_segment_seconds"]),
                overlap_fraction=float(settings["welch_overlap_fraction"]),
                frequency_range=(float(settings["l_freq"]), float(settings["h_freq"])),
            )
            x_connectivity, connectivity_bands = extract_debiased_wpli(
                valid,
                raw.info["sfreq"],
                settings["bands"],
                segment_seconds=float(settings["welch_segment_seconds"]),
                overlap_fraction=float(settings["welch_overlap_fraction"]),
            )
            if connectivity_bands != band_names:
                raise ValueError("Connectivity and power band order differs")
            # The ciSSA FEP study used the first three continuous recording
            # minutes. Keep that signal intact for the paper-derived family;
            # the main proposal models still use independently QC'd windows.
            paper_raw = raw.copy()
            paper_seconds = min(180.0, float(paper_raw.times[-1]))
            paper_raw.crop(tmin=0.0, tmax=paper_seconds, include_tmax=False)
            paper_input = paper_raw.get_data(picks=list(common_channels))[None, ...]
            x_paper_raw, paper_feature_names = extract_paper_features(
                paper_input,
                raw.info["sfreq"],
                settings["bands"],
                segment_seconds=float(settings["welch_segment_seconds"]),
                overlap_fraction=float(settings["welch_overlap_fraction"]),
            )
            x_paper_cissa, paper_cissa_names = extract_paper_cissa_features(
                paper_input,
                raw.info["sfreq"],
                settings["bands"],
                n_components=int(settings["paper_cissa_components"]),
                embedding_length=int(settings["paper_cissa_embedding_length"]),
                segment_seconds=float(settings["welch_segment_seconds"]),
                overlap_fraction=float(settings["welch_overlap_fraction"]),
            )
            if paper_cissa_names != paper_feature_names:
                raise ValueError("Raw and ciSSA paper feature names differ")
        else:
            x_clean_eeg = np.empty((0, len(common_channels), 0), dtype=np.float32)
            band_names = bands
            empty_shape = (0, len(common_channels), len(bands))
            x_log_absolute = np.empty(empty_shape, dtype=np.float32)
            x_relative = np.empty(empty_shape, dtype=np.float32)
            entropy_names = list(ENTROPY_FEATURE_NAMES)
            statistical_names = list(STATISTICAL_FEATURE_NAMES)
            x_entropy = np.empty((0, len(common_channels), len(entropy_names)), dtype=np.float32)
            x_statistical = np.empty((0, len(common_channels), len(statistical_names)), dtype=np.float32)
            x_connectivity = np.empty((len(bands), len(common_channels), len(common_channels)), dtype=np.float32)
            paper_feature_names = list(PAPER_FEATURE_NAMES)
            x_paper_raw = np.empty((0, len(common_channels), len(paper_feature_names)), dtype=np.float32)
            x_paper_cissa = np.empty((0, len(common_channels), int(settings["paper_cissa_components"]), len(paper_feature_names)), dtype=np.float32)
        payload = {
            "x_clean_eeg": x_clean_eeg,
            **{f"channel_qc_{criterion}": bad_report[criterion]
               for criterion in ("flat", "power_outlier", "low_correlation", "dropout")},
            "x_log_absolute": x_log_absolute,
            "x_relative": x_relative,
            "x_entropy": x_entropy,
            "x_statistical": x_statistical,
            "x_connectivity": x_connectivity,
            "x_paper_raw": x_paper_raw,
            "x_paper_cissa": x_paper_cissa,
            "channels": np.asarray(common_channels),
            "bands": np.asarray(band_names),
            "entropy_names": np.asarray(entropy_names),
            "statistical_names": np.asarray(statistical_names),
            "paper_feature_names": np.asarray(paper_feature_names),
            "valid_window_indices": epochs.selection[mask].astype(np.int32),
            "qc_pass": np.asarray(qc_pass),
            "exclusion_reason": np.asarray(reason),
            "n_total_windows": np.asarray(n_total),
            "n_valid_windows": np.asarray(len(valid)),
            "bad_channels": np.asarray(bad_channels),
            "ica_excluded": np.asarray(ica_excluded, dtype=np.int32),
            "ica_labels": np.asarray(ica_labels),
            "ica_probabilities": ica_probabilities.astype(np.float32),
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
    role: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process a cohort incrementally; failures do not stop later subjects."""
    updated = manifest.copy()
    reports: list[dict[str, Any]] = []
    eligible = updated if role is None else updated.loc[updated["role"] == role]
    if eligible.empty:
        raise ValueError(f"No manifest participants found for role: {role}")
    selected_indices = (
        representative_smoke_indices(eligible, limit)
        if limit is not None
        else list(eligible.index)
    )
    root = Path(artifact_root)
    for index in selected_indices:
        record = updated.loc[index].to_dict()
        print(f"Preprocessing {record['cohort']}/{record['participant_id']}", flush=True)
        destination = root / record["cohort"] / f"{record['participant_id']}.npz"
        report = preprocess_subject(record, config, common_channels, destination, force=force)
        for count in ("n_total_windows", "n_valid_windows", "n_bad_channels", "n_ica_excluded"):
            report.setdefault(count, 0)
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
        "mne-icalabel",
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


def representative_smoke_indices(manifest: pd.DataFrame, limit: int) -> list[int]:
    """Choose a label-blinded smoke sample across cohorts/acquisition formats."""
    if limit <= 0:
        return []
    group_columns = [
        column
        for column in ("role", "acquisition", "sampling_frequency")
        if column in manifest.columns
    ]
    if not group_columns:
        return list(manifest.index[:limit])
    groups = [
        list(group.index)
        for _, group in manifest.groupby(group_columns, dropna=False, sort=True)
    ]
    selected: list[int] = []
    offset = 0
    while len(selected) < min(limit, len(manifest)):
        added = False
        for indices in groups:
            if offset < len(indices):
                selected.append(indices[offset])
                added = True
                if len(selected) == min(limit, len(manifest)):
                    break
        if not added:
            break
        offset += 1
    return selected
