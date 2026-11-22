"""Development-only TabPFN and wavelet-scattering EEG baselines.

TabPFN uses the original Prior Labs estimator. WST uses Kymatio's original
Scattering1D implementation and the RF settings in Tawhid et al. (2026).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import ProjectPaths, config_hash
from .evaluation import bootstrap_oof_predictions, nested_cv_evaluate
from .models import ModelSpec
from .train import _feature_columns, _require_processed_coverage, _save_nested_result, _write_json


def build_tabpfn_pipeline(n_features: int, seed: int) -> Pipeline:
    """Construct only: no checkpoint download or model fitting.

    Fix the published V2 model and run sequentially on CPU for a reproducible
    small-cohort baseline. Imputation and optional selection are fold-local.
    """
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    try:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
    except ImportError as exc:
        raise RuntimeError("Install TabPFN: ../.venv/bin/python -m pip install -r requirements-tabpfn.txt") from exc
    if n_features < 1:
        raise ValueError("TabPFN needs at least one EEG feature")
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if n_features > 500:
        steps.append(("selector", SelectKBest(score_func=f_classif, k=500)))
    steps.append(("model", TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device="cpu", random_state=seed, n_estimators=8,
        balance_probabilities=True, n_preprocessing_jobs=1,
    )))
    return Pipeline(steps)


WST_CHANNELS = (
    "F7", "F3", "F4", "F8", "T7", "C3", "Cz", "C4",
    "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
WST_SETTINGS = {
    "sampling_rate_hz": 128,
    "epoch_seconds": 2,
    "overlap_fraction": 0.5,
    "J": 7,
    "Q": [8, 1],
    "max_order": 2,
    "channels": list(WST_CHANNELS),
    "feature_extractor": "kymatio.numpy.Scattering1D",
}


class SubjectEpochRandomForest(ClassifierMixin, BaseEstimator):
    """Fit on training-participant epochs; return mean epoch probability per person."""

    def __init__(self, *, n_estimators: int = 200, max_depth: int = 20, random_state: int = 2026):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    @staticmethod
    def _epochs(X: pd.DataFrame) -> list[np.ndarray]:
        arrays = [np.asarray(value, dtype=np.float32) for value in X["epochs"]]
        if not arrays or any(a.ndim != 2 or not len(a) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Every participant must have finite WST epochs")
        if len({a.shape[1] for a in arrays}) != 1:
            raise ValueError("WST feature dimensions differ between participants")
        return arrays

    def fit(self, X: pd.DataFrame, y: Any) -> "SubjectEpochRandomForest":
        arrays = self._epochs(X)
        labels = np.asarray(y, dtype=int)
        if len(arrays) != len(labels):
            raise ValueError("Participant labels and WST arrays differ in length")
        epoch_labels = np.repeat(labels, [len(a) for a in arrays])
        epochs = np.concatenate(arrays)
        self.scaler_ = StandardScaler().fit(epochs)
        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        ).fit(self.scaler_.transform(epochs), epoch_labels)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "model_")
        arrays = self._epochs(X)
        lengths = [len(a) for a in arrays]
        probabilities = self.model_.predict_proba(self.scaler_.transform(np.concatenate(arrays)))
        edges = np.cumsum([0, *lengths])
        return np.vstack([probabilities[edges[i]:edges[i + 1]].mean(axis=0) for i in range(len(arrays))])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _development(config: Mapping[str, Any], paths: ProjectPaths) -> pd.DataFrame:
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["development"])
    cohort = config["datasets"]["development"]["openneuro_id"]
    selected = table.loc[(table["cohort"] == cohort) & table["qc_pass"].astype(bool)].reset_index(drop=True)
    if selected["participant_id"].duplicated().any() or set(selected["label"]) != {0, 1}:
        raise ValueError("Development cohort needs unique QC-passing participants in both classes")
    return selected


def _wst_subject(path: Path, cache_path: Path, expected_hash: str, scattering: Any) -> np.ndarray:
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            if str(cached["config_hash"].item()) == expected_hash and cached["settings"].item() == json.dumps(WST_SETTINGS, sort_keys=True):
                return cached["epochs"].astype(np.float32, copy=False)
    with np.load(path, allow_pickle=False) as data:
        if str(data["config_hash"].item()) != expected_hash or not bool(data["qc_pass"].item()):
            raise ValueError(f"Outdated or failed-QC waveform artifact: {path}")
        channels = data["channels"].tolist()
        missing = set(WST_CHANNELS) - set(channels)
        if missing:
            raise ValueError(f"WST montage missing channels {sorted(missing)}: {path}")
        indices = [channels.index(name) for name in WST_CHANNELS]
        cleaned = data["x_clean_eeg"][:, indices, :]
        if cleaned.ndim != 3 or not len(cleaned) or cleaned.shape[-1] != 1250 or not np.isfinite(cleaned).all():
            raise ValueError(f"Expected finite five-second, 250 Hz windows: {path}")
        # Convert project volts to paper microvolts before scattering.
        resampled = resample_poly(cleaned.astype(np.float32) * 1e6, 64, 125, axis=-1)
    segments = np.stack([resampled[..., start:start + 256] for start in (0, 128, 256, 384)], axis=1)
    if segments.shape[-1] != 256:
        raise ValueError(f"Two-second WST segmentation failed: {path}")
    flattened = segments.reshape(-1, 256)
    chunks = []
    for start in range(0, len(flattened), 256):
        coefficients = np.asarray(scattering(flattened[start:start + 256]), dtype=np.float32)
        if coefficients.ndim != 3:
            raise ValueError("Unexpected Kymatio output shape")
        chunks.append(coefficients.reshape(len(coefficients), -1))
    result = np.concatenate(chunks).reshape(len(cleaned) * 4, len(WST_CHANNELS), -1).reshape(len(cleaned) * 4, -1)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite WST coefficients: {path}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, epochs=result, config_hash=expected_hash, settings=json.dumps(WST_SETTINGS, sort_keys=True))
    os.replace(temporary, cache_path)
    return result


def _wst_data(config: Mapping[str, Any], paths: ProjectPaths, development: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        from kymatio.numpy import Scattering1D
    except ImportError as exc:
        raise RuntimeError("Install wavelet dependencies: python -m pip install -r requirements-additional-baselines.txt") from exc
    scattering = Scattering1D(J=7, shape=256, Q=(8, 1), max_order=2)
    cohort = config["datasets"]["development"]["openneuro_id"]
    rows = []
    for index, row in enumerate(development.itertuples(), 1):
        print(f"WST extraction {index}/{len(development)}: {row.participant_id}", flush=True)
        artifact = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not artifact.is_file():
            artifact = Path(row.artifact_path)
        cached = paths.processed / "wst_rf" / cohort / f"{row.participant_id}.npz"
        rows.append(_wst_subject(artifact, cached, config_hash(config), scattering))
    return pd.DataFrame({"epochs": rows}), {"n_subjects": len(rows), "n_epochs": sum(map(len, rows)), "n_features_per_epoch": rows[0].shape[1]}


def run_additional_baseline(config: Mapping[str, Any], paths: ProjectPaths, model: str, *, feature_set: str = "proposal") -> dict[str, Any]:
    if model not in {"tabpfn", "wst_rf"}:
        raise ValueError(f"Unknown baseline model: {model}")
    directory = paths.results / "baseline_individual" / feature_set / model
    complete = directory / "development_complete.json"
    if complete.is_file():
        saved = json.loads(complete.read_text(encoding="utf-8"))
        if saved["config_hash"] != config_hash(config):
            raise RuntimeError("Existing baseline result uses a different preprocessing configuration")
        return {"model": model, "summary": pd.read_csv(directory / "model_summary.csv"), "baseline_dir": directory, "status": "already_complete"}
    development = _development(config, paths)
    if model == "tabpfn":
        columns = _feature_columns(development, feature_set)
        X = development[columns]
        estimator = build_tabpfn_pipeline(len(columns), int(config["project"]["seed"]))
        details = {"feature_set": feature_set, "feature_columns": columns,
                   "tabpfn_version": "V2", "device": "cpu", "n_estimators": 8,
                   "balance_probabilities": True, "max_selected_features": 500}
    else:
        X, counts = _wst_data(config, paths, development)
        estimator = SubjectEpochRandomForest(random_state=int(config["project"]["seed"]))
        details = {"wst_settings": WST_SETTINGS, "counts": counts, "preprocessing_difference": "Existing 1–40 Hz, 60 Hz notch, ICA-cleaned five-second windows are retained; paper used 0.5–45 Hz, 50 Hz notch and its own artifact rejection."}
    metadata = development[[name for name in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz") if name in development]]
    run_config = copy.deepcopy(config)
    run_config["validation"]["n_jobs"] = 1  # avoid concurrent copies of large model/epoch matrices
    spec = ModelSpec(model, estimator, {}, 10)
    result = nested_cv_evaluate(X, development["label"].astype(int), metadata, {model: spec}, run_config, retain_fitted_folds=False)
    _save_nested_result(result, directory)
    samples = bootstrap_oof_predictions(result.predictions, config["validation"]["bootstrap_resamples"], config["project"]["seed"])
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(directory / "internal_intervals.csv")
    _write_json({"config_hash": config_hash(config), "model": model, "status": "complete", "external_evaluation_authorized": False, **details}, directory / "run_metadata.json")
    _write_json({"config_hash": config_hash(config), "status": "complete"}, complete)
    return {"model": model, "summary": result.summary, "baseline_dir": directory, "status": "complete"}
