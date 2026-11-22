"""Exploratory participant-level covariance classifier; development cohort only.

Run from project/: python -m src.riemann_baseline --config configs/local.yaml
No downloading, preprocessing, external evaluation, or model locking occurs.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import ProjectPaths, config_hash, load_config
from .evaluation import bootstrap_oof_predictions, nested_cv_evaluate, repeated_subject_splits
from .models import ModelSpec


METHOD = {
    "version": 1,
    "covariance": "Ledoit-Wolf per cleaned window; arithmetic mean per participant",
    "units": "microvolts",
    "tangent_metric": "riemann",
    "tsupdate": False,
    "class_weight": "balanced",
    "C": [0.001, 0.01, 0.1, 1.0, 10.0],
}

FILTER_BANK_METHOD = {
    **METHOD,
    "variant": "filter_bank_v1",
    "bands_hz": [[1.0, 4.0], [4.0, 8.0], [8.0, 13.0], [13.0, 30.0]],
    "filter": "Butterworth order 4 SOS; forward-backward per window",
    "reflection_pad_seconds": 2.0,
    "trim_seconds_per_edge": 0.5,
}


def participant_filter_bank(windows, sfreq):
    """Fixed frequency bands, no cross-window filtering or label-dependent choices."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or not np.isfinite(x).all() or sfreq <= 60:
        raise ValueError("Expected finite windowed EEG sampled above 60 Hz")
    trim = int(round(FILTER_BANK_METHOD["trim_seconds_per_edge"] * sfreq))
    pad = int(round(FILTER_BANK_METHOD["reflection_pad_seconds"] * sfreq))
    if x.shape[-1] <= 2 * trim + 2:
        raise ValueError("EEG windows are too short for the fixed edge trim")
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    matrices = []
    for low, high in FILTER_BANK_METHOD["bands_hz"]:
        sos = butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
        filtered = sosfiltfilt(sos, padded, axis=-1, padtype=None)
        filtered = filtered[..., pad + trim:pad + x.shape[-1] - trim]
        matrices.append(participant_covariance(filtered))
    return np.asarray(matrices)


def participant_covariance(windows: np.ndarray) -> np.ndarray:
    """Label-free SPD summary; use every valid window with equal weight.

    Shrinkage handles rank loss from average reference and interpolation.
    No quantities are estimated across participants in this step.
    """
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite EEG: windows x channels x samples")
    covariance = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    for window in x:
        covariance += ledoit_wolf(window.T * 1e6)[0]
    covariance /= len(x)
    covariance = (covariance + covariance.T) / 2
    if np.linalg.eigvalsh(covariance).min() <= 0:
        raise ValueError("Participant covariance is not positive definite")
    return covariance


class CovarianceTangentSpace(TransformerMixin, BaseEstimator):
    """Reshape rows into matrices; learn the reference from this fit only."""

    @staticmethod
    def _matrices(X):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected flattened covariance rows")
        channels = int(np.sqrt(values.shape[1]))
        if channels * channels != values.shape[1]:
            raise ValueError("Covariance rows must have square length")
        return values.reshape(-1, channels, channels)

    def fit(self, X, y=None):
        from pyriemann.tangentspace import TangentSpace

        matrices = self._matrices(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        self.tangent_ = TangentSpace(metric="riemann", tsupdate=False).fit(matrices)
        return self

    def transform(self, X):
        check_is_fitted(self, "tangent_")
        if np.asarray(X).shape[1] != self.n_features_in_:
            raise ValueError("Channel count differs from the training fold")
        return self.tangent_.transform(self._matrices(X))


class FilterBankTangentSpace(TransformerMixin, BaseEstimator):
    """One independently fitted tangent reference per frequency band."""

    def __init__(self, n_bands=4):
        self.n_bands = n_bands

    def _band_rows(self, X):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] % self.n_bands:
            raise ValueError("Expected flattened filter-bank covariance rows")
        return values.reshape(len(values), self.n_bands, -1)

    def fit(self, X, y=None):
        bands = self._band_rows(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        self.transforms_ = [CovarianceTangentSpace().fit(bands[:, band])
                            for band in range(self.n_bands)]
        return self

    def transform(self, X):
        check_is_fitted(self, "transforms_")
        if np.asarray(X).shape[1] != self.n_features_in_:
            raise ValueError("Filter-bank input schema differs from training")
        bands = self._band_rows(X)
        return np.concatenate([transform.transform(bands[:, band])
            for band, transform in enumerate(self.transforms_)], axis=1)


def model_spec(seed: int, filter_bank: bool = False) -> ModelSpec:
    estimator = Pipeline([
        ("tangent", FilterBankTangentSpace() if filter_bank else CovarianceTangentSpace()),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced", solver="liblinear", max_iter=5000,
            random_state=seed,
        )),
    ])
    name = "filter_bank_riemann_lr" if filter_bank else "riemann_lr"
    return ModelSpec(name, estimator, {"model__C": METHOD["C"]}, 1)


def inspect_development(config, paths):
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    cohort = config["datasets"]["development"]["openneuro_id"]
    meta = table.loc[(table.cohort == cohort) & table.qc_pass.astype(bool)].reset_index(drop=True)
    if meta.participant_id.duplicated().any() or set(meta.label) != {0, 1}:
        raise ValueError("Development data require unique participants and both labels")
    artifacts, schema, hashes = [], None, set()
    for row in meta.itertuples():
        path = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not path.is_file():
            path = Path(row.artifact_path)
        with np.load(path, allow_pickle=False) as artifact:
            if "x_clean_eeg" not in artifact or not bool(artifact["qc_pass"].item()):
                raise ValueError(f"Missing accepted cleaned EEG: {row.participant_id}")
            channels = artifact["channels"].tolist()
            if schema is not None and channels != schema:
                raise ValueError("Channel ordering differs between participants")
            schema = channels
            hashes.add(str(artifact["config_hash"].item()))
        stat = path.stat()
        artifacts.append({"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if len(hashes) != 1:
        raise ValueError("Mixed preprocessing configurations")
    return meta, artifacts, schema, next(iter(hashes))


def split_plan(meta, config):
    validation = config["validation"]
    rows = []
    for repeat, fold, _, heldout in repeated_subject_splits(
        meta.label.astype(int), meta.acquisition, int(validation["outer_folds"]),
        int(validation["outer_repeats"]), int(config["project"]["seed"]),
    ):
        for index in heldout:
            rows.append({"participant_id": meta.iloc[index].participant_id,
                         "repeat": repeat, "fold": fold})
    plan = pd.DataFrame(rows)
    baseline = ProjectPaths.from_config(config).results / "baseline/proposal/oof_predictions.parquet"
    if baseline.exists():
        previous = pd.read_parquet(baseline)
        previous = previous[["participant_id", "repeat", "fold"]].drop_duplicates()
        keys = ["participant_id", "repeat", "fold"]
        if not plan.sort_values(keys).reset_index(drop=True).equals(
            previous.sort_values(keys).reset_index(drop=True)
        ):
            raise ValueError("Participant splits differ from the previous baseline run")
    return plan


def run(config_path: str, check_inputs: bool = False, filter_bank: bool = False):
    config = load_config(config_path)
    paths = ProjectPaths.from_config(config)
    meta, artifacts, channels, preprocessing_hash = inspect_development(config, paths)
    plan = split_plan(meta, config)
    print(f"Development participants: {len(meta)}; channels: {len(channels)}", flush=True)
    print(f"Outer folds: {config['validation']['outer_folds']} x "
          f"{config['validation']['outer_repeats']} repeats; "
          f"inner folds: {config['validation']['inner_folds']}", flush=True)
    print("External cohort is not loaded or evaluated.", flush=True)
    method = FILTER_BANK_METHOD if filter_bank else METHOD
    if filter_bank:
        print(f"Fixed frequency bands (Hz): {method['bands_hz']}", flush=True)
    if check_inputs:
        print("INPUT CHECK PASSED; no model fitted.")
        return
    try:
        import pyriemann
    except ImportError as exc:
        raise RuntimeError("Install requirements-riemann.txt before running this method") from exc
    name = "filter_bank_riemann_lr" if filter_bank else "riemann_lr"
    feature_set = "filter_bank_riemann" if filter_bank else "riemann_covariance"
    directory = paths.results / "baseline_individual" / feature_set / name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A Riemannian run is already using this result folder") from exc
        provenance = {
            "config_hash": config_hash(config), "method": method,
            "preprocessing_hash": preprocessing_hash, "channels": channels,
            "pyriemann_version": pyriemann.__version__, "sources": artifacts,
        }
        fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        completed = directory / "development_complete.json"
        if completed.exists():
            if json.loads(completed.read_text())["fingerprint"] != fingerprint:
                raise RuntimeError("Saved results use different inputs/settings; preserve them in a new result folder")
            print(pd.read_csv(directory / "model_summary.csv").to_string(index=False))
            print(f"Already complete: {directory}")
            return
        matrices = []
        for index, (row, source) in enumerate(zip(meta.itertuples(), artifacts), 1):
            print(f"Covariance {index}/{len(meta)}: {row.participant_id}", flush=True)
            with np.load(source["path"], allow_pickle=False) as artifact:
                if filter_bank:
                    matrices.append(participant_filter_bank(artifact["x_clean_eeg"],
                                    float(config["preprocessing"]["target_sfreq"])))
                else:
                    matrices.append(participant_covariance(artifact["x_clean_eeg"]))
        X = pd.DataFrame(np.asarray(matrices).reshape(len(meta), -1))
        np.savez_compressed(directory / "development_covariances.npz",
                            covariances=np.asarray(matrices),
                            participant_ids=meta.participant_id.to_numpy(dtype=str),
                            channels=np.asarray(channels))
        plan.to_csv(directory / "split_plan.csv", index=False)
        (directory / "run_metadata.json").write_text(json.dumps(provenance, indent=2))
        registry = {name: model_spec(int(config["project"]["seed"]), filter_bank)}
        result = nested_cv_evaluate(X, meta.label.astype(int), meta, registry, config,
                                    retain_fitted_folds=False)
        result.predictions.to_parquet(directory / "oof_predictions.parquet", index=False)
        result.fold_metrics.to_csv(directory / "fold_metrics.csv", index=False)
        result.summary.to_csv(directory / "model_summary.csv", index=False)
        samples = bootstrap_oof_predictions(result.predictions,
                    config["validation"]["bootstrap_resamples"], config["project"]["seed"])
        samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
        samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(
            directory / "internal_intervals.csv")
        completed.write_text(json.dumps({"fingerprint": fingerprint,
            "status": "complete", "exploratory": True,
            "external_evaluation_authorized": False}, indent=2))
        print(result.summary.to_string(index=False))
        print(f"RIEMANNIAN DEVELOPMENT RUN COMPLETE: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Check development artifacts and matching baseline splits; fit nothing")
    parser.add_argument("--filter-bank", action="store_true",
                        help="Use fixed delta/theta/alpha/beta covariance features; save separately")
    args = parser.parse_args()
    run(args.config, args.check_inputs, args.filter_bank)


if __name__ == "__main__":
    main()
