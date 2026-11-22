"""Freeze five prespecified cohort-1 methods, then evaluate cohort 2 once.

--check only validates cohort-1 inputs. --prepare-only fits missing final
Riemannian models on cohort 1, without reading cohort-2 recordings.
Default: prepare every lock first, then predict cohort 2 and save results.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd

from .config import ProjectPaths, config_hash, load_config
from .data import assert_subject_disjoint
from .evaluation import classification_metrics, fit_locked_model, select_threshold, stratified_bootstrap_metrics
from .models import continuous_scores
from .riemann_baseline import model_spec, participant_covariance, participant_filter_bank


METHODS = ("gp_riemann_equal_v1", "riemann_lr", "gaussian_process", "filter_bank_riemann_lr", "gnn")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str))
    temporary.replace(path)


def validate_lock(lock, config, ids, name):
    if lock["config_hash"] != config_hash(config):
        raise ValueError(f"{name}: saved configuration differs")
    train_ids = lock.get("development_subject_ids", lock.get("train_ids"))
    if train_ids is None or len(train_ids) != len(set(train_ids)) or set(train_ids) != set(ids):
        raise ValueError(f"{name}: training participants differ from accepted cohort 1")
    if not np.isfinite(float(lock["threshold"])) or not 0 <= float(lock["threshold"]) <= 1:
        raise ValueError(f"{name}: invalid cohort-1 threshold")


def development_inputs(config, paths):
    from .additional_baselines import _development
    from .train import _feature_columns
    import torch

    meta = _development(config, paths)
    base = paths.results / "baseline/proposal"
    neural = paths.results / "neural" / config["neural"]["run_name"] / "gnn"
    directories = {"riemann_lr": paths.results / "baseline_individual/riemann_covariance/riemann_lr",
                   "filter_bank_riemann_lr": paths.results / "baseline_individual/filter_bank_riemann/filter_bank_riemann_lr"}
    required = [base / "locked_gaussian_process.joblib", neural / "locked.pt",
                base / "development_complete.json", neural / "development_complete.json"]
    for directory in directories.values():
        required.extend(directory / name for name in ("development_complete.json", "run_metadata.json",
                        "development_covariances.npz", "oof_predictions.parquet"))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Complete cohort-1 model runs first: {path}")
    gp = joblib.load(base / "locked_gaussian_process.joblib")
    gnn = torch.load(neural / "locked.pt", map_location="cpu", weights_only=True)
    ids = meta.participant_id.tolist()
    validate_lock(gp, config, ids, "gaussian_process")
    validate_lock(gnn, config, ids, "gnn")
    if gnn["architecture"] != "gnn":
        raise ValueError("Expected the saved GNN architecture")
    if gp["feature_columns"] != _feature_columns(meta, "proposal"):
        raise ValueError("Gaussian-process feature schema changed")
    matrices, thresholds, channels = {}, {}, None
    for name, directory in directories.items():
        metadata = json.loads((directory / "run_metadata.json").read_text())
        if metadata["config_hash"] != config_hash(config):
            raise ValueError(f"{name}: development configuration changed")
        with np.load(directory / "development_covariances.npz", allow_pickle=False) as artifact:
            if artifact["participant_ids"].tolist() != ids:
                raise ValueError(f"{name}: covariance participant order differs")
            current = artifact["channels"].tolist()
            if channels is not None and channels != current:
                raise ValueError("Riemannian channel orders differ")
            channels = current
            covariance = artifact["covariances"]
            expected = (len(meta), 4, len(channels), len(channels)) if name.startswith("filter") else (len(meta), len(channels), len(channels))
            if covariance.shape != expected or not np.isfinite(covariance).all():
                raise ValueError(f"{name}: invalid saved covariances")
            if (np.linalg.eigvalsh(covariance) <= 0).any():
                raise ValueError(f"{name}: covariances are not positive definite")
            matrices[name] = pd.DataFrame(covariance.reshape(len(meta), -1))
        predictions = pd.read_parquet(directory / "oof_predictions.parquet")
        if set(predictions.model) != {name}:
            raise ValueError(f"Unexpected development predictions for {name}")
        aggregate = predictions.groupby(["participant_id", "label"], as_index=False).score.mean()
        if set(aggregate.participant_id) != set(ids):
            raise ValueError("Incomplete development OOF coverage")
        labels = meta.set_index("participant_id").label.loc[aggregate.participant_id].to_numpy()
        if not np.array_equal(labels, aggregate.label.to_numpy()):
            raise ValueError("Development labels do not match the saved OOF predictions")
        thresholds[name] = select_threshold(aggregate.label, aggregate.score)
    if channels != gnn["schema"]["channels"]:
        raise ValueError("GNN/Riemannian channel orders differ")
    provenance = {"config_hash": config_hash(config), "methods": list(METHODS),
                  "primary_method": METHODS[0], "ensemble_weights": [0.5, 0.5],
                  "threshold_policy": "component development-OOF thresholds; ensemble uses their equal mean",
                  "development_ids": ids, "channels": channels,
                  "sources": [{"path": str(path), "sha256": sha256(path)} for path in required],
                  "feature_table_sha256": sha256(paths.processed / "features_subject.parquet")}
    return meta, matrices, thresholds, gp, gnn, provenance


def prepare(config, paths, directory, inputs):
    meta, matrices, thresholds, gp, gnn, provenance = inputs
    frozen = directory / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    preparation_path = frozen / "preparation_inputs.json"
    if preparation_path.exists() and json.loads(preparation_path.read_text()) != provenance:
        raise RuntimeError("Cohort-1 inputs changed after preparation began; preserve these model locks")
    write_json(preparation_path, provenance)
    manifest_path = frozen / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["development_provenance"] != provenance:
            raise RuntimeError("Frozen cohort-1 inputs changed; preserve this evaluation and its model locks")
        for package, version in manifest["versions"].items():
            if importlib.metadata.version(package) != version:
                raise RuntimeError(f"Model runtime version changed: {package}")
        for name, record in manifest["locks"].items():
            if sha256(frozen / record["file"]) != record["sha256"]:
                raise RuntimeError(f"Frozen model changed: {name}")
        print("Reusing all frozen cohort-1 models.", flush=True)
        return manifest
    if (directory / "predictions.parquet").exists():
        raise RuntimeError("External predictions exist without a complete frozen manifest")
    gp_source = paths.results / "baseline/proposal/locked_gaussian_process.joblib"
    gnn_source = paths.results / "neural" / config["neural"]["run_name"] / "gnn/locked.pt"
    shutil.copy2(gp_source, frozen / "gaussian_process.joblib")
    shutil.copy2(gnn_source, frozen / "gnn.pt")
    locked_thresholds = {"gaussian_process": float(gp["threshold"]), "gnn": float(gnn["threshold"])}
    for name, X in matrices.items():
        print(f"Fitting final {name} using cohort 1 only ({len(meta)} participants).", flush=True)
        destination = frozen / f"{name}.joblib"
        if destination.exists():
            lock = joblib.load(destination)
            validate_lock(lock, config, meta.participant_id.tolist(), name)
            if float(lock["threshold"]) != thresholds[name] or lock["feature_columns"] != list(X.columns):
                raise RuntimeError("Incomplete prior preparation has different lock settings")
        else:
            spec = model_spec(int(config["project"]["seed"]), filter_bank=name.startswith("filter"))
            lock = fit_locked_model(name, spec, X, meta.label.astype(int), meta, config,
                                    destination, threshold=thresholds[name])
        locked_thresholds[name] = float(lock["threshold"])
    locked_thresholds[METHODS[0]] = (locked_thresholds["gaussian_process"] + locked_thresholds["riemann_lr"]) / 2
    records = {name: {"file": name + (".pt" if name == "gnn" else ".joblib"),
                      "sha256": sha256(frozen / (name + (".pt" if name == "gnn" else ".joblib")))}
               for name in METHODS if name != METHODS[0]}
    manifest = {"development_provenance": provenance, "locks": records,
                "thresholds": locked_thresholds,
                "versions": {package: importlib.metadata.version(package)
                             for package in ("scikit-learn", "pyriemann", "numpy", "torch")}}
    write_json(manifest_path, manifest)
    print("ALL FIVE METHODS FROZEN. Cohort-2 predictions can now begin.", flush=True)
    return manifest


def external_predictions(config, paths, directory, manifest):
    from .train import _require_processed_coverage
    from .neural import _load_lock, load_sequences, predict
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["external"])
    cohort = config["datasets"]["external"]["openneuro_id"]
    meta = table.loc[(table.cohort == cohort) & table.qc_pass.astype(bool)].reset_index(drop=True)
    if meta.participant_id.duplicated().any() or set(meta.label) != {0, 1}:
        raise ValueError("Need unique cohort-2 participants and both labels after QC")
    assert_subject_disjoint(manifest["development_provenance"]["development_ids"], meta.participant_id)
    artifacts = []
    for row in meta.itertuples():
        path = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not path.is_file():
            path = Path(row.artifact_path)
        stat = path.stat()
        artifacts.append({"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    provenance = {"frozen_manifest_sha256": sha256(directory / "frozen/manifest.json"),
                  "feature_table_sha256": sha256(paths.processed / "features_subject.parquet"),
                  "artifacts": artifacts, "accepted_ids": meta.participant_id.tolist()}
    source_path = directory / "external_inputs.json"
    if source_path.exists() and json.loads(source_path.read_text()) != provenance:
        raise RuntimeError("External inputs or frozen models changed; preserve the original evaluation")
    write_json(source_path, provenance)
    prediction_path = directory / "predictions.parquet"
    if prediction_path.exists():
        print("Reusing saved external predictions; no model is re-evaluated.", flush=True)
        return pd.read_parquet(prediction_path)
    print(f"Cohort 2: {len(meta)} accepted of {int((table.cohort == cohort).sum())} participants.", flush=True)
    frozen = directory / "frozen"
    gp = joblib.load(frozen / "gaussian_process.joblib")
    scores = {"gaussian_process": continuous_scores(gp["estimator"], meta[gp["feature_columns"]])}
    broad, bands = [], []
    channels = manifest["development_provenance"]["channels"]
    gnn_lock, gnn_model, gnn_scaler = _load_lock(frozen / "gnn.pt", config)
    preprocessing_hash = gnn_lock["schema"]["preprocessing_hash"]
    for index, (row, source) in enumerate(zip(meta.itertuples(), artifacts), 1):
        print(f"Cohort-2 covariance {index}/{len(meta)}: {row.participant_id}", flush=True)
        with np.load(source["path"], allow_pickle=False) as artifact:
            if artifact["channels"].tolist() != channels or not bool(artifact["qc_pass"].item()):
                raise ValueError("External covariance channel/QC schema differs")
            if str(artifact["config_hash"].item()) != preprocessing_hash:
                raise ValueError("External preprocessing hash differs from cohort 1")
            windows = artifact["x_clean_eeg"]
            broad.append(participant_covariance(windows))
            bands.append(participant_filter_bank(windows, float(config["preprocessing"]["target_sfreq"])))
    for name, matrices in (("riemann_lr", broad), ("filter_bank_riemann_lr", bands)):
        lock = joblib.load(frozen / f"{name}.joblib")
        X = pd.DataFrame(np.asarray(matrices).reshape(len(meta), -1))
        if list(X.columns) != lock["feature_columns"]:
            raise ValueError("External covariance feature schema differs")
        scores[name] = continuous_scores(lock["estimator"], X)
    scores[METHODS[0]] = (scores["gaussian_process"] + scores["riemann_lr"]) / 2
    sequences, gnn_meta, schema = load_sequences(config, paths, "external")
    if schema != gnn_lock["schema"] or gnn_meta.participant_id.tolist() != meta.participant_id.tolist():
        raise ValueError("External GNN inputs differ from the frozen schema or participant order")
    scores["gnn"] = predict(gnn_model, gnn_scaler.transform(sequences), config["neural"])
    predictions = []
    for name in METHODS:
        values = np.asarray(scores[name])
        if values.shape != (len(meta),) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid external probabilities: {name}")
        threshold = float(manifest["thresholds"][name])
        frame = meta[["participant_id", "cohort", "label"]].copy()
        frame["model"], frame["score"], frame["threshold"] = name, values, threshold
        frame["prediction"] = (values >= threshold).astype(int)
        predictions.append(frame)
    output = pd.concat(predictions, ignore_index=True)
    temporary = directory / "predictions.tmp.parquet"
    output.to_parquet(temporary, index=False)
    temporary.replace(prediction_path)
    return output


def report(config, directory, predictions):
    complete = directory / "evaluation_complete.json"
    if complete.exists():
        print(pd.read_csv(directory / "model_summary.csv").to_string(index=False))
        print(f"EXTERNAL TOP-FIVE EVALUATION ALREADY COMPLETE: {directory}")
        return
    rows = []
    for name in METHODS:
        print(f"Reporting external {name} with its frozen threshold.", flush=True)
        frame = predictions.loc[predictions.model == name]
        threshold = float(frame.threshold.iloc[0])
        metrics = classification_metrics(frame.label, frame.score, threshold)
        draws = stratified_bootstrap_metrics(frame.label, frame.score, threshold,
                    int(config["validation"]["bootstrap_resamples"]), int(config["project"]["seed"]))
        draws.to_parquet(directory / f"bootstrap_{name}.parquet", index=False)
        interval = draws.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T
        interval.columns = ["lower", "upper"]
        interval.to_csv(directory / f"confidence_intervals_{name}.csv")
        rows.append({"model": name, "role": "primary" if name == METHODS[0] else "comparison",
                     "n_participants": len(frame), **metrics,
                     "roc_auc_lower": interval.loc["roc_auc", "lower"],
                     "roc_auc_upper": interval.loc["roc_auc", "upper"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / "model_summary.csv", index=False)
    write_json(complete, {"status": "complete", "primary_model": METHODS[0],
                         "config_hash": config_hash(config), "thresholds_tuned_on_external": False})
    print(summary.to_string(index=False))
    print(f"EXTERNAL TOP-FIVE EVALUATION COMPLETE: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true")
    options.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths.from_config(config)
    inputs = development_inputs(config, paths)
    print(f"Validated cohort-1 inputs for all five methods ({len(inputs[0])} participants).", flush=True)
    if args.check:
        print("INPUT CHECK PASSED; no fitting or cohort-2 recording access.")
        return
    directory = paths.results / "external_top5_v1"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The external top-five runner is already active") from exc
        manifest = prepare(config, paths, directory, inputs)
        if args.prepare_only:
            print("PREPARATION COMPLETE; cohort-2 recordings have not been read.")
            return
        predictions = external_predictions(config, paths, directory, manifest)
        report(config, directory, predictions)


if __name__ == "__main__":
    main()
