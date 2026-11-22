"""Head-to-head retest of the five shortlisted models on improved 30-second features."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import torch

from .config import config_hash
from .evaluation import (
    bootstrap_oof_predictions, classification_metrics, evaluate_external,
    fit_locked_model, nested_cv_evaluate, stratified_bootstrap_metrics,
)
from .models import build_model_registry
from .neural import EEGNetwork, SequenceScaler, _save_lock, fit_network, predict, tune
from .tiny_30s import BANDS, REGIONS, regional_adjacency, regional_sequences, run_tiny_30s
from .window_diagnostic import build_segment_table

TOP5_RUN_NAME = "regional_robust_unique77_v2"


def robust_subject_features(sequences: list[np.ndarray], meta: pd.DataFrame) -> pd.DataFrame:
    """Return one regional median/IQR feature vector per participant."""
    rows = []
    for sequence, participant in zip(sequences, meta["participant_id"]):
        median = np.median(sequence, axis=0)
        iqr = np.quantile(sequence, 0.75, axis=0) - np.quantile(sequence, 0.25, axis=0)
        row = {"participant_id": participant}
        for region_index, region in enumerate(REGIONS):
            for band_index, band in enumerate(BANDS):
                row[f"{region}__{band}__median"] = float(median[region_index, band_index])
                row[f"{region}__{band}__iqr"] = float(iqr[region_index, band_index])
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.shape != (len(sequences), 1 + 2 * len(REGIONS) * len(BANDS)):
        raise RuntimeError("Unexpected robust 30-second feature shape")
    return table


def _save_result(result, directory, prefix, config):
    result.predictions.to_parquet(directory / f"{prefix}_oof_predictions.parquet", index=False)
    result.fold_metrics.to_csv(directory / f"{prefix}_fold_metrics.csv", index=False)
    result.summary.to_csv(directory / f"{prefix}_summary.csv", index=False)
    for model, predictions in result.predictions.groupby("model"):
        samples = bootstrap_oof_predictions(
            predictions, int(config["validation"]["bootstrap_resamples"]), int(config["project"]["seed"])
        )
        samples.to_parquet(directory / f"{model}_bootstrap.parquet", index=False)
        samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(
            directory / f"{model}_intervals.csv"
        )


def run_top5_30s(config, paths) -> pd.DataFrame:
    directory = paths.results / "top5_30s" / TOP5_RUN_NAME
    directory.mkdir(parents=True, exist_ok=True)
    completion = directory / "comparison_summary.csv"
    locks = directory / "locks"
    expected_locks = {
        "gpc_regional_median_iqr", "gpc_regional_median",
        "rbf_svm_regional_median_iqr", "linear_svm_regional_median_iqr", "tiny_30s_gru",
    }
    if completion.exists() and all((locks / f"{name}.joblib").exists() if name != "tiny_30s_gru" else (locks / "tiny_30s_gru.pt").exists() for name in expected_locks):
        return pd.read_csv(completion)

    segments = pd.read_parquet(paths.processed / "window_diagnostic" / "segments_30s_multitaper.parquet")
    manifest = pd.read_parquet(paths.processed / "manifest.parquet")
    sequences, meta, _ = regional_sequences(segments, manifest)
    feature_table = robust_subject_features(sequences, meta)
    if feature_table["participant_id"].tolist() != meta["participant_id"].tolist():
        raise ValueError("Feature/metadata participant order differs")
    features = feature_table.drop(columns="participant_id")
    feature_table.assign(label=meta["label"].to_numpy(), acquisition=meta["acquisition"].to_numpy()).to_parquet(
        directory / "participant_features.parquet", index=False
    )
    metadata = meta[["participant_id", "acquisition"]].reset_index(drop=True)
    y = meta["label"].astype(int).reset_index(drop=True)

    base = build_model_registry(config, include_xgboost=False)
    full_registry = {
        "gpc_regional_median_iqr": replace(base["gaussian_process"], name="gpc_regional_median_iqr"),
        "rbf_svm_regional_median_iqr": replace(base["rbf_svm"], name="rbf_svm_regional_median_iqr"),
        "linear_svm_regional_median_iqr": replace(base["linear_svm"], name="linear_svm_regional_median_iqr"),
    }
    full = nested_cv_evaluate(features, y, metadata, full_registry, config, retain_fitted_folds=False)
    _save_result(full, directory, "median_iqr", config)

    median_columns = [column for column in features if column.endswith("__median")]
    median_registry = {
        "gpc_regional_median": replace(base["gaussian_process"], name="gpc_regional_median")
    }
    median = nested_cv_evaluate(
        features[median_columns], y, metadata, median_registry, config, retain_fitted_folds=False
    )
    _save_result(median, directory, "median", config)

    tiny_summary = run_tiny_30s(config, paths, "gru").copy()
    tiny_summary["feature_set"] = "regional_30s_sequence"
    classical = pd.concat([full.summary, median.summary], ignore_index=True)
    classical["feature_set"] = classical["model"].map({
        "gpc_regional_median_iqr": "regional_30s_median_iqr",
        "rbf_svm_regional_median_iqr": "regional_30s_median_iqr",
        "linear_svm_regional_median_iqr": "regional_30s_median_iqr",
        "gpc_regional_median": "regional_30s_median",
    })
    columns = sorted(set(classical.columns) | set(tiny_summary.columns))
    comparison = pd.concat(
        [classical.reindex(columns=columns), tiny_summary.reindex(columns=columns)], ignore_index=True
    ).sort_values(["roc_auc", "balanced_accuracy"], ascending=False).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    locks.mkdir(exist_ok=True)
    summary_by_model = comparison.set_index("model")
    full_specs = {
        "gpc_regional_median_iqr": full_registry["gpc_regional_median_iqr"],
        "rbf_svm_regional_median_iqr": full_registry["rbf_svm_regional_median_iqr"],
        "linear_svm_regional_median_iqr": full_registry["linear_svm_regional_median_iqr"],
    }
    for name, spec in full_specs.items():
        fit_locked_model(
            name, spec, features, y, meta, config, locks / f"{name}.joblib",
            threshold=float(summary_by_model.loc[name, "threshold"]),
        )
    fit_locked_model(
        "gpc_regional_median", median_registry["gpc_regional_median"], features[median_columns],
        y, meta, config, locks / "gpc_regional_median.joblib",
        threshold=float(summary_by_model.loc["gpc_regional_median", "threshold"]),
    )

    model_config = copy.deepcopy(dict(config))
    model_config["neural"] = copy.deepcopy(dict(config["tiny_30s"]))
    adjacency = regional_adjacency()
    best, _ = tune("gru", sequences, y.to_numpy(), meta, adjacency, model_config, int(config["project"]["seed"]))
    scaler = SequenceScaler().fit(sequences)
    tiny_model, _, _ = fit_network(
        "gru", scaler.transform(sequences), y.to_numpy(), adjacency, config["tiny_30s"],
        int(best["hidden"]), int(config["project"]["seed"]), epochs=int(best["epochs"]),
    )
    _save_lock(
        locks / "tiny_30s_gru.pt", tiny_model, scaler,
        {"regions": list(REGIONS), "bands": list(BANDS), "window_seconds": 30},
        {
            "architecture": "gru", "hidden": int(best["hidden"]), "epochs": int(best["epochs"]),
            "threshold": float(summary_by_model.loc["tiny_30s_gru", "threshold"]),
            "config_hash": config_hash(config), "train_ids": meta["participant_id"].tolist(),
        },
    )
    comparison.to_csv(completion, index=False)
    print("\nTop-five 30-second comparison:", flush=True)
    print(comparison.to_string(index=False), flush=True)
    return comparison


def run_top5_30s_external(config, paths) -> pd.DataFrame:
    """Evaluate all five frozen Cohort-1 locks once on Cohort 2."""
    directory = paths.results / "top5_30s" / TOP5_RUN_NAME
    locks = directory / "locks"
    if not (directory / "comparison_summary.csv").exists():
        raise RuntimeError("Complete the Cohort-1 top5-30s comparison before external evaluation")
    output = directory / "external"
    completion = output / "metrics.csv"
    if completion.exists():
        return pd.read_csv(completion)

    manifest = pd.read_parquet(paths.processed / "manifest.parquet")
    external_rows = manifest.loc[manifest["role"].eq("external")]
    if external_rows["qc_pass"].isna().any() or not external_rows["artifact_path"].map(lambda value: Path(str(value)).is_file()).all():
        raise RuntimeError("Cohort 2 preprocessing coverage is incomplete")
    cache = paths.processed / "window_diagnostic" / "segments_30s_multitaper_external.parquet"
    segments = build_segment_table(manifest, cache, role="external")
    sequences, meta, _ = regional_sequences(segments, manifest)
    feature_table = robust_subject_features(sequences, meta)
    features = feature_table.drop(columns="participant_id")
    y = meta["label"].astype(int).reset_index(drop=True)
    metadata = meta[["participant_id", "cohort"]].reset_index(drop=True)
    median_columns = [column for column in features if column.endswith("__median")]
    output.mkdir(parents=True, exist_ok=True)
    metric_rows = []

    classical_inputs = {
        "gpc_regional_median_iqr": features,
        "rbf_svm_regional_median_iqr": features,
        "linear_svm_regional_median_iqr": features,
        "gpc_regional_median": features[median_columns],
    }
    for name, values in classical_inputs.items():
        metrics, predictions = evaluate_external(locks / f"{name}.joblib", values, y, metadata)
        predictions.to_parquet(output / f"{name}_predictions.parquet", index=False)
        metric_rows.append({"model": name, **metrics})

    tiny_lock = torch.load(locks / "tiny_30s_gru.pt", map_location="cpu", weights_only=True)
    if tiny_lock["config_hash"] != config_hash(config) or set(tiny_lock["train_ids"]) & set(meta["participant_id"]):
        raise ValueError("Tiny-GRU lock/config mismatch or participant overlap")
    model = EEGNetwork(
        "gru", len(REGIONS), len(BANDS), int(tiny_lock["hidden"]),
        float(config["tiny_30s"]["dropout"]), tiny_lock["state_dict"]["adjacency"],
    )
    model.load_state_dict(tiny_lock["state_dict"])
    model.to(torch.device("cuda" if torch.cuda.is_available() and config["tiny_30s"]["device"] == "auto" else "cpu"))
    scaler = SequenceScaler()
    scaler.mean, scaler.scale = tiny_lock["mean"].numpy(), tiny_lock["scale"].numpy()
    scores = predict(model, scaler.transform(sequences), config["tiny_30s"])
    threshold = float(tiny_lock["threshold"])
    tiny_predictions = pd.DataFrame({
        "participant_id": meta["participant_id"], "label": y, "score": scores,
        "prediction": (scores >= threshold).astype(int),
    })
    tiny_predictions.to_parquet(output / "tiny_30s_gru_predictions.parquet", index=False)
    metric_rows.append({"model": "tiny_30s_gru", **classification_metrics(y, scores, threshold)})

    metrics_table = pd.DataFrame(metric_rows).sort_values(
        ["roc_auc", "balanced_accuracy"], ascending=False
    ).reset_index(drop=True)
    metrics_table.insert(0, "external_rank", np.arange(1, len(metrics_table) + 1))
    for row in metric_rows:
        name = row["model"]
        predictions = pd.read_parquet(output / f"{name}_predictions.parquet")
        draws = stratified_bootstrap_metrics(
            predictions["label"], predictions["score"], float(row["threshold"]),
            int(config["validation"]["bootstrap_resamples"]), int(config["project"]["seed"]),
        )
        draws.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(output / f"{name}_intervals.csv")
    metrics_table.to_csv(completion, index=False)
    return metrics_table
