"""Score paper_raw fold-wise LASSO logistic regression on ds003947.

Refits on all development subjects and keeps the nested-CV threshold.
Does not write the official evaluation_complete.json seal. paper_raw is an
exploratory feature set and is excluded from the official external command.
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import ProjectPaths, config_hash, load_config, seed_everything
from src.evaluation import (
    evaluate_external,
    fit_locked_model,
    permutation_auc_test,
    stratified_bootstrap_metrics,
)
from src.models import build_model_registry
from src.train import _feature_columns


def main() -> None:
    config = load_config("configs/base.yaml")
    seed_everything(int(config["project"]["seed"]))
    paths = ProjectPaths.from_config(config, "outputs")
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    development = table.loc[
        (table["cohort"] == "ds003944") & table["qc_pass"].astype(bool)
    ].reset_index(drop=True)
    external = table.loc[
        (table["cohort"] == "ds003947") & table["qc_pass"].astype(bool)
    ].reset_index(drop=True)
    columns = _feature_columns(development, "paper_raw")
    if columns != _feature_columns(external, "paper_raw"):
        raise RuntimeError("Development and external paper_raw schemas differ")
    meta_cols = [
        column
        for column in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz")
        if column in table
    ]
    individual = paths.results / "baseline_individual" / "paper_raw" / "logistic_regression"
    summary = pd.read_csv(individual / "model_summary.csv")
    threshold = float(summary.loc[summary["model"] == "logistic_regression", "threshold"].iloc[0])
    out = individual / "exploratory_external"
    out.mkdir(parents=True, exist_ok=True)
    locked = fit_locked_model(
        "logistic_regression",
        build_model_registry(config, feature_selection=True)["logistic_regression"],
        development[columns],
        development["label"].astype(int),
        development[meta_cols],
        config,
        out / "locked_logistic_regression.joblib",
        threshold=threshold,
    )
    metrics, predictions = evaluate_external(
        locked,
        external[columns],
        external["label"].astype(int),
        external[meta_cols],
    )
    n = int(len(predictions))
    accuracy = (metrics["tn"] + metrics["tp"]) / n
    bootstrap = stratified_bootstrap_metrics(
        predictions["label"],
        predictions["score"],
        float(locked["threshold"]),
        int(config["validation"]["bootstrap_resamples"]),
        int(config["project"]["seed"]),
    )
    draws = bootstrap.drop(columns="bootstrap_draw")
    draws["accuracy"] = (draws["tn"] + draws["tp"]) / (
        draws["tn"] + draws["fp"] + draws["fn"] + draws["tp"]
    )
    intervals = pd.DataFrame(
        {
            "estimate": {**metrics, "accuracy": accuracy},
            "lower": draws.quantile(0.025),
            "upper": draws.quantile(0.975),
        }
    )
    permutation = permutation_auc_test(
        predictions["label"],
        predictions["score"],
        int(config["validation"]["permutation_resamples"]),
        int(config["project"]["seed"]),
    )
    oof = pd.read_parquet(individual / "oof_predictions.parquet")
    dev = oof.groupby(["participant_id", "label"], as_index=False).agg(score=("score", "mean"))
    dev_pred = dev["score"] >= threshold
    dev_accuracy = float((dev_pred.to_numpy() == dev["label"].astype(bool).to_numpy()).mean())
    predictions.to_parquet(out / "predictions.parquet", index=False)
    intervals.to_csv(out / "confidence_intervals.csv")
    payload = {
        "config_hash": config_hash(config),
        "model": "logistic_regression",
        "feature_set": "paper_raw",
        "n_features": len(columns),
        "n_external": n,
        "n_development_threshold_accuracy": dev_accuracy,
        "status": "exploratory_external_complete",
        "official_evaluation_sealed": False,
        "threshold": float(locked["threshold"]),
        "threshold_source": locked["threshold_source"],
        "best_params": {key: (value.item() if hasattr(value, "item") else value) for key, value in locked["best_params"].items()},
        "accuracy": accuracy,
        "metrics": metrics,
        "permutation": permutation,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(intervals.to_string())


if __name__ == "__main__":
    main()
