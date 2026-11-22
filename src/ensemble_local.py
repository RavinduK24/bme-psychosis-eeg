"""One fixed exploratory 50/50 ensemble of saved development OOF predictions.

No new fitting, weight search, label inversion, or external evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from .config import ProjectPaths, config_hash, load_config
from .evaluation import bootstrap_oof_predictions, classification_metrics


NAME = "gp_riemann_equal_v1"
KEYS = ["participant_id", "repeat", "fold"]


def combine_predictions(gp, riemann):
    """Align subjects and held-out folds before taking a fixed arithmetic mean."""
    required = KEYS + ["label", "score", "fold_threshold"]
    for frame in (gp, riemann):
        if frame.empty or not set(required).issubset(frame):
            raise ValueError("Missing held-out prediction columns or rows")
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError("Missing or duplicate participant/fold keys")
        if frame.duplicated(["participant_id", "repeat"]).any():
            raise ValueError("A participant occurs in multiple held-out folds in one repeat")
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Expected binary labels")
        numeric = frame[["score", "fold_threshold"]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0).any() or (numeric > 1).any():
            raise ValueError("Expected finite probabilities and thresholds between zero and one")
        if (frame.groupby("participant_id").label.nunique() != 1).any():
            raise ValueError("A participant has inconsistent labels across repeats")
        if (frame.groupby(["repeat", "fold"]).fold_threshold.nunique() != 1).any():
            raise ValueError("Expected a single training-derived threshold per held-out fold")
    merged = gp[required].merge(riemann[required], on=KEYS, how="outer",
                                suffixes=("_gp", "_riemann"), validate="one_to_one",
                                indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Models do not have identical held-out participants and folds")
    if not merged.label_gp.eq(merged.label_riemann).all():
        raise ValueError("Diagnosis labels differ between the model files")
    result = merged[KEYS].copy()
    result["model"] = NAME
    result["label"] = merged.label_gp.astype(int)
    result["score"] = (merged.score_gp + merged.score_riemann) / 2
    # Fixed threshold policy: average the two thresholds already selected on
    # training-only inner folds. Do not optimize a threshold on these OOF labels.
    result["fold_threshold"] = (merged.fold_threshold_gp + merged.fold_threshold_riemann) / 2
    result["fold_prediction"] = (result.score >= result.fold_threshold).astype(int)
    return result.sort_values(KEYS).reset_index(drop=True)


def summarize(predictions, name):
    subjects = predictions.groupby(["participant_id", "label"], as_index=False).agg(
        score=("score", "mean"), vote=("fold_prediction", "mean"))
    metrics = classification_metrics(subjects.label, subjects.score, 0.5)
    decisions = classification_metrics(subjects.label, subjects.vote, 0.5)
    for key in ("balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "tn", "fp", "fn", "tp"):
        metrics[key] = decisions[key]
    metrics["threshold"] = np.nan  # There is no single final/external decision threshold.
    return {"model": name, **metrics, "decision_source": "outer_fold_threshold_votes"}


def run(config_path, check=False):
    config = load_config(config_path)
    paths = ProjectPaths.from_config(config)
    gp_directory = paths.results / "baseline/proposal"
    riemann_directory = paths.results / "baseline_individual/riemann_covariance/riemann_lr"
    sources = [gp_directory / "oof_predictions.parquet", riemann_directory / "oof_predictions.parquet"]
    for directory in (gp_directory, riemann_directory):
        metadata = json.loads((directory / "run_metadata.json").read_text())
        if metadata["config_hash"] != config_hash(config):
            raise ValueError("Source model configuration differs from the requested configuration")
        if not (directory / "development_complete.json").exists():
            raise ValueError("Both development model runs must be complete")
    gp = pd.read_parquet(sources[0])
    gp = gp.loc[gp.model.eq("gaussian_process")].reset_index(drop=True)
    riemann = pd.read_parquet(sources[1])
    riemann = riemann.loc[riemann.model.eq("riemann_lr")].reset_index(drop=True)
    combined = combine_predictions(gp, riemann)
    # Check against the exact baseline participant plan, not merely against
    # another potentially incomplete prediction file.
    from .additional_baselines import _development
    from .riemann_baseline import split_plan
    expected = split_plan(_development(config, paths), config).sort_values(KEYS).reset_index(drop=True)
    if not combined[KEYS].equals(expected[KEYS]):
        raise ValueError("Prediction coverage does not match the configured development splits")
    print(f"Matched {combined.participant_id.nunique()} development participants; {len(combined)} held-out predictions.")
    print("Fixed weights: Gaussian process 50%, original Riemannian 50%.")
    print("No refitting, weight tuning, or external evaluation.")
    if check:
        print("INPUT CHECK PASSED; combined performance has not been calculated.")
        return
    directory = paths.results / "ensemble" / NAME
    directory.mkdir(parents=True, exist_ok=True)
    provenance = {"config_hash": config_hash(config), "weights": [0.5, 0.5],
                  "threshold_policy": "equal average of source training-fold thresholds",
                  "sources": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                              for path in sources],
                  "exploratory": True, "external_evaluation_authorized": False}
    metadata_path = directory / "run_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != provenance:
        raise RuntimeError("Existing ensemble results use different inputs; preserve them in a new result root")
    summary = pd.DataFrame([summarize(gp, "gaussian_process"), summarize(riemann, "riemann_lr"),
                            summarize(combined, NAME)])
    combined.to_parquet(directory / "oof_predictions.parquet", index=False)
    summary.to_csv(directory / "model_summary.csv", index=False)
    samples = bootstrap_oof_predictions(combined, config["validation"]["bootstrap_resamples"],
                                         config["project"]["seed"])
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(directory / "internal_intervals.csv")
    metadata_path.write_text(json.dumps(provenance, indent=2))
    (directory / "development_complete.json").write_text(json.dumps({"status": "complete", **provenance}, indent=2))
    print(summary.to_string(index=False))
    print(f"FIXED ENSEMBLE DEVELOPMENT CHECK COMPLETE: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--check", action="store_true", help="Validate saved inputs without calculating combined performance")
    args = parser.parse_args()
    run(args.config, args.check)


if __name__ == "__main__":
    main()
