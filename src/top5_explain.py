"""Cross-cohort SHAP and feature-importance analysis for the five 30-second models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr

from .config import config_hash
from .models import continuous_scores
from .neural import EEGNetwork, SequenceScaler, integrated_gradients
from .tiny_30s import BANDS, REGIONS, regional_sequences
from .top5_30s import TOP5_RUN_NAME, robust_subject_features


CLASSICAL_INPUTS = {
    "gpc_regional_median_iqr": "median_iqr",
    "rbf_svm_regional_median_iqr": "median_iqr",
    "linear_svm_regional_median_iqr": "median_iqr",
    "gpc_regional_median": "median",
}


def _stratified_background(X: pd.DataFrame, y: np.ndarray, per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    selected = []
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        selected.extend(rng.choice(indices, min(per_class, len(indices)), replace=False))
    return X.iloc[sorted(selected)].reset_index(drop=True)


def _shap_values(estimator, background: pd.DataFrame, values: pd.DataFrame, seed: int) -> np.ndarray:
    columns = list(values.columns)

    def score(matrix):
        frame = pd.DataFrame(np.asarray(matrix), columns=columns)
        return np.asarray(continuous_scores(estimator, frame), dtype=float)

    explainer = shap.PermutationExplainer(score, background, seed=seed)
    explanation = explainer(
        values.reset_index(drop=True), max_evals=2 * len(columns) + 1,
        batch_size="auto", silent=True,
    )
    result = np.asarray(explanation.values, dtype=np.float64)
    if result.shape != values.shape:
        raise RuntimeError(f"Unexpected SHAP shape {result.shape}; expected {values.shape}")
    return result


def _importance(values: np.ndarray, names: list[str], method: str) -> pd.DataFrame:
    mean_abs = np.abs(values).mean(axis=0)
    total = float(mean_abs.sum())
    table = pd.DataFrame({"feature": names, "importance": mean_abs})
    table["normalized_importance"] = table["importance"] / total if total > 0 else 0.0
    table["method"] = method
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def _base_importance(table: pd.DataFrame) -> pd.DataFrame:
    values = table.copy()
    values["base_feature"] = values["feature"].str.replace(r"__(median|iqr)$", "", regex=True)
    grouped = values.groupby("base_feature", as_index=False)["importance"].sum()
    total = float(grouped["importance"].sum())
    grouped["normalized_importance"] = grouped["importance"] / total if total > 0 else 0.0
    grouped[["region", "band"]] = grouped["base_feature"].str.split("__", n=1, expand=True)
    return grouped.sort_values("base_feature").reset_index(drop=True)


def _stability(model: str, development: pd.DataFrame, external: pd.DataFrame, top_k: int = 5) -> dict:
    merged = development[["base_feature", "normalized_importance"]].merge(
        external[["base_feature", "normalized_importance"]], on="base_feature",
        suffixes=("_development", "_external"), validate="one_to_one",
    )
    rho, p_value = spearmanr(
        merged["normalized_importance_development"], merged["normalized_importance_external"]
    )
    dev_top = set(merged.nlargest(top_k, "normalized_importance_development")["base_feature"])
    ext_top = set(merged.nlargest(top_k, "normalized_importance_external")["base_feature"])
    overlap = len(dev_top & ext_top)
    return {
        "model": model,
        "n_features": len(merged),
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
        "top_k": top_k,
        "top_k_overlap": overlap,
        "top_k_jaccard": overlap / len(dev_top | ext_top),
        "mean_absolute_normalized_change": float(np.mean(np.abs(
            merged["normalized_importance_development"] - merged["normalized_importance_external"]
        ))),
    }


def _plot_importance(table: pd.DataFrame, path: Path, title: str, limit: int = 15) -> None:
    subset = table.nlargest(limit, "normalized_importance").sort_values("normalized_importance")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(subset))))
    ax.barh(subset["feature"], subset["normalized_importance"], color="#315a7d")
    ax.set_xlabel("Normalized mean absolute attribution")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _cohort_inputs(paths, cache_name: str):
    segments = pd.read_parquet(paths.processed / "window_diagnostic" / cache_name)
    manifest = pd.read_parquet(paths.processed / "manifest.parquet")
    sequences, meta, _ = regional_sequences(segments, manifest)
    features = robust_subject_features(sequences, meta).drop(columns="participant_id")
    return sequences, meta, features


def run_top5_explanations(config, paths) -> pd.DataFrame:
    base = paths.results / "top5_30s" / TOP5_RUN_NAME
    locks = base / "locks"
    external_metrics = base / "external" / "metrics.csv"
    external_cache = paths.processed / "window_diagnostic" / "segments_30s_multitaper_external.parquet"
    if not external_metrics.exists() or not external_cache.exists():
        raise RuntimeError("Run top5-30s --external before the explanation analysis")
    output = base / "explanations"
    completion = output / "stability_summary.csv"
    if completion.exists():
        return pd.read_csv(completion)
    output.mkdir(parents=True, exist_ok=True)

    dev_sequences, dev_meta, dev_features = _cohort_inputs(paths, "segments_30s_multitaper.parquet")
    ext_sequences, ext_meta, ext_features = _cohort_inputs(paths, "segments_30s_multitaper_external.parquet")
    dev_y = dev_meta["label"].to_numpy(dtype=int)
    seed = int(config["project"]["seed"])
    stability_rows, consensus_rows = [], []

    for model_name, feature_mode in CLASSICAL_INPUTS.items():
        lock = joblib.load(locks / f"{model_name}.joblib")
        columns = list(lock["feature_columns"])
        development = dev_features[columns]
        external = ext_features[columns]
        background = _stratified_background(development, dev_y, per_class=10, seed=seed)
        print(f"SHAP: {model_name} development", flush=True)
        dev_values = _shap_values(lock["estimator"], background, development, seed)
        print(f"SHAP: {model_name} external", flush=True)
        ext_values = _shap_values(lock["estimator"], background, external, seed)
        model_dir = output / model_name
        model_dir.mkdir(exist_ok=True)
        np.savez_compressed(model_dir / "development_shap.npz", values=dev_values, feature_names=np.asarray(columns))
        np.savez_compressed(model_dir / "external_shap.npz", values=ext_values, feature_names=np.asarray(columns))
        dev_importance = _importance(dev_values, columns, "permutation_shap")
        ext_importance = _importance(ext_values, columns, "permutation_shap")
        dev_importance.to_csv(model_dir / "development_feature_importance.csv", index=False)
        ext_importance.to_csv(model_dir / "external_feature_importance.csv", index=False)
        _plot_importance(dev_importance, model_dir / "development_top_features.png", f"{model_name}: Cohort 1")
        _plot_importance(ext_importance, model_dir / "external_top_features.png", f"{model_name}: Cohort 2")
        dev_base, ext_base = _base_importance(dev_importance), _base_importance(ext_importance)
        dev_base.to_csv(model_dir / "development_region_band_importance.csv", index=False)
        ext_base.to_csv(model_dir / "external_region_band_importance.csv", index=False)
        stability_rows.append(_stability(model_name, dev_base, ext_base))
        consensus_rows.extend([
            dev_base.assign(model=model_name, cohort="development"),
            ext_base.assign(model=model_name, cohort="external"),
        ])

    tiny_lock = torch.load(locks / "tiny_30s_gru.pt", map_location="cpu", weights_only=True)
    if tiny_lock["config_hash"] != config_hash(config):
        raise ValueError("Tiny-GRU explanation lock/config mismatch")
    tiny_model = EEGNetwork(
        "gru", len(REGIONS), len(BANDS), int(tiny_lock["hidden"]),
        float(config["tiny_30s"]["dropout"]), tiny_lock["state_dict"]["adjacency"],
    )
    tiny_model.load_state_dict(tiny_lock["state_dict"])
    scaler = SequenceScaler()
    scaler.mean, scaler.scale = tiny_lock["mean"].numpy(), tiny_lock["scale"].numpy()
    print("Integrated gradients: tiny_30s_gru development", flush=True)
    dev_values = integrated_gradients(tiny_model, scaler.transform(dev_sequences), config["tiny_30s"]["attribution_steps"])
    print("Integrated gradients: tiny_30s_gru external", flush=True)
    ext_values = integrated_gradients(tiny_model, scaler.transform(ext_sequences), config["tiny_30s"]["attribution_steps"])
    tiny_names = [f"{region}__{band}" for region in REGIONS for band in BANDS]
    tiny_dir = output / "tiny_30s_gru"
    tiny_dir.mkdir(exist_ok=True)
    np.savez_compressed(tiny_dir / "development_integrated_gradients.npz", values=dev_values, feature_names=np.asarray(tiny_names))
    np.savez_compressed(tiny_dir / "external_integrated_gradients.npz", values=ext_values, feature_names=np.asarray(tiny_names))
    dev_importance = _importance(dev_values, tiny_names, "integrated_gradients")
    ext_importance = _importance(ext_values, tiny_names, "integrated_gradients")
    dev_importance.to_csv(tiny_dir / "development_feature_importance.csv", index=False)
    ext_importance.to_csv(tiny_dir / "external_feature_importance.csv", index=False)
    _plot_importance(dev_importance, tiny_dir / "development_top_features.png", "tiny_30s_gru: Cohort 1")
    _plot_importance(ext_importance, tiny_dir / "external_top_features.png", "tiny_30s_gru: Cohort 2")
    dev_base, ext_base = _base_importance(dev_importance), _base_importance(ext_importance)
    stability_rows.append(_stability("tiny_30s_gru", dev_base, ext_base))
    consensus_rows.extend([
        dev_base.assign(model="tiny_30s_gru", cohort="development"),
        ext_base.assign(model="tiny_30s_gru", cohort="external"),
    ])

    consensus_long = pd.concat(consensus_rows, ignore_index=True)
    consensus_long.to_csv(output / "all_model_region_band_importance.csv", index=False)
    consensus = consensus_long.groupby(["cohort", "base_feature", "region", "band"], as_index=False)["normalized_importance"].mean()
    consensus.to_csv(output / "consensus_region_band_importance.csv", index=False)
    band_summary = consensus.groupby(["cohort", "band"], as_index=False)["normalized_importance"].sum()
    band_summary.to_csv(output / "consensus_band_importance.csv", index=False)
    stability_table = pd.DataFrame(stability_rows).sort_values("spearman_rho", ascending=False)
    stability_table.to_csv(completion, index=False)
    (output / "methodology.json").write_text(json.dumps({
        "classical_method": "Permutation SHAP on each frozen estimator using 20 stratified Cohort-1 background participants",
        "neural_method": "Integrated gradients from the fold-local standardized zero baseline (Cohort-1 training mean)",
        "comparison_level": "24 common region-band frequency features; median and IQR SHAP magnitudes are summed",
        "important_limitation": "Current 30-second inputs contain frequency-domain features only",
    }, indent=2), encoding="utf-8")
    return stability_table
