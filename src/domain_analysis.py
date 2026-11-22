"""Leakage-safe comparison of prespecified EEG feature domains across cohorts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .tiny_30s import REGIONS, UNIQUE_COHORT_TAG, channel_region, remove_repeated_sessions


DOMAIN_SUFFIXES = {
    "frequency": "__rel",
    "entropy": "__entropy",
    "statistical": "__stat",
}


def _regional_domain_table(table: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Average electrode features within six fixed anatomical regions."""
    grouped: dict[tuple[str, str], list[str]] = {}
    for column in table.columns:
        if not column.endswith(suffix):
            continue
        parts = column.split("__")
        if len(parts) < 3:
            continue
        region = channel_region(parts[0])
        if region in REGIONS:
            grouped.setdefault((region, parts[1]), []).append(column)
    if not grouped:
        raise ValueError(f"No features found with suffix {suffix!r}")
    result = pd.DataFrame(index=table.index)
    for (region, feature), columns in sorted(grouped.items()):
        result[f"{region}__{feature}"] = table[columns].mean(axis=1, skipna=True)
    return result


def _model(seed: int) -> GridSearchCV:
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=seed)),
    ])
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, {"model__C": np.logspace(-3, 2, 10)}, scoring="roc_auc", cv=inner, n_jobs=-1)


def _metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    pred = (score >= 0.5).astype(int)
    specificity = recall_score(y, pred, pos_label=0, zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def _absolute_effects(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    effects = {}
    for column in X:
        values = pd.to_numeric(X[column], errors="coerce")
        valid = values.notna()
        effects[column] = abs(float(np.corrcoef(values[valid], y[valid])[0, 1])) if valid.sum() >= 3 and values[valid].std() > 0 else 0.0
    return pd.Series(effects, dtype=float)


def run_domain_analysis(config, paths, repeats: int = 5) -> pd.DataFrame:
    """Compare domains in Cohort 1 CV, Cohort 2 external testing, and rank stability."""
    source = paths.processed / "features_subject.parquet"
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}; run preprocessing first")
    # The subject parquet also contains large exploratory feature families. Read
    # only the prespecified domains so this remains practical on local machines.
    import pyarrow.parquet as pq
    available = pq.ParquetFile(source).schema.names
    metadata = ["participant_id", "role", "label", "qc_pass"]
    selected = metadata + [
        column for column in available
        if any(column.endswith(suffix) for suffix in DOMAIN_SUFFIXES.values())
    ]
    table = pd.read_parquet(source, columns=selected)
    eligible = table[table["qc_pass"].fillna(False).astype(bool)].copy()
    development, excluded = remove_repeated_sessions(eligible[eligible["role"].eq("development")])
    development = development.reset_index(drop=True)
    external = eligible[eligible["role"].eq("external")].reset_index(drop=True)
    if development.empty or external.empty:
        raise ValueError("Both development and external QC-passing participants are required")

    seed = int(config["project"]["seed"])
    output_dir = paths.results / f"domain_analysis_{UNIQUE_COHORT_TAG}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "excluded_repeated_sessions.txt").write_text("\n".join(excluded) + "\n", encoding="utf-8")
    summaries: list[dict] = []
    fold_rows: list[dict] = []
    stability_rows: list[dict] = []

    for domain, suffix in DOMAIN_SUFFIXES.items():
        X_dev = _regional_domain_table(development, suffix)
        X_ext = _regional_domain_table(external, suffix).reindex(columns=X_dev.columns)
        y_dev = development["label"].astype(int).to_numpy()
        y_ext = external["label"].astype(int).to_numpy()
        splitter = RepeatedStratifiedKFold(n_splits=4, n_repeats=repeats, random_state=seed)
        oof_sum = np.zeros(len(development), dtype=float)
        oof_count = np.zeros(len(development), dtype=int)
        for fold_number, (train_idx, test_idx) in enumerate(splitter.split(X_dev, y_dev), start=1):
            fitted = _model(seed + fold_number).fit(X_dev.iloc[train_idx], y_dev[train_idx])
            score = fitted.predict_proba(X_dev.iloc[test_idx])[:, 1]
            oof_sum[test_idx] += score
            oof_count[test_idx] += 1
            row = {"domain": domain, "repeat": (fold_number - 1) // 4 + 1, "fold": (fold_number - 1) % 4 + 1,
                   "n": len(test_idx), **_metrics(y_dev[test_idx], score)}
            fold_rows.append(row)
            print(f"{domain}: repeat {row['repeat']}/{repeats}, fold {row['fold']}/4 | n={row['n']} | AUC={row['roc_auc']:.3f} | balanced_accuracy={row['balanced_accuracy']:.3f}", flush=True)
        oof = oof_sum / oof_count
        final = _model(seed).fit(X_dev, y_dev)
        ext_score = final.predict_proba(X_ext)[:, 1]
        summaries.extend([
            {"domain": domain, "cohort": "cohort1_repeated_oof", "n": len(y_dev), "n_features": X_dev.shape[1], **_metrics(y_dev, oof)},
            {"domain": domain, "cohort": "cohort2_external", "n": len(y_ext), "n_features": X_dev.shape[1], **_metrics(y_ext, ext_score)},
        ])
        dev_effect = _absolute_effects(X_dev, y_dev)
        ext_effect = _absolute_effects(X_ext, y_ext)
        rho, p_value = spearmanr(dev_effect, ext_effect)
        top_k = min(5, len(dev_effect))
        dev_top = set(dev_effect.nlargest(top_k).index)
        ext_top = set(ext_effect.nlargest(top_k).index)
        stability_rows.append({"domain": domain, "n_features": len(dev_effect), "spearman_rho": rho,
                               "spearman_p": p_value, "top_k": top_k,
                               "top_k_overlap": len(dev_top & ext_top),
                               "top_k_jaccard": len(dev_top & ext_top) / len(dev_top | ext_top)})
        pd.DataFrame({"feature": dev_effect.index, "cohort1_absolute_effect": dev_effect.values,
                      "cohort2_absolute_effect": ext_effect.reindex(dev_effect.index).values}).to_csv(
            output_dir / f"{domain}_feature_effects.csv", index=False)

    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "domain_performance.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output_dir / "cohort1_fold_metrics.csv", index=False)
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(output_dir / "cross_cohort_feature_stability.csv", index=False)
    print("\nCross-cohort feature stability:", flush=True)
    print(stability.to_string(index=False), flush=True)
    print(f"Saved final domain analysis: {output_dir}", flush=True)
    return summary
