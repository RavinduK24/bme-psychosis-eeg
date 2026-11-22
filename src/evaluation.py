"""Leakage-safe validation, uncertainty, and stability analyses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import config_hash
from .data import assert_subject_disjoint
from .harmonization import CombatHarmonizer
from .models import ModelSpec, SCORE_VERSION, continuous_scores


@dataclass
class NestedCVResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary: pd.DataFrame
    fitted_folds: list[dict[str, Any]]


def composite_strata(y: Sequence[int], acquisition: Sequence[str], n_splits: int) -> np.ndarray:
    y_values = np.asarray(y).astype(str)
    batch = np.asarray(acquisition).astype(str)
    combined = np.char.add(np.char.add(y_values, "__"), batch)
    _, counts = np.unique(combined, return_counts=True)
    return combined if counts.min(initial=n_splits) >= n_splits else np.asarray(y)


def repeated_subject_splits(
    y: Sequence[int],
    acquisition: Sequence[str],
    n_splits: int = 4,
    n_repeats: int = 5,
    seed: int = 2026,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Deterministic repeated folds, stratified by diagnosis and acquisition when possible."""
    strata = composite_strata(y, acquisition, n_splits)
    indices = np.arange(len(y))
    output = []
    for repeat in range(n_repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train, validation) in enumerate(splitter.split(indices, strata)):
            output.append((repeat, fold, train, validation))
    return output


def select_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    false_positive, true_positive, thresholds = roc_curve(y_true, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    objective = true_positive[finite] - false_positive[finite]
    return float(thresholds[finite][int(np.argmax(objective))])


def classification_metrics(y_true: Sequence[int], scores: Sequence[float], threshold: float) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    predicted = (values >= threshold).astype(int)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "roc_auc": float(roc_auc_score(truth, values)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "sensitivity": float(recall_score(truth, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "brier": float(brier_score_loss(truth, values)) if np.all((values >= 0) & (values <= 1)) else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def _inner_splitter(y: np.ndarray, acquisition: np.ndarray, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    strata = composite_strata(y, acquisition, folds)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.arange(len(y)), strata))


def _oof_scores(estimator: Any, X: pd.DataFrame | np.ndarray, y: np.ndarray, splits: Iterable[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    scores = np.full(len(y), np.nan, dtype=float)
    for train, validation in splits:
        fitted = clone(estimator).fit(X.iloc[train] if hasattr(X, "iloc") else X[train], y[train])
        subset = X.iloc[validation] if hasattr(X, "iloc") else X[validation]
        scores[validation] = continuous_scores(fitted, subset)
    if np.isnan(scores).any():
        raise RuntimeError("Inner cross-validation did not predict every participant")
    return scores


def nested_cv_evaluate(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    metadata: pd.DataFrame,
    registry: Mapping[str, ModelSpec],
    config: Mapping[str, Any],
    model_names: Sequence[str] | None = None,
    retain_fitted_folds: bool = True,
) -> NestedCVResult:
    """Repeated nested CV with subject-level out-of-fold predictions."""
    y_values = np.asarray(y, dtype=int)
    meta = metadata.reset_index(drop=True)
    X_values = X.reset_index(drop=True)
    validation = config["validation"]
    seed = int(config["project"]["seed"])
    splits = repeated_subject_splits(
        y_values,
        meta["acquisition"],
        int(validation["outer_folds"]),
        int(validation["outer_repeats"]),
        seed,
    )
    selected_names = list(model_names or registry.keys())
    prediction_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    fitted_folds: list[dict[str, Any]] = []
    for name in selected_names:
        spec = registry[name]
        for repeat, fold, train, outer_validation in splits:
            print(f"{name}: repeat {repeat + 1}/{validation['outer_repeats']}, fold {fold + 1}/{validation['outer_folds']}", flush=True)
            assert_subject_disjoint(meta.iloc[train]["participant_id"], meta.iloc[outer_validation]["participant_id"])
            inner = _inner_splitter(
                y_values[train],
                meta.iloc[train]["acquisition"].to_numpy(),
                int(validation["inner_folds"]),
                seed + repeat * 100 + fold,
            )
            search = GridSearchCV(
                clone(spec.estimator),
                spec.parameter_grid or {},
                scoring="roc_auc",
                cv=inner,
                n_jobs=int(validation.get("n_jobs", 2)),
                refit=True,
                error_score="raise",
            )
            search.fit(X_values.iloc[train], y_values[train])
            inner_scores = _oof_scores(search.best_estimator_, X_values.iloc[train].reset_index(drop=True), y_values[train], inner)
            threshold = select_threshold(y_values[train], inner_scores)
            validation_scores = continuous_scores(search.best_estimator_, X_values.iloc[outer_validation])
            fold_result = classification_metrics(y_values[outer_validation], validation_scores, threshold)
            fold_rows.append(
                {
                    "model": name,
                    "repeat": repeat,
                    "fold": fold,
                    "best_params": json.dumps(search.best_params_, sort_keys=True, default=str),
                    **fold_result,
                }
            )
            print(
                f"{name}: completed repeat {repeat + 1}/{validation['outer_repeats']}, "
                f"fold {fold + 1}/{validation['outer_folds']} | n={len(outer_validation)} | "
                f"accuracy={fold_result['accuracy']:.3f} | AUC={fold_result['roc_auc']:.3f} | "
                f"balanced_accuracy={fold_result['balanced_accuracy']:.3f} | "
                f"sensitivity={fold_result['sensitivity']:.3f} | "
                f"specificity={fold_result['specificity']:.3f} | "
                f"precision={fold_result['precision']:.3f} | F1={fold_result['f1']:.3f} | "
                f"threshold={threshold:.4f}",
                flush=True,
            )
            for index, score in zip(outer_validation, validation_scores):
                prediction_rows.append(
                    {
                        "participant_id": meta.iloc[index]["participant_id"],
                        "model": name,
                        "repeat": repeat,
                        "fold": fold,
                        "label": int(y_values[index]),
                        "score": float(score),
                        "fold_threshold": threshold,
                        "fold_prediction": int(score >= threshold),
                    }
                )
            if retain_fitted_folds:
                fitted_folds.append(
                    {
                        "model": name,
                        "repeat": repeat,
                        "fold": fold,
                        "estimator": search.best_estimator_,
                        "train_indices": train,
                        "validation_indices": outer_validation,
                    }
                )
    predictions = pd.DataFrame(prediction_rows)
    aggregated = (
        predictions.groupby(["participant_id", "model", "label"], as_index=False)
        .agg(score=("score", "mean"), vote=("fold_prediction", "mean"))
    )
    summaries = []
    for name, group in aggregated.groupby("model"):
        threshold = select_threshold(group["label"], group["score"])
        metrics = classification_metrics(group["label"], group["score"], threshold)
        heldout_decisions = classification_metrics(group["label"], group["vote"], 0.5)
        for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "tn", "fp", "fn", "tp"):
            metrics[key] = heldout_decisions[key]
        summaries.append({"model": name, **metrics, "decision_source": "outer_fold_threshold_votes"})
    return NestedCVResult(predictions, pd.DataFrame(fold_rows), pd.DataFrame(summaries), fitted_folds)


def choose_model(summary: pd.DataFrame, registry: Mapping[str, ModelSpec], tolerance: float = 0.02) -> str:
    candidates = summary.loc[summary["model"] != "dummy"].copy()
    best_auc = float(candidates["roc_auc"].max())
    eligible = candidates.loc[candidates["roc_auc"] >= best_auc - tolerance, "model"]
    return min(eligible, key=lambda name: registry[name].complexity_rank)


def fit_locked_model(
    model_name: str,
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    metadata: pd.DataFrame,
    config: Mapping[str, Any],
    output_path: str | Path,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Tune on all development data, lock an OOF threshold, and persist."""
    y_values = np.asarray(y, dtype=int)
    seed = int(config["project"]["seed"])
    folds = int(config["validation"]["outer_folds"])
    splits = _inner_splitter(y_values, metadata["acquisition"].to_numpy(), folds, seed)
    search = GridSearchCV(clone(spec.estimator), spec.parameter_grid or {}, scoring="roc_auc", cv=splits, n_jobs=int(config["validation"].get("n_jobs", 2)), refit=True)
    search.fit(X, y_values)
    threshold_source = "repeated_nested_oof"
    if threshold is None:
        oof = _oof_scores(search.best_estimator_, X.reset_index(drop=True), y_values, splits)
        threshold = select_threshold(y_values, oof)
        threshold_source = "development_oof"
    locked = {
        "model_name": model_name,
        "estimator": search.best_estimator_,
        "best_params": search.best_params_,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "feature_columns": list(X.columns),
        "development_subject_ids": list(metadata["participant_id"]),
        "development_cohort": "ds003944",
        "external_cohort": "ds003947",
        "seed": seed,
        "config_hash": config_hash(config),
        "score_version": SCORE_VERSION,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(locked, destination)
    return locked


def evaluate_external(
    locked_model: Mapping[str, Any] | str | Path,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate a locked model; refuse overlap or an unexpected cohort."""
    locked = joblib.load(locked_model) if isinstance(locked_model, (str, Path)) else dict(locked_model)
    if locked.get("score_version") != SCORE_VERSION:
        raise RuntimeError("Locked model uses an older scoring protocol; rerun development in a new result root")
    feature_columns = list(locked["feature_columns"])
    if list(X.columns) != feature_columns:
        raise ValueError("External feature schema/order does not match the locked model")
    if set(metadata["cohort"]) != {locked["external_cohort"]}:
        raise ValueError(f"Expected only external cohort {locked['external_cohort']}")
    assert_subject_disjoint(locked["development_subject_ids"], metadata["participant_id"])
    scores = continuous_scores(locked["estimator"], X)
    metrics = classification_metrics(y, scores, float(locked["threshold"]))
    predictions = pd.DataFrame(
        {
            "participant_id": metadata["participant_id"].to_numpy(),
            "label": np.asarray(y, dtype=int),
            "score": scores,
            "prediction": (scores >= float(locked["threshold"])).astype(int),
        }
    )
    return metrics, predictions


def stratified_bootstrap_ci(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    frame = stratified_bootstrap_metrics(y_true, scores, threshold, n_resamples, seed)
    metrics = frame.drop(columns="bootstrap_draw")
    return pd.DataFrame(
        {
            "estimate": classification_metrics(y_true, scores, threshold),
            "lower": metrics.quantile(0.025),
            "upper": metrics.quantile(0.975),
        }
    )


def stratified_bootstrap_metrics(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Return participant-level bootstrap draws so uncertainty is auditable."""
    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    class_indices = [np.flatnonzero(truth == label) for label in (0, 1)]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_resamples):
        sample = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in class_indices])
        rows.append(classification_metrics(truth[sample], values[sample], threshold))
    frame = pd.DataFrame(rows)
    frame.index.name = "bootstrap_draw"
    return frame.reset_index()


def bootstrap_oof_predictions(predictions, n_resamples=2000, seed=2026):
    """Subject-level uncertainty with already-held-out decisions, no retuned threshold."""
    frame = predictions.copy()
    frame["vote"] = (frame.score >= frame.fold_threshold).astype(float)
    subjects = frame.groupby(["participant_id", "label"], as_index=False).agg(score=("score", "mean"), vote=("vote", "mean"))
    y, scores, votes = subjects.label.to_numpy(), subjects.score.to_numpy(), subjects.vote.to_numpy()
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    rows = []
    for draw in range(int(n_resamples)):
        sample = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in groups])
        metrics = classification_metrics(y[sample], votes[sample], .5)
        metrics['roc_auc'] = float(roc_auc_score(y[sample], scores[sample]))
        # Some estimators expose unbounded decision margins rather than
        # probabilities.  Keep those margins for AUROC, but constrain the
        # Brier input exactly as classification_metrics does above.
        sampled_scores = scores[sample]
        metrics['brier'] = (
            float(brier_score_loss(y[sample], sampled_scores))
            if np.all((sampled_scores >= 0) & (sampled_scores <= 1)) else np.nan
        )
        rows.append({'bootstrap_draw': draw, **metrics})
    return pd.DataFrame(rows)


def paired_bootstrap_difference(
    y_true: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 2026,
    metric: str = "roc_auc",
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    rng = np.random.default_rng(seed)
    indices_by_class = [np.flatnonzero(truth == label) for label in (0, 1)]
    if metric == "roc_auc":
        statistic = lambda yy, aa, bb: roc_auc_score(yy, aa) - roc_auc_score(yy, bb)
    elif metric == "balanced_accuracy":
        statistic = lambda yy, aa, bb: balanced_accuracy_score(yy, aa >= threshold_a) - balanced_accuracy_score(
            yy, bb >= threshold_b
        )
    else:
        raise ValueError("metric must be 'roc_auc' or 'balanced_accuracy'")
    differences = []
    for _ in range(n_resamples):
        sample = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in indices_by_class])
        differences.append(statistic(truth[sample], a[sample], b[sample]))
    differences = np.asarray(differences)
    return {
        "metric": metric,
        "difference": float(statistic(truth, a, b)),
        "lower": float(np.quantile(differences, 0.025)),
        "upper": float(np.quantile(differences, 0.975)),
        "p_two_sided": float(min(1., (1 + np.sum(np.abs(differences - statistic(truth, a, b)) >= abs(statistic(truth, a, b)))) / (len(differences) + 1))),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def permutation_auc_test(y_true: Sequence[int], scores: Sequence[float], n_resamples: int = 10000, seed: int = 2026) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    observed = roc_auc_score(truth, values)
    rng = np.random.default_rng(seed)
    null = np.asarray([roc_auc_score(rng.permutation(truth), values) for _ in range(n_resamples)])
    return {"observed_auc": float(observed), "p_value": float((1 + np.sum(null >= observed)) / (n_resamples + 1))}


def jaccard_top_k(a: Sequence[float], b: Sequence[float], k: int) -> float:
    first = set(np.argsort(np.abs(a))[-k:])
    second = set(np.argsort(np.abs(b))[-k:])
    return float(len(first & second) / len(first | second))


def feature_stability(a: Sequence[float], b: Sequence[float], top_k: Sequence[int] = (10, 20)) -> dict[str, float]:
    rho, p_value = spearmanr(np.abs(a), np.abs(b))
    result = {"spearman_rho": float(rho), "spearman_p": float(p_value)}
    result.update({f"jaccard_top_{k}": jaccard_top_k(a, b, k) for k in top_k})
    return result


def combat_cross_validate_fixed(
    spec: ModelSpec,
    best_params: Mapping[str, Any],
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    metadata: pd.DataFrame,
    config: Mapping[str, Any],
    fitted_folds: Sequence[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """ComBat on/off sensitivity using locked model parameters and saved split logic."""
    y_values = np.asarray(y, dtype=int)
    meta = metadata.reset_index(drop=True)
    values = X.reset_index(drop=True)
    cfg = config["validation"]
    splits = repeated_subject_splits(y_values, meta["acquisition"], int(cfg["outer_folds"]), int(cfg["outer_repeats"]), int(config["project"]["seed"]))
    rows = []
    for repeat, fold, train, validation in splits:
        imputer = SimpleImputer(strategy="median")
        train_imputed = imputer.fit_transform(values.iloc[train])
        validation_imputed = imputer.transform(values.iloc[validation])
        harmonizer = CombatHarmonizer()
        train_x = harmonizer.fit_transform(train_imputed, meta.iloc[train])
        validation_x = harmonizer.transform(validation_imputed, meta.iloc[validation])
        # Reuse parameters selected without this outer validation fold's labels.
        parameters = dict(best_params)
        if fitted_folds is not None:
            fitted = next(item for item in fitted_folds if item["model"] == spec.name and item["repeat"] == repeat and item["fold"] == fold)
            parameters = {key: fitted["estimator"].get_params()[key] for key in spec.parameter_grid}
        estimator = clone(spec.estimator).set_params(**parameters)
        estimator.fit(train_x, y_values[train])
        scores = continuous_scores(estimator, validation_x)
        for index, score in zip(validation, scores):
            rows.append({"participant_id": meta.iloc[index]["participant_id"], "label": int(y_values[index]), "score": float(score), "repeat": repeat, "fold": fold})
    return pd.DataFrame(rows)


def combat_external_sensitivity(
    spec: ModelSpec,
    best_params: Mapping[str, Any],
    development_X: pd.DataFrame,
    development_y: pd.Series | np.ndarray,
    development_metadata: pd.DataFrame,
    external_X: pd.DataFrame,
    external_y: pd.Series | np.ndarray,
    external_metadata: pd.DataFrame,
    threshold: float,
) -> tuple[dict[str, float], pd.DataFrame, CombatHarmonizer, Any]:
    """Fit ComBat and the locked estimator on development data only."""
    assert_subject_disjoint(development_metadata["participant_id"], external_metadata["participant_id"])
    imputer = SimpleImputer(strategy="median")
    development_imputed = imputer.fit_transform(development_X)
    external_imputed = imputer.transform(external_X)
    harmonizer = CombatHarmonizer()
    train_values = harmonizer.fit_transform(development_imputed, development_metadata)
    test_values = harmonizer.transform(external_imputed, external_metadata)
    estimator = clone(spec.estimator).set_params(**dict(best_params))
    estimator.fit(train_values, np.asarray(development_y, dtype=int))
    scores = continuous_scores(estimator, test_values)
    metrics = classification_metrics(external_y, scores, threshold)
    predictions = pd.DataFrame(
        {
            "participant_id": external_metadata["participant_id"].to_numpy(),
            "label": np.asarray(external_y, dtype=int),
            "score": scores,
            "prediction": (scores >= threshold).astype(int),
        }
    )
    return metrics, predictions, harmonizer, estimator


def acquisition_shift_auc(X: pd.DataFrame | np.ndarray, acquisition: Sequence[str], seed: int = 2026) -> float:
    labels = pd.Series(acquisition).astype("category").cat.codes.to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("Acquisition-shift classifier requires exactly two batches")
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    scores = np.empty(len(labels), dtype=float)
    estimator = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
        ]
    )
    for train, validation in splitter.split(X, labels):
        train_x = X.iloc[train] if hasattr(X, "iloc") else X[train]
        validation_x = X.iloc[validation] if hasattr(X, "iloc") else X[validation]
        fitted = clone(estimator).fit(train_x, labels[train])
        scores[validation] = fitted.predict_proba(validation_x)[:, 1]
    return float(roc_auc_score(labels, scores))


def acquisition_shift_auc_after_combat(
    X: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    seed: int = 2026,
) -> float:
    """Cross-validated acquisition prediction after train-only ComBat."""
    values = X.reset_index(drop=True) if hasattr(X, "reset_index") else np.asarray(X)
    meta = metadata.reset_index(drop=True)
    labels = meta["acquisition"].astype("category").cat.codes.to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("Acquisition-shift classifier requires exactly two batches")
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    scores = np.empty(len(labels), dtype=float)
    for train, validation in splitter.split(np.arange(len(labels)), labels):
        train_x = values.iloc[train] if hasattr(values, "iloc") else values[train]
        validation_x = values.iloc[validation] if hasattr(values, "iloc") else values[validation]
        imputer = SimpleImputer(strategy="median")
        train_imputed = imputer.fit_transform(train_x)
        validation_imputed = imputer.transform(validation_x)
        harmonizer = CombatHarmonizer()
        train_harmonized = harmonizer.fit_transform(train_imputed, meta.iloc[train])
        validation_harmonized = harmonizer.transform(validation_imputed, meta.iloc[validation])
        estimator = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
            ]
        )
        fitted = estimator.fit(train_harmonized, labels[train])
        scores[validation] = fitted.predict_proba(validation_harmonized)[:, 1]
    return float(roc_auc_score(labels, scores))
