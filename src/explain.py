"""SHAP computation, aggregation, stability, and EEG feature plots."""

from __future__ import annotations

from pathlib import Path
from itertools import combinations
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit

from .evaluation import feature_stability


def _pipeline_parts(estimator: Any, X: pd.DataFrame | np.ndarray) -> tuple[Any, np.ndarray]:
    if hasattr(estimator, "steps"):
        transformer = estimator[:-1]
        model = estimator.steps[-1][1]
        transformed = transformer.transform(X)
        if hasattr(model, "estimator_"):
            model = model.estimator_
        return model, np.asarray(transformed)
    return estimator, np.asarray(X)


def compute_shap_values(
    estimator: Any,
    X: pd.DataFrame,
    background: pd.DataFrame,
    max_background: int = 30,
    seed: int = 2026,
    background_labels: Sequence[int] | None = None,
) -> np.ndarray:
    """Use an explainer matched to the fitted model family."""
    import shap

    rng = np.random.default_rng(seed)
    if len(background) > max_background:
        if background_labels is not None:
            labels = np.asarray(background_labels)
            if len(labels) != len(background):
                raise ValueError("SHAP background labels must align with background rows")
            try:
                splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_background, random_state=seed)
                selected, _ = next(splitter.split(np.zeros(len(labels)), labels))
            except ValueError:
                selected = rng.choice(len(background), max_background, replace=False)
        else:
            selected = rng.choice(len(background), max_background, replace=False)
        background = background.iloc[selected]
    model, values = _pipeline_parts(estimator, X)
    _, background_values = _pipeline_parts(estimator, background)
    if hasattr(model, "tree_") or hasattr(model, "estimators_") or model.__class__.__module__.startswith("xgboost"):
        explanation = shap.TreeExplainer(model).shap_values(values)
    elif hasattr(model, "coef_"):
        explanation = shap.LinearExplainer(model, background_values).shap_values(values)
    else:
        if hasattr(model, "predict_proba"):
            prediction = lambda data: model.predict_proba(data)[:, 1]
        else:
            prediction = model.decision_function
        explanation = shap.KernelExplainer(prediction, background_values).shap_values(
            values,
            nsamples=min(200, 2 * values.shape[1] + 1),
            silent=True,
        )
    if isinstance(explanation, list):
        explanation = explanation[-1]
    array = np.asarray(explanation)
    if array.ndim == 3:
        array = array[..., -1]
    return array.astype(np.float32)


def heldout_shap(
    fitted_folds: Sequence[dict[str, Any]],
    model_name: str,
    X: pd.DataFrame,
    max_background: int = 30,
    seed: int = 2026,
    y: Sequence[int] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute explanations only on each fold's held-out participants."""
    arrays = []
    index_rows = []
    for item in fitted_folds:
        if item["model"] != model_name:
            continue
        train = np.asarray(item["train_indices"])
        validation = np.asarray(item["validation_indices"])
        values = compute_shap_values(
            item["estimator"],
            X.iloc[validation],
            X.iloc[train],
            max_background=max_background,
            seed=seed + int(item["repeat"]) * 100 + int(item["fold"]),
            background_labels=np.asarray(y)[train] if y is not None else None,
        )
        arrays.append(values)
        index_rows.extend(
            {"row_index": int(index), "repeat": item["repeat"], "fold": item["fold"]}
            for index in validation
        )
    if not arrays:
        raise ValueError(f"No fitted folds found for {model_name}")
    return np.concatenate(arrays, axis=0), pd.DataFrame(index_rows)


def foldwise_stability(
    shap_values: np.ndarray,
    index_table: pd.DataFrame,
    top_k: Sequence[int] = (10, 20),
) -> pd.DataFrame:
    """Pairwise rank and top-feature agreement across held-out outer folds."""
    values = np.asarray(shap_values)
    if len(values) != len(index_table):
        raise ValueError("SHAP values and index table must have equal rows")
    fold_importance: dict[tuple[int, int], np.ndarray] = {}
    for key, rows in index_table.groupby(["repeat", "fold"]).groups.items():
        fold_importance[(int(key[0]), int(key[1]))] = np.mean(np.abs(values[list(rows)]), axis=0)
    output = []
    for first, second in combinations(sorted(fold_importance), 2):
        metrics = feature_stability(fold_importance[first], fold_importance[second], top_k)
        output.append(
            {
                "repeat_a": first[0],
                "fold_a": first[1],
                "repeat_b": second[0],
                "fold_b": second[1],
                **metrics,
            }
        )
    return pd.DataFrame(output)


def mean_absolute_importance(shap_values: np.ndarray, feature_names: Sequence[str]) -> pd.Series:
    values = np.mean(np.abs(np.asarray(shap_values)), axis=0)
    return pd.Series(values, index=list(feature_names), name="mean_abs_shap").sort_values(ascending=False)


def bootstrap_stability(
    shap_a: np.ndarray,
    shap_b: np.ndarray,
    top_k: Sequence[int] = (10, 20),
    n_resamples: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    a = np.asarray(shap_a)
    b = np.asarray(shap_b)
    for _ in range(n_resamples):
        importance_a = np.mean(np.abs(a[rng.choice(len(a), len(a), replace=True)]), axis=0)
        importance_b = np.mean(np.abs(b[rng.choice(len(b), len(b), replace=True)]), axis=0)
        rows.append(feature_stability(importance_a, importance_b, top_k))
    return pd.DataFrame(rows)


def importance_matrix(importance: pd.Series) -> pd.DataFrame:
    rows = []
    for feature, value in importance.items():
        parts = feature.split("__")
        if len(parts) < 3:
            continue
        rows.append({"channel": parts[0], "band": parts[1], "importance": value})
    return pd.DataFrame(rows).pivot(index="channel", columns="band", values="importance")


def plot_importance_heatmap(importance: pd.Series, output_path: str | Path) -> Path:
    matrix = importance_matrix(importance)
    desired = [band for band in ("delta", "theta", "alpha", "beta") if band in matrix.columns]
    matrix = matrix[desired]
    height = max(5.0, 0.18 * len(matrix))
    figure, axis = plt.subplots(figsize=(7, height))
    sns.heatmap(matrix, cmap="mako", ax=axis)
    axis.set_title("Mean absolute SHAP importance")
    axis.set_xlabel("Frequency band")
    axis.set_ylabel("Electrode")
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200)
    plt.close(figure)
    return destination


def plot_band_topomaps(importance: pd.Series, output_path: str | Path) -> Path:
    import mne

    matrix = importance_matrix(importance)
    montage = mne.channels.make_standard_montage("colin27_1005")
    available = [channel for channel in matrix.index if channel in montage.ch_names]
    if len(available) < 4:
        raise ValueError("Too few standard-position electrodes for a topomap")
    info = mne.create_info(available, sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    bands = [band for band in ("delta", "theta", "alpha", "beta") if band in matrix.columns]
    figure, axes = plt.subplots(1, len(bands), figsize=(4 * len(bands), 3.5))
    axes = np.atleast_1d(axes)
    vmax = float(np.nanmax(matrix.loc[available, bands].to_numpy()))
    for axis, band in zip(axes, bands):
        mne.viz.plot_topomap(matrix.loc[available, band].to_numpy(), info, axes=axis, show=False, vlim=(0, vmax))
        axis.set_title(band)
    figure.suptitle("Electrode-band SHAP importance")
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200)
    plt.close(figure)
    return destination
