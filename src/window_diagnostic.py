"""Diagnose participant leakage with reconstructed 30-second EEG segments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_multitaper
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .evaluation import classification_metrics


PAPER_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "low_beta": (12.0, 16.0),
}


def consecutive_blocks(indices: np.ndarray, size: int = 6) -> list[np.ndarray]:
    """Return non-overlapping positions whose original window IDs are consecutive."""
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 1 or size < 1:
        raise ValueError("indices must be one-dimensional and size must be positive")
    if len(indices) == 0:
        return []
    boundaries = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, len(indices)]
    blocks: list[np.ndarray] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        usable = (right - left) // size * size
        blocks.extend(np.arange(start, start + size) for start in range(left, left + usable, size))
    return blocks


def _multitaper_bandpower(segment: np.ndarray, sfreq: float) -> np.ndarray:
    psd, frequencies = psd_array_multitaper(
        np.asarray(segment, dtype=np.float64),
        sfreq=sfreq,
        fmin=0.5,
        fmax=16.0,
        bandwidth=1.0,
        adaptive=False,
        low_bias=True,
        normalization="full",
        verbose="ERROR",
    )
    values = []
    tiny = np.finfo(np.float64).tiny
    for low, high in PAPER_BANDS.values():
        include = (frequencies >= low) & (frequencies < high)
        values.append(np.log10(np.maximum(np.trapezoid(psd[:, include], frequencies[include], axis=-1), tiny)))
    return np.stack(values, axis=-1).reshape(-1)


def build_segment_table(
    manifest: pd.DataFrame, cache_path: Path, rebuild: bool = False, role: str = "development"
) -> pd.DataFrame:
    """Join six consecutive cleaned five-second windows and extract paper PSD bands."""
    if cache_path.exists() and not rebuild:
        return pd.read_parquet(cache_path)
    rows: list[dict[str, object]] = []
    feature_names: list[str] | None = None
    cohort_rows = manifest.loc[
        manifest["role"].eq(role) & manifest["qc_pass"].eq(True)
    ]
    for number, record in enumerate(cohort_rows.itertuples(index=False), start=1):
        artifact_path = Path(record.artifact_path)
        with np.load(artifact_path, allow_pickle=False) as artifact:
            windows = np.asarray(artifact["x_clean_eeg"], dtype=np.float32)
            original_indices = np.asarray(artifact["valid_window_indices"], dtype=int)
            channels = artifact["channels"].astype(str).tolist()
        blocks = consecutive_blocks(original_indices, 6)
        if feature_names is None:
            feature_names = [f"{channel}__{band}__log_psd" for channel in channels for band in PAPER_BANDS]
        for segment_number, positions in enumerate(blocks):
            joined = windows[positions].transpose(1, 0, 2).reshape(windows.shape[1], -1)
            features = _multitaper_bandpower(joined, sfreq=250.0)
            row: dict[str, object] = {
                "participant_id": str(record.participant_id),
                "label": int(record.label),
                "segment": segment_number,
                "first_window": int(original_indices[positions[0]]),
                "last_window": int(original_indices[positions[-1]]),
            }
            row.update(zip(feature_names, features))
            rows.append(row)
        print(
            f"30-second {role} features: {number}/{len(cohort_rows)} {record.participant_id} | "
            f"{len(blocks)} valid segments",
            flush=True,
        )
    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("No six-window consecutive blocks were available")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache_path, index=False)
    return table


def permute_participant_labels(table: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle labels between participants while keeping all windows of a participant together."""
    participant_labels = (
        table[["participant_id", "label"]]
        .drop_duplicates()
        .sort_values("participant_id")
        .reset_index(drop=True)
    )
    if participant_labels["participant_id"].duplicated().any():
        raise ValueError("Each participant must have exactly one original label")
    rng = np.random.default_rng(seed)
    participant_labels["original_label"] = participant_labels["label"].astype(int)
    participant_labels["permuted_label"] = rng.permutation(participant_labels["original_label"].to_numpy())
    mapping = participant_labels.set_index("participant_id")["permuted_label"]
    permuted = table.copy()
    permuted["label"] = permuted["participant_id"].map(mapping).astype(int)
    return permuted, participant_labels[["participant_id", "original_label", "permuted_label"]]


def _estimator(name: str, seed: int):
    if name == "rbf_svm":
        classifier = SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)
    elif name == "gpc":
        classifier = GaussianProcessClassifier(kernel=RBF(1.0), random_state=seed, max_iter_predict=100)
    else:
        raise ValueError(f"Unknown diagnostic model: {name}")
    return Pipeline([("scale", StandardScaler()), ("model", classifier)])


def _evaluate(table: pd.DataFrame, protocol: str, model: str, seed: int, folds: int = 5, verbose: bool = True):
    metadata = {"participant_id", "label", "segment", "first_window", "last_window"}
    columns = [column for column in table if column not in metadata]
    X = table[columns].to_numpy(dtype=np.float64)
    y = table["label"].to_numpy(dtype=int)
    groups = table["participant_id"].astype(str).to_numpy()
    if protocol == "random_windows":
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
        splits = splitter.split(X, y)
    elif protocol == "grouped_participants":
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        splits = splitter.split(X, y, groups)
    else:
        raise ValueError(protocol)

    prediction_rows, metric_rows = [], []
    base = _estimator(model, seed)
    for fold, (train, test) in enumerate(splits, start=1):
        estimator = clone(base).fit(X[train], y[train])
        scores = estimator.predict_proba(X[test])[:, 1]
        metrics = classification_metrics(y[test], scores, 0.5)
        overlap = len(set(groups[train]) & set(groups[test]))
        metric_rows.append({"protocol": protocol, "fold": fold, "n_windows": len(test), "n_participants": len(set(groups[test])), "participant_overlap": overlap, **metrics})
        if verbose:
            print(
                f"{protocol}: fold {fold}/{folds} completed | windows={len(test)} | "
                f"participants={len(set(groups[test]))} | train/test participant overlap={overlap} | "
                f"accuracy={metrics['accuracy']:.3f} | AUC={metrics['roc_auc']:.3f} | "
                f"balanced_accuracy={metrics['balanced_accuracy']:.3f}",
                flush=True,
            )
        for index, score in zip(test, scores):
            prediction_rows.append({
                "protocol": protocol,
                "fold": fold,
                "participant_id": groups[index],
                "label": int(y[index]),
                "segment": int(table.iloc[index]["segment"]),
                "score": float(score),
                "prediction": int(score >= 0.5),
            })

    predictions = pd.DataFrame(prediction_rows)
    participant_predictions = predictions.groupby(["protocol", "participant_id", "label"], as_index=False).agg(
        score=("score", "mean"), n_segments=("score", "size")
    )
    participant_predictions["prediction"] = (participant_predictions["score"] >= 0.5).astype(int)
    summary = {"protocol": protocol, "level": "participant", **classification_metrics(
        participant_predictions["label"], participant_predictions["score"], 0.5
    )}
    return predictions, participant_predictions, pd.DataFrame(metric_rows), summary


def run_window_diagnostic(
    config: Mapping,
    paths,
    model: str = "rbf_svm",
    rebuild_features: bool = False,
    permute_labels: bool = False,
    permutation_repeats: int = 0,
) -> pd.DataFrame:
    """Run the same 30-second features under leaky and leakage-safe splitting."""
    manifest = pd.read_parquet(paths.processed / "manifest.parquet")
    cache = paths.processed / "window_diagnostic" / "segments_30s_multitaper.parquet"
    table = build_segment_table(manifest, cache, rebuild=rebuild_features)
    seed = int(config["project"]["seed"])
    if permutation_repeats < 0:
        raise ValueError("permutation_repeats must be non-negative")
    if permute_labels and permutation_repeats:
        raise ValueError("Use either --permute-labels or --permutation-repeats, not both")
    if permutation_repeats:
        output = paths.results / "window_diagnostic" / f"{model}_permutation_test"
        output.mkdir(parents=True, exist_ok=True)
        null_rows = []
        for repeat in range(permutation_repeats):
            permuted, _ = permute_participant_labels(table, seed + repeat)
            _, _, _, summary = _evaluate(
                permuted, "grouped_participants", model, seed, verbose=False
            )
            null_rows.append({"permutation": repeat + 1, "seed": seed + repeat, **summary})
            print(
                f"permutation {repeat + 1}/{permutation_repeats} completed | "
                f"grouped participant AUC={summary['roc_auc']:.3f} | "
                f"balanced_accuracy={summary['balanced_accuracy']:.3f}",
                flush=True,
            )
        null = pd.DataFrame(null_rows)
        null.to_csv(output / "grouped_permutation_null.csv", index=False)
        observed_path = paths.results / "window_diagnostic" / model / "participant_summary.csv"
        result = {
            "model": model,
            "permutations": permutation_repeats,
            "null_auc_mean": float(null["roc_auc"].mean()),
            "null_auc_std": float(null["roc_auc"].std(ddof=1)),
            "null_auc_95_lower": float(null["roc_auc"].quantile(0.025)),
            "null_auc_95_upper": float(null["roc_auc"].quantile(0.975)),
        }
        if observed_path.exists():
            observed = pd.read_csv(observed_path)
            observed_auc = float(observed.loc[observed["protocol"].eq("grouped_participants"), "roc_auc"].iloc[0])
            result["observed_grouped_auc"] = observed_auc
            result["empirical_p_auc"] = float((1 + (null["roc_auc"] >= observed_auc).sum()) / (permutation_repeats + 1))
        result_table = pd.DataFrame([result])
        result_table.to_csv(output / "permutation_test_summary.csv", index=False)
        print(f"Saved grouped permutation test: {output}", flush=True)
        return result_table
    label_mode = "permuted_participant_labels" if permute_labels else "real_labels"
    output = paths.results / "window_diagnostic" / (f"{model}_permuted" if permute_labels else model)
    output.mkdir(parents=True, exist_ok=True)
    if permute_labels:
        table, label_mapping = permute_participant_labels(table, seed)
        label_mapping.to_csv(output / "participant_label_permutation.csv", index=False)
        print("Labels shuffled once between participants; all windows retain their participant's shuffled label.", flush=True)
    summaries = []
    for protocol in ("random_windows", "grouped_participants"):
        predictions, participant_predictions, fold_metrics, summary = _evaluate(table, protocol, model, seed)
        predictions.to_parquet(output / f"{protocol}_window_predictions.parquet", index=False)
        participant_predictions.to_csv(output / f"{protocol}_participant_predictions.csv", index=False)
        fold_metrics.to_csv(output / f"{protocol}_fold_metrics.csv", index=False)
        summaries.append({"label_mode": label_mode, **summary})
    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(output / "participant_summary.csv", index=False)
    print(f"Saved 30-second split diagnostic: {output}", flush=True)
    return summary_table
