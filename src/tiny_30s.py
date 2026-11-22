"""Tiny participant-level neural models over regional 30-second PSD sequences."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .evaluation import bootstrap_oof_predictions, classification_metrics, repeated_subject_splits, select_threshold
from .neural import SequenceScaler, fit_network, predict, tune


REGIONS = ("frontal", "central", "left_temporal", "right_temporal", "parietal", "occipital")
BANDS = ("delta", "theta", "alpha", "low_beta")
ARCHITECTURES = ("gru", "gnn", "gnn_gru", "deepset")
UNIQUE_COHORT_TAG = "unique77_v2"


def remove_repeated_sessions(table: pd.DataFrame, participant_column: str = "participant_id") -> tuple[pd.DataFrame, list[str]]:
    """Keep the base session when both ``sub-N`` and ``sub-NA`` are present."""
    ids = set(table[participant_column].astype(str))
    repeated = sorted(value for value in ids if value.endswith("A") and value[:-1] in ids)
    return table.loc[~table[participant_column].astype(str).isin(repeated)].copy(), repeated


def channel_region(channel: str) -> str | None:
    """Map standard 10-10 labels to six non-overlapping coarse regions."""
    name = str(channel)
    if name.startswith(("FT", "TP")) or name.startswith("T"):
        digits = [int(value) for value in name if value.isdigit()]
        return "left_temporal" if digits and digits[-1] % 2 else "right_temporal"
    if name.startswith("FC"):
        return "central"
    if name.startswith("CP"):
        return "parietal"
    if name.startswith(("Fp", "AF", "F")):
        return "frontal"
    if name.startswith("C"):
        return "central"
    if name.startswith(("PO", "O")):
        return "occipital"
    if name.startswith("P"):
        return "parietal"
    return None


def regional_sequences(table: pd.DataFrame, manifest: pd.DataFrame):
    table, excluded_repeated_sessions = remove_repeated_sessions(table)
    feature_columns = [column for column in table if column.endswith("__log_psd")]
    channel_map: dict[str, str] = {}
    lookup: dict[tuple[str, str], str] = {}
    for column in feature_columns:
        channel, band, _ = column.split("__", 2)
        region = channel_region(channel)
        if region is not None and band in BANDS:
            channel_map[channel] = region
            lookup[(channel, band)] = column
    missing_regions = [region for region in REGIONS if region not in set(channel_map.values())]
    if missing_regions:
        raise ValueError(f"No channels for regions: {missing_regions}")

    participants = table["participant_id"].astype(str).drop_duplicates().tolist()
    meta = (
        manifest.loc[manifest["participant_id"].astype(str).isin(participants)]
        .set_index("participant_id")
        .loc[participants]
        .reset_index()
    )
    sequences = []
    for participant in participants:
        rows = table.loc[table["participant_id"].astype(str).eq(participant)].sort_values("first_window")
        timesteps = np.empty((len(rows), len(REGIONS), len(BANDS)), dtype=np.float32)
        for region_index, region in enumerate(REGIONS):
            channels = [channel for channel, assigned in channel_map.items() if assigned == region]
            for band_index, band in enumerate(BANDS):
                columns = [lookup[(channel, band)] for channel in channels if (channel, band) in lookup]
                timesteps[:, region_index, band_index] = rows[columns].mean(axis=1).to_numpy(dtype=np.float32)
        if not np.isfinite(timesteps).all():
            raise ValueError(f"Non-finite regional sequence for {participant}")
        sequences.append(timesteps)
    schema = {
        "regions": list(REGIONS), "bands": list(BANDS), "channel_regions": channel_map,
        "window_seconds": 30, "participant_policy": UNIQUE_COHORT_TAG,
        "excluded_repeated_sessions": excluded_repeated_sessions,
    }
    return sequences, meta, schema


def regional_adjacency() -> np.ndarray:
    links = {
        ("frontal", "central"), ("frontal", "left_temporal"), ("frontal", "right_temporal"),
        ("central", "left_temporal"), ("central", "right_temporal"), ("central", "parietal"),
        ("left_temporal", "parietal"), ("right_temporal", "parietal"), ("parietal", "occipital"),
    }
    adjacency = np.eye(len(REGIONS), dtype=np.float32)
    for left, right in links:
        i, j = REGIONS.index(left), REGIONS.index(right)
        adjacency[i, j] = adjacency[j, i] = 1.0
    degree = adjacency.sum(axis=1)
    return adjacency / np.sqrt(degree[:, None] * degree[None, :])


def run_tiny_30s(config: Mapping, paths, architecture: str) -> pd.DataFrame:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Choose one of {ARCHITECTURES}")
    settings = config["tiny_30s"]
    directory = paths.results / "tiny_30s" / f"{settings['run_name']}_{UNIQUE_COHORT_TAG}" / architecture
    directory.mkdir(parents=True, exist_ok=True)
    summary_file = directory / "summary.csv"
    if summary_file.exists():
        return pd.read_csv(summary_file)

    table = pd.read_parquet(paths.processed / "window_diagnostic" / "segments_30s_multitaper.parquet")
    manifest = pd.read_parquet(paths.processed / "manifest.parquet")
    sequences, meta, schema = regional_sequences(table, manifest)
    y = meta["label"].to_numpy(dtype=int)
    adjacency = regional_adjacency()
    np.save(directory / "adjacency.npy", adjacency)
    (directory / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    model_config = copy.deepcopy(dict(config))
    model_config["neural"] = copy.deepcopy(dict(settings))
    validation = config["validation"]
    seed = int(config["project"]["seed"])
    splits = repeated_subject_splits(
        y, meta["acquisition"], int(validation["outer_folds"]), int(validation["outer_repeats"]), seed
    )
    predictions, fold_rows, parameter_counts = [], [], []
    for repeat, fold, train, valid in splits:
        print(f"tiny-30s-{architecture}: repeat {repeat + 1}/{validation['outer_repeats']}, fold {fold + 1}/{validation['outer_folds']}", flush=True)
        train_x = [sequences[index] for index in train]
        valid_x = [sequences[index] for index in valid]
        fold_seed = seed + repeat * 100 + fold
        best, _ = tune(architecture, train_x, y[train], meta.iloc[train], adjacency, model_config, fold_seed)
        scaler = SequenceScaler().fit(train_x)
        model, _, _ = fit_network(
            architecture, scaler.transform(train_x), y[train], adjacency, settings,
            int(best["hidden"]), fold_seed, epochs=int(best["epochs"]),
        )
        scores = predict(model, scaler.transform(valid_x), settings)
        threshold = select_threshold(y[train], best["scores"])
        metrics = classification_metrics(y[valid], scores, threshold)
        parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        parameter_counts.append(parameters)
        fold_rows.append({"model": f"tiny_30s_{architecture}", "repeat": repeat, "fold": fold, "parameters": parameters, **metrics})
        predictions.extend({
            "model": f"tiny_30s_{architecture}", "participant_id": meta.iloc[index].participant_id,
            "label": int(y[index]), "score": float(score), "fold_threshold": threshold,
            "repeat": repeat, "fold": fold,
        } for index, score in zip(valid, scores))
        print(
            f"tiny-30s-{architecture}: completed repeat {repeat + 1}/{validation['outer_repeats']}, "
            f"fold {fold + 1}/{validation['outer_folds']} | n={len(valid)} | parameters={parameters} | "
            f"AUC={metrics['roc_auc']:.3f} | balanced_accuracy={metrics['balanced_accuracy']:.3f} | "
            f"sensitivity={metrics['sensitivity']:.3f} | specificity={metrics['specificity']:.3f}",
            flush=True,
        )

    prediction_table = pd.DataFrame(predictions)
    prediction_table.to_parquet(directory / "oof_predictions.parquet", index=False)
    pd.DataFrame(fold_rows).to_csv(directory / "fold_metrics.csv", index=False)
    samples = bootstrap_oof_predictions(prediction_table, int(validation["bootstrap_resamples"]), seed)
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(directory / "internal_intervals.csv")
    aggregate = prediction_table.groupby(["participant_id", "label"], as_index=False)["score"].mean()
    aggregate = aggregate.set_index("participant_id").loc[meta.participant_id].reset_index()
    threshold = select_threshold(aggregate["label"], aggregate["score"])
    votes = prediction_table.assign(vote=prediction_table.score >= prediction_table.fold_threshold).groupby("participant_id").vote.mean().loc[meta.participant_id].to_numpy()
    summary = classification_metrics(y, aggregate["score"], threshold)
    vote_metrics = classification_metrics(y, votes, 0.5)
    for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "tn", "fp", "fn", "tp"):
        summary[key] = vote_metrics[key]
    summary.update(
        model=f"tiny_30s_{architecture}", parameters=int(np.median(parameter_counts)),
        timesteps_min=min(map(len, sequences)), timesteps_median=float(np.median(list(map(len, sequences)))),
        timesteps_max=max(map(len, sequences)), unit_of_analysis="participant",
    )
    result = pd.DataFrame([summary])
    result.to_csv(summary_file, index=False)
    aggregate.to_parquet(directory / "participant_oof.parquet", index=False)
    return result
