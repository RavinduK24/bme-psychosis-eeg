"""Frozen pretrained EEGPT encoder with a fold-local linear participant probe."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ProjectPaths, config_hash
from .evaluation import bootstrap_oof_predictions, nested_cv_evaluate
from .models import ModelSpec
from .train import _require_processed_coverage, _save_nested_result, _write_json


CHECKPOINT = "braindecode/eegpt-pretrained"
EXTRACTION_VERSION = "eegpt_frozen_19ch_256hz_4s_mean_v2"
EEGPT_PROBE_CHANNELS = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ",
    "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
)


def _subject_embedding(
    artifact: Path, cache: Path, *, expected_hash: str,
    channel_indices: list[int], channels: list[str], encoder: Any, chan_ids: Any, device: Any,
) -> np.ndarray:
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if (str(saved["config_hash"].item()) == expected_hash
                    and str(saved["version"].item()) == EXTRACTION_VERSION
                    and saved["channels"].tolist() == channels):
                return saved["embedding"].astype(np.float32, copy=False)
    import torch

    with np.load(artifact, allow_pickle=False) as data:
        if str(data["config_hash"].item()) != expected_hash or not bool(data["qc_pass"].item()):
            raise ValueError(f"Outdated or failed-QC EEG artifact: {artifact}")
        if data["channels"].tolist() != json.loads((artifact.parents[2] / "channels.json").read_text(encoding="utf-8")):
            raise ValueError(f"EEG channel schema mismatch: {artifact}")
        waves = data["x_clean_eeg"][:, channel_indices, :]
        if waves.ndim != 3 or not len(waves) or waves.shape[-1] != 1250 or not np.isfinite(waves).all():
            raise ValueError(f"Expected finite five-second 250 Hz EEG windows: {artifact}")
        # Original EEGPT encoder uses 256 Hz, 4 s, 64-sample patches.
        waves = resample_poly(waves.astype(np.float32) * 1e6, 128, 125, axis=-1)
    clips = np.concatenate((waves[..., :1024], waves[..., 256:1280]), axis=0)
    if clips.shape[-1] != 1024:
        raise ValueError(f"EEGPT clip geometry mismatch: {artifact}")
    total = None
    count = 0
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(clips), 16):
            batch = torch.from_numpy(np.ascontiguousarray(clips[start:start + 16])).to(device)
            encoded = encoder(batch, chan_ids)
            if encoded.ndim != 4:
                raise ValueError(f"Expected EEGPT summary tokens, received {tuple(encoded.shape)}")
            pooled = encoded.mean(dim=(1, 2)).detach().cpu().numpy().astype(np.float64)
            total = pooled.sum(axis=0) if total is None else total + pooled.sum(axis=0)
            count += len(pooled)
    embedding = (total / count).astype(np.float32)
    if embedding.shape != (512,) or not np.isfinite(embedding).all():
        raise ValueError(f"Invalid EEGPT participant embedding: {artifact}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, embedding=embedding, config_hash=expected_hash,
                            version=EXTRACTION_VERSION, channels=np.asarray(channels))
    os.replace(temporary, cache)
    return embedding


def run_eegpt_baseline(config: Mapping[str, Any], paths: ProjectPaths) -> dict[str, Any]:
    """Extract frozen embeddings once; fit only linear probes inside nested CV."""
    directory = paths.results / "baseline_individual" / "eegpt_frozen" / "eegpt"
    complete = directory / "development_complete.json"
    if complete.is_file():
        saved = json.loads(complete.read_text(encoding="utf-8"))
        if saved["config_hash"] != config_hash(config):
            raise RuntimeError("Existing EEGPT result uses different preprocessing settings")
        return {"model": "eegpt", "summary": pd.read_csv(directory / "model_summary.csv"),
                "baseline_dir": directory, "status": "already_complete"}
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["development"])
    cohort = config["datasets"]["development"]["openneuro_id"]
    development = table.loc[(table["cohort"] == cohort) & table["qc_pass"].astype(bool)].reset_index(drop=True)
    if development["participant_id"].duplicated().any() or set(development["label"]) != {0, 1}:
        raise ValueError("Need unique development participants and both classes after QC")
    try:
        import torch
        from braindecode.models import EEGPT
    except ImportError as exc:
        raise RuntimeError("Install EEGPT dependencies: python -m pip install -r requirements-eegpt.txt") from exc
    all_channels = json.loads((paths.processed / "channels.json").read_text(encoding="utf-8"))
    channel_lookup = {name.upper(): index for index, name in enumerate(all_channels)}
    missing = [name for name in EEGPT_PROBE_CHANNELS if name not in channel_lookup]
    if missing:
        raise ValueError(f"EEGPT 19-channel probe montage is missing: {missing}")
    channel_indices = [channel_lookup[name] for name in EEGPT_PROBE_CHANNELS]
    channels = [all_channels[index] for index in channel_indices]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen EEGPT checkpoint {CHECKPOINT} on {device}", flush=True)
    model = EEGPT.from_pretrained(CHECKPOINT).to(device)
    encoder = model.target_encoder.eval()
    chan_ids = encoder.prepare_chan_ids([name.upper() for name in channels]).to(device)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    vectors = []
    for index, row in enumerate(development.itertuples(), 1):
        print(f"EEGPT extraction {index}/{len(development)}: {row.participant_id}", flush=True)
        artifact = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not artifact.is_file():
            artifact = Path(row.artifact_path)
        cache = paths.processed / "eegpt_frozen" / cohort / f"{row.participant_id}.npz"
        vectors.append(_subject_embedding(artifact, cache, expected_hash=config_hash(config),
                                          channel_indices=channel_indices, channels=channels,
                                          encoder=encoder, chan_ids=chan_ids, device=device))
    del model, encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    X = pd.DataFrame(np.stack(vectors), columns=[f"eegpt_{index:03d}" for index in range(512)])
    y = development["label"].astype(int)
    metadata = development[[name for name in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz") if name in development]]
    estimator = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=int(config["project"]["seed"]))),
    ])
    spec = ModelSpec("eegpt", estimator, {"model__C": [0.01, 0.1, 1.0, 10.0]}, 10)
    run_config = copy.deepcopy(config)
    run_config["validation"]["n_jobs"] = 1
    result = nested_cv_evaluate(X, y, metadata, {"eegpt": spec}, run_config, retain_fitted_folds=False)
    _save_nested_result(result, directory)
    samples = bootstrap_oof_predictions(result.predictions, config["validation"]["bootstrap_resamples"], config["project"]["seed"])
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(directory / "internal_intervals.csv")
    _write_json({"config_hash": config_hash(config), "model": "eegpt", "feature_set": "eegpt_frozen",
                 "checkpoint": CHECKPOINT, "extraction_version": EXTRACTION_VERSION,
                 "encoder_frozen": True, "channels": channels, "feature_columns": list(X.columns),
                 "external_evaluation_authorized": False}, directory / "run_metadata.json")
    _write_json({"config_hash": config_hash(config), "status": "complete"}, complete)
    return {"model": "eegpt", "summary": result.summary, "baseline_dir": directory, "status": "complete"}
