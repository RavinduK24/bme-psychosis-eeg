"""Participant-level models trained directly on cleaned EEG waveforms.

Every split is made by participant. A network embeds each retained five-second
window, mean-pools the embeddings within that participant, and produces one
participant-level logit. This avoids treating correlated windows as independent
samples and prevents participant leakage across folds.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .config import config_hash, seed_everything
from .literature_eeg import LITERATURE_ARCHITECTURES, build_literature_encoder
from .evaluation import (
    bootstrap_oof_predictions,
    classification_metrics,
    composite_strata,
    permutation_auc_test,
    repeated_subject_splits,
    select_threshold,
    stratified_bootstrap_metrics,
)

RAW_ARCHITECTURES = ("eegnet", "cnn", "tcn") + LITERATURE_ARCHITECTURES


def _json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)),
        encoding="utf-8",
    )


def load_raw_sequences(config, paths, role):
    """Load cleaned waveforms for exactly one cohort."""
    from .train import _require_processed_coverage

    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, [role])
    cohort = config["datasets"][role]["openneuro_id"]
    meta = table.loc[(table.cohort == cohort) & table.qc_pass.astype(bool)].reset_index(drop=True)
    if meta.participant_id.duplicated().any() or set(meta.label) != {0, 1}:
        raise ValueError("Need unique participants and both classes after QC")

    settings = config["raw_neural"]
    factor = int(settings["downsample_factor"])
    cap = settings.get("max_windows")
    if factor < 1 or (cap is not None and int(cap) < 1):
        raise ValueError("downsample_factor and max_windows must be positive")
    sequences, schema, source_hashes = [], None, []
    for row in meta.itertuples():
        path = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not path.is_file():
            path = Path(row.artifact_path)
        with np.load(path, allow_pickle=False) as data:
            if "x_clean_eeg" not in data.files:
                raise ValueError("Artifacts do not contain cleaned EEG; rerun preprocessing")
            if not bool(data["qc_pass"].item()):
                raise ValueError(f"QC table/artifact mismatch: {row.participant_id}")
            x = data["x_clean_eeg"].astype(np.float32, copy=False)
            indices = data["valid_window_indices"]
            channels = data["channels"].tolist()
            if x.ndim != 3 or len(x) == 0 or len(indices) != len(x) or np.any(np.diff(indices) <= 0):
                raise ValueError(f"Invalid chronological waveform tensor: {row.participant_id}")
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite cleaned EEG: {row.participant_id}")
            if cap is not None and len(x) > int(cap):
                chosen = np.linspace(0, len(x) - 1, int(cap), dtype=int)
                x = x[chosen]
            x = np.ascontiguousarray(x[..., ::factor])
            current = {"channels": channels, "samples_per_window": int(x.shape[-1])}
            if schema is not None and current != schema:
                raise ValueError("Subject channel/sample schema differs")
            schema = current
            sequences.append(x)
            source_hashes.append(str(data["config_hash"].item()))
    if len(set(source_hashes)) != 1:
        raise ValueError("Mixed preprocessing hashes; finish preprocessing consistently")
    schema.update(
        preprocessing_hash=source_hashes[0],
        original_sfreq=float(config["preprocessing"]["target_sfreq"]),
        model_sfreq=float(config["preprocessing"]["target_sfreq"]) / factor,
        window_seconds=float(config["preprocessing"]["window_seconds"]),
        units="volts_before_fold_local_scaling",
    )
    return sequences, meta, schema


class RawChannelScaler:
    """Equal-participant channel moments, fitted on training participants only."""

    def fit(self, sequences):
        means = np.stack([x.astype(np.float64).mean(axis=(0, 2)) for x in sequences])
        seconds = np.stack([(x.astype(np.float64) ** 2).mean(axis=(0, 2)) for x in sequences])
        self.mean = means.mean(axis=0)
        self.scale = np.sqrt(np.maximum(seconds.mean(axis=0) - self.mean**2, 0.0))
        self.scale[self.scale < 1e-12] = 1.0
        return self

    def transform(self, sequences):
        return [((x - self.mean[None, :, None]) / self.scale[None, :, None]).astype(np.float32) for x in sequences]


class _TCNBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
        )
        self.activation = nn.ELU()

    def forward(self, x):
        return self.activation(x + self.net(x))


class RawEEGNetwork(nn.Module):
    """Window encoder followed by participant-level mean pooling."""

    def __init__(self, architecture, channels, samples, width, dropout):
        super().__init__()
        if architecture not in RAW_ARCHITECTURES:
            raise ValueError(f"Unknown raw architecture {architecture}")
        self.architecture = architecture
        if architecture in LITERATURE_ARCHITECTURES:
            self.encoder, features = build_literature_encoder(
                architecture, channels, samples, width, dropout
            )
        elif architecture == "eegnet":
            # EEGNet's reference defaults assume 128 Hz. Preserve the same
            # temporal receptive fields at this project's 250 Hz sampling.
            temporal_kernel = 128
            depth = 2
            features = width * depth
            self.encoder = nn.Sequential(
                nn.Conv2d(1, width, (1, temporal_kernel), padding="same", bias=False),
                nn.BatchNorm2d(width, eps=1e-3, momentum=0.01),
                nn.Conv2d(width, features, (channels, 1), groups=width, bias=False),
                nn.BatchNorm2d(features, eps=1e-3, momentum=0.01),
                nn.ELU(),
                nn.AvgPool2d((1, 8)),
                nn.Dropout(dropout),
                nn.Conv2d(features, features, (1, 32), padding="same", groups=features, bias=False),
                nn.Conv2d(features, features, 1, bias=False),
                nn.BatchNorm2d(features, eps=1e-3, momentum=0.01),
                nn.ELU(),
                nn.AvgPool2d((1, 16)),
                nn.Dropout(dropout),
                nn.Flatten(),
            )
            temporal = (samples // 8) // 16
            features = features * temporal
        elif architecture == "cnn":
            features = width * 4
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, width * 2, 25, stride=2, padding=12, bias=False),
                nn.BatchNorm1d(width * 2),
                nn.ELU(),
                nn.MaxPool1d(4),
                nn.Dropout(dropout),
                nn.Conv1d(width * 2, features, 15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(features),
                nn.ELU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
        else:
            features = width * 2
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, features, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(features),
                nn.ELU(),
                _TCNBlock(features, 1, dropout),
                _TCNBlock(features, 2, dropout),
                _TCNBlock(features, 4, dropout),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
        self.head = (
            nn.Linear(features, 1)
            if architecture == "eegnet" or architecture in LITERATURE_ARCHITECTURES
            else nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1))
        )

    def forward(self, x, lengths):
        batch, windows = x.shape[:2]
        valid = torch.arange(windows, device=x.device)[None, :] < lengths.to(x.device)[:, None]
        window_values = x[valid]
        if self.architecture == "eegnet":
            window_values = window_values.unsqueeze(1)
        embeddings = self.encoder(window_values)
        owners = torch.arange(batch, device=x.device)[:, None].expand(batch, windows)[valid]
        pooled = embeddings.new_zeros((batch, embeddings.shape[-1]))
        pooled.index_add_(0, owners, embeddings)
        pooled = pooled / lengths.to(x.device, dtype=pooled.dtype)[:, None]
        return self.head(pooled).squeeze(-1)


def _device(settings):
    if settings["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(settings["device"])


def _batch(sequences, indices, device):
    values = [torch.as_tensor(sequences[index], dtype=torch.float32) for index in indices]
    lengths = torch.tensor([len(value) for value in values], dtype=torch.long)
    return pad_sequence(values, batch_first=True).to(device), lengths


def predict(model, sequences, settings):
    model.eval()
    output = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(sequences), int(settings["batch_size"])):
            indices = range(start, min(start + int(settings["batch_size"]), len(sequences)))
            x, lengths = _batch(sequences, indices, device)
            output.extend(torch.sigmoid(model(x, lengths)).cpu().numpy())
    return np.asarray(output)


def fit_network(architecture, sequences, y, settings, width, seed, validation=None, epochs=None):
    seed_everything(seed)
    device = _device(settings)
    if architecture == "eegnet":
        width = 8
    model_dropout = 0.5 if architecture == "eegnet" else settings["dropout"]
    model = RawEEGNetwork(architecture, sequences[0].shape[1], sequences[0].shape[2], width, model_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    y = np.asarray(y, dtype=int)
    if set(y) != {0, 1}:
        raise ValueError("Training fold needs both classes")
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    rng = np.random.default_rng(seed)
    best_auc, best_epoch, best_state, history = -np.inf, 1, None, []
    for epoch in range(1, int(epochs or settings["max_epochs"]) + 1):
        model.train()
        total = 0.0
        order = rng.permutation(len(y))
        for start in range(0, len(y), int(settings["batch_size"])):
            indices = order[start : start + int(settings["batch_size"])]
            x, lengths = _batch(sequences, indices, device)
            truth = torch.as_tensor(y[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = criterion(model(x, lengths), truth)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite raw-network loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _constrain_reference_model(model)
            total += loss.item() * len(indices)
        row = {"epoch": epoch, "train_loss": total / len(y)}
        if validation is not None:
            val_x, val_y = validation
            auc = float(roc_auc_score(val_y, predict(model, val_x, settings)))
            row["validation_auc"] = auc
            if auc > best_auc + 1e-6:
                best_auc, best_epoch, best_state = auc, epoch, copy.deepcopy(model.state_dict())
            history.append(row)
            if epoch - best_epoch >= int(settings["patience"]):
                break
        else:
            history.append(row)
            best_epoch = epoch
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, history


def _constrain_reference_model(model):
    """Apply the reference max-norm constraints after each optimizer step."""
    if model.architecture not in {"eegnet", "shallow_convnet", "deep_convnet"}:
        return
    convolutions = [module for module in model.encoder.modules() if isinstance(module, nn.Conv2d)]
    with torch.no_grad():
        if model.architecture == "eegnet":
            spatial = convolutions[1]
            weights = spatial.weight
            norms = weights.flatten(1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            spatial.weight.copy_((weights.flatten(1) * (1.0 / norms).clamp(max=1.0)).view_as(weights))
            head = model.head
            norms = head.weight.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            head.weight.mul_((0.25 / norms).clamp(max=1.0))
        else:
            if model.architecture == "deep_convnet":
                for module in convolutions:
                    weights = module.weight
                    norms = weights.flatten(1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                    module.weight.copy_((weights.flatten(1) * (2.0 / norms).clamp(max=1.0)).view_as(weights))
            head = model.head
            norms = head.weight.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            head.weight.mul_((0.5 / norms).clamp(max=1.0))


def tune(architecture, sequences, y, meta, config, seed):
    settings = config["raw_neural"]
    folds = int(config["validation"]["inner_folds"])
    widths = {
        "eegnet": [8],
        "shallow_convnet": [40],
        "deep_convnet": [25],
        "eeg_conformer": [40],
    }.get(architecture, settings["widths"])
    splits = list(
        StratifiedKFold(folds, shuffle=True, random_state=seed).split(
            y, composite_strata(y, meta.acquisition, folds)
        )
    )
    candidates, traces = [], []
    for width in widths:
        oof, epoch_counts = np.full(len(y), np.nan), []
        for fold, (train, valid) in enumerate(splits):
            scaler = RawChannelScaler().fit([sequences[index] for index in train])
            train_x = scaler.transform([sequences[index] for index in train])
            val_x = scaler.transform([sequences[index] for index in valid])
            model, epoch, history = fit_network(
                architecture, train_x, y[train], settings, int(width), seed + fold, (val_x, y[valid])
            )
            oof[valid] = predict(model, val_x, settings)
            epoch_counts.append(epoch)
            traces.extend({"width": width, "inner_fold": fold, **row} for row in history)
        candidates.append(
            {
                "width": int(width),
                "epochs": max(1, int(np.median(epoch_counts))),
                "auc": float(roc_auc_score(y, oof)),
                "scores": oof,
            }
        )
    return max(candidates, key=lambda item: (item["auc"], -item["width"])), traces


def _directory(paths, config, architecture):
    if architecture not in RAW_ARCHITECTURES:
        raise ValueError(f"Choose one of {RAW_ARCHITECTURES}")
    name = config["raw_neural"]["run_name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("raw_neural.run_name must be one directory name")
    return paths.results / "raw_neural" / name / architecture


def _save_lock(path, model, scaler, schema, metadata):
    torch.save(
        {
            "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
            "mean": torch.tensor(scaler.mean),
            "scale": torch.tensor(scaler.scale),
            "schema": schema,
            **metadata,
        },
        path,
    )


def _load_lock(path, config):
    lock = torch.load(path, map_location="cpu", weights_only=True)
    if lock["config_hash"] != config_hash(config):
        raise ValueError("Locked model configuration differs")
    settings, schema = config["raw_neural"], lock["schema"]
    model = RawEEGNetwork(
        lock["architecture"], len(schema["channels"]), schema["samples_per_window"], lock["width"],
        0.5 if lock["architecture"] == "eegnet" else settings["dropout"]
    )
    model.load_state_dict(lock["state_dict"])
    model.to(_device(settings))
    scaler = RawChannelScaler()
    scaler.mean, scaler.scale = lock["mean"].numpy(), lock["scale"].numpy()
    return lock, model, scaler


def run_raw_neural(config, paths, architecture):
    """Repeated nested development-cohort CV with resumable outer folds."""
    directory = _directory(paths, config, architecture)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "config.json"
    if snapshot.exists() and config_hash(json.loads(snapshot.read_text())) != config_hash(config):
        raise ValueError("Run exists with other settings: choose a new raw_neural.run_name")
    if (directory / "development_complete.json").exists():
        return pd.read_csv(directory / "summary.csv")
    _json(snapshot, config)
    sequences, meta, schema = load_raw_sequences(config, paths, "development")
    y = meta.label.to_numpy(dtype=int)
    digest = hashlib.sha256(json.dumps(schema, sort_keys=True).encode())
    digest.update(meta[["participant_id", "label", "acquisition"]].to_json().encode())
    for x in sequences:
        digest.update(str(x.shape).encode())
        digest.update(hashlib.sha256(x.tobytes()).digest())
    fingerprint = digest.hexdigest()
    input_file = directory / "inputs.json"
    if input_file.exists() and json.loads(input_file.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
        raise ValueError("Development inputs changed: choose a new raw_neural.run_name")
    _json(input_file, {"fingerprint": fingerprint, "schema": schema})

    settings, validation = config["raw_neural"], config["validation"]
    seed = int(config["project"]["seed"])
    splits = repeated_subject_splits(y, meta.acquisition, validation["outer_folds"], validation["outer_repeats"], seed)
    predictions, metrics = [], []
    for repeat, fold, train, valid in splits:
        prefix = directory / f"repeat_{repeat}_fold_{fold}"
        done = prefix.with_suffix(".npz")
        print(f"raw-{architecture}: repeat {repeat + 1}/{validation['outer_repeats']}, fold {fold + 1}/{validation['outer_folds']}", flush=True)
        if not done.exists():
            train_x, val_x = [sequences[index] for index in train], [sequences[index] for index in valid]
            fold_seed = seed + repeat * 100 + fold
            best, traces = tune(architecture, train_x, y[train], meta.iloc[train], config, fold_seed)
            scaler = RawChannelScaler().fit(train_x)
            model, _, history = fit_network(
                architecture, scaler.transform(train_x), y[train], settings, best["width"], fold_seed, epochs=best["epochs"]
            )
            scores = predict(model, scaler.transform(val_x), settings)
            threshold = select_threshold(y[train], best["scores"])
            _save_lock(
                prefix.with_suffix(".pt"), model, scaler, schema,
                {"architecture": architecture, "width": best["width"], "epochs": best["epochs"], "threshold": threshold,
                 "config_hash": config_hash(config), "train_ids": meta.iloc[train].participant_id.tolist()},
            )
            pd.DataFrame(traces).to_csv(prefix.with_suffix(".inner.csv"), index=False)
            pd.DataFrame(history).to_csv(prefix.with_suffix(".history.csv"), index=False)
            np.savez_compressed(done, scores=scores, threshold=threshold, indices=valid)
        with np.load(done) as saved:
            if not np.array_equal(saved["indices"], valid):
                raise ValueError("Saved fold participants differ")
            scores, threshold = saved["scores"], float(saved["threshold"])
        fold_result = {
            "model": f"raw_{architecture}",
            "repeat": repeat,
            "fold": fold,
            **classification_metrics(y[valid], scores, threshold),
        }
        metrics.append(fold_result)
        pd.DataFrame(metrics).to_csv(directory / "fold_metrics.csv", index=False)
        print(
            f"raw-{architecture}: completed repeat {repeat + 1}/{validation['outer_repeats']}, "
            f"fold {fold + 1}/{validation['outer_folds']} | "
            f"n={len(valid)} | accuracy={fold_result['accuracy']:.3f} | "
            f"AUC={fold_result['roc_auc']:.3f} | "
            f"balanced_accuracy={fold_result['balanced_accuracy']:.3f} | "
            f"sensitivity={fold_result['sensitivity']:.3f} | "
            f"specificity={fold_result['specificity']:.3f} | "
            f"precision={fold_result['precision']:.3f} | F1={fold_result['f1']:.3f} | "
            f"threshold={threshold:.4f}",
            flush=True,
        )
        predictions.extend(
            {"model": f"raw_{architecture}", "participant_id": meta.iloc[index].participant_id, "label": int(y[index]),
             "score": float(score), "fold_threshold": threshold, "repeat": repeat, "fold": fold}
            for index, score in zip(valid, scores)
        )

    predictions = pd.DataFrame(predictions)
    predictions.to_parquet(directory / "oof_predictions.parquet", index=False)
    samples = bootstrap_oof_predictions(predictions, validation["bootstrap_resamples"], seed)
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(directory / "internal_intervals.csv")
    pd.DataFrame(metrics).to_csv(directory / "fold_metrics.csv", index=False)
    aggregate = predictions.groupby(["participant_id", "label"], as_index=False).score.mean().set_index("participant_id").loc[meta.participant_id].reset_index()
    threshold = select_threshold(aggregate.label, aggregate.score)
    votes = predictions.assign(vote=predictions.score >= predictions.fold_threshold).groupby("participant_id").vote.mean().loc[meta.participant_id].to_numpy()
    summary = classification_metrics(y, aggregate.score, threshold)
    vote_metrics = classification_metrics(y, votes, 0.5)
    for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "tn", "fp", "fn", "tp"):
        summary[key] = vote_metrics[key]
    summary.update(model=f"raw_{architecture}", input="artifact_cleaned_eeg", unit_of_analysis="participant")
    pd.DataFrame([summary]).to_csv(directory / "summary.csv", index=False)
    aggregate.to_parquet(directory / "participant_oof.parquet", index=False)

    best, traces = tune(architecture, sequences, y, meta, config, seed)
    scaler = RawChannelScaler().fit(sequences)
    model, _, history = fit_network(
        architecture, scaler.transform(sequences), y, settings, best["width"], seed, epochs=best["epochs"]
    )
    _save_lock(
        directory / "locked.pt", model, scaler, schema,
        {"architecture": architecture, "width": best["width"], "epochs": best["epochs"], "threshold": threshold,
         "config_hash": config_hash(config), "train_ids": meta.participant_id.tolist(), "input_fingerprint": fingerprint},
    )
    pd.DataFrame(history).to_csv(directory / "final_history.csv", index=False)
    pd.DataFrame(traces).to_csv(directory / "final_tuning.csv", index=False)
    _json(directory / "development_complete.json", {"config_hash": config_hash(config), "torch_version": str(torch.__version__)})
    return pd.DataFrame([summary])


def evaluate_raw_neural_external(config, paths, architecture):
    """Evaluate one frozen direct-waveform model once on cohort 2."""
    directory = _directory(paths, config, architecture)
    if not (directory / "development_complete.json").exists():
        raise RuntimeError("Complete development CV and lock the raw model first")
    lock, model, scaler = _load_lock(directory / "locked.pt", config)
    output = directory / "external"
    output.mkdir(exist_ok=True)
    if (output / "complete.json").exists():
        return pd.read_csv(output / "metrics.csv")
    sequences, meta, schema = load_raw_sequences(config, paths, "external")
    if schema != lock["schema"] or set(meta.participant_id) & set(lock["train_ids"]):
        raise ValueError("External schema mismatch or participant overlap")
    scores = predict(model, scaler.transform(sequences), config["raw_neural"])
    predictions = meta[["participant_id", "label", "acquisition", "age", "sex", "medication_cpz"]].copy()
    predictions["score"] = scores
    predictions["prediction"] = (scores >= lock["threshold"]).astype(int)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    y = predictions.label.to_numpy(dtype=int)
    metrics = {"model": f"raw_{architecture}", **classification_metrics(y, scores, lock["threshold"])}
    pd.DataFrame([metrics]).to_csv(output / "metrics.csv", index=False)
    validation, seed = config["validation"], int(config["project"]["seed"])
    draws = stratified_bootstrap_metrics(y, scores, lock["threshold"], validation["bootstrap_resamples"], seed)
    draws.to_parquet(output / "bootstrap_samples.parquet", index=False)
    draws.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(output / "confidence_intervals.csv")
    _json(output / "permutation.json", permutation_auc_test(y, scores, validation["permutation_resamples"], seed))
    _json(output / "complete.json", {"config_hash": config_hash(config), "status": "complete"})
    return pd.DataFrame([metrics])
