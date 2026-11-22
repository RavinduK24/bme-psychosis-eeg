"""Small participant-level GRU, spatial GCN and GCN+GRU prototypes.

Uses ordinary PyTorch: no PyG, connectivity estimation, or graph downloads.
Each example is one complete participant, with variable-length EEG windows.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import config_hash, seed_everything
from .evaluation import (classification_metrics, composite_strata, feature_stability,
                         repeated_subject_splits, select_threshold,
                         stratified_bootstrap_metrics, permutation_auc_test, bootstrap_oof_predictions)
from .explain import bootstrap_stability, foldwise_stability
from .graph import electrode_graph

ARCHITECTURES = ("gru", "gnn", "gnn_gru", "deepset")


def _json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)), encoding="utf-8")


def load_sequences(config, paths, role):
    """Read only the requested cohort and resolve artifact paths across machines."""
    from .train import _require_processed_coverage
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, [role])
    cohort = config["datasets"][role]["openneuro_id"]
    meta = table.loc[(table.cohort == cohort) & table.qc_pass.astype(bool)].reset_index(drop=True)
    if meta.participant_id.duplicated().any() or set(meta.label) != {0, 1}:
        raise ValueError("Need unique participants and both classes after QC")
    sequences, schema, source_hashes = [], None, []
    feature_set = config["neural"]["feature_set"]
    if feature_set not in ("proposal", "relative", "proposal_log_absolute", "log_absolute"):
        raise ValueError("Unknown neural feature_set")
    for row in meta.itertuples():
        path = paths.processed / "subjects" / cohort / f"{row.participant_id}.npz"
        if not path.is_file():
            path = Path(row.artifact_path)
        with np.load(path, allow_pickle=False) as data:
            if not bool(data["qc_pass"].item()):
                raise ValueError(f"QC table/artifact mismatch: {row.participant_id}")
            channels = data["channels"].tolist()
            absolute = "absolute" in feature_set
            names = [f"{band}__{'logabs' if absolute else 'rel'}" for band in data["bands"]]
            parts = [data["x_log_absolute" if absolute else "x_relative"]]
            if feature_set.startswith("proposal"):
                for key, name_key, suffix in (("x_entropy", "entropy_names", "entropy"), ("x_statistical", "statistical_names", "stat")):
                    parts.append(data[key])
                    names.extend(f"{name}__{suffix}" for name in data[name_key])
            current = {"channels": channels, "node_features": names}
            if schema is not None and current != schema:
                raise ValueError("Subject channel/feature order differs")
            schema = current
            x = np.concatenate(parts, axis=-1).astype(np.float32)
            indices = data["valid_window_indices"]
            if len(indices) != len(x) or np.any(np.diff(indices) <= 0):
                raise ValueError("Windows must be in original chronological order")
            if x.ndim != 3 or len(x) == 0 or not np.isfinite(x).all():
                raise ValueError(f"Invalid tensor: {row.participant_id}")
            # Optional deterministic runtime cap; no random crops or label-based selection.
            cap = config["neural"].get("max_windows")
            if cap is not None and len(x) > int(cap):
                if int(cap) < 1:
                    raise ValueError("max_windows must be positive or null")
                x = x[np.linspace(0, len(x) - 1, int(cap), dtype=int)]
            sequences.append(x)
            source_hashes.append(str(data["config_hash"].item()))
    if len(set(source_hashes)) != 1:
        raise ValueError("Mixed preprocessing hashes; finish preprocessing consistently")
    schema["preprocessing_hash"] = source_hashes[0]
    return sequences, meta, schema


class SequenceScaler:
    """Equal-participant moments; fit only on the training participants."""
    def fit(self, sequences):
        self.mean = np.mean([x.astype(np.float64).mean(axis=0) for x in sequences], axis=0)
        second = np.mean([(x.astype(np.float64) ** 2).mean(axis=0) for x in sequences], axis=0)
        self.scale = np.sqrt(np.maximum(second - self.mean ** 2, 0))
        self.scale[self.scale < 1e-8] = 1
        return self

    def transform(self, sequences):
        return [((x - self.mean) / self.scale).astype(np.float32) for x in sequences]


class EEGNetwork(nn.Module):
    def __init__(self, architecture, channels, features, hidden, dropout, adjacency):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {architecture}")
        self.architecture = architecture
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout)
        if architecture == "deepset":
            self.set_encoder = nn.Sequential(
                nn.Linear(channels * features, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
        elif architecture != "gru":
            self.gcn1 = nn.Linear(features, hidden)
            self.gcn2 = nn.Linear(hidden, hidden)
        if architecture not in ("gnn", "deepset"):
            self.gru = nn.GRU(channels * features if architecture == "gru" else hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def graph_encode(self, x):
        x = torch.relu(self.gcn1(torch.matmul(self.adjacency, x)))
        x = self.dropout(x)
        return torch.relu(self.gcn2(torch.matmul(self.adjacency, x))).mean(dim=-2)

    def forward(self, x, lengths):
        if self.architecture == "deepset":
            mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
            encoded_windows = self.set_encoder(x.flatten(2))
            encoded = (encoded_windows * mask[:, :, None]).sum(dim=1) / lengths.to(x.device)[:, None]
        elif self.architecture == "gnn":
            mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
            x = (x * mask[:, :, None, None]).sum(dim=1) / lengths.to(x.device)[:, None, None]
            encoded = self.graph_encode(x)
        else:
            temporal = x.flatten(2) if self.architecture == "gru" else self.graph_encode(x)
            packed = pack_padded_sequence(temporal, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.gru(packed)
            encoded = hidden[-1]
        return self.head(self.dropout(encoded)).squeeze(-1)


def _batch(sequences, indices, device):
    values = [torch.as_tensor(sequences[i], dtype=torch.float32) for i in indices]
    return pad_sequence(values, batch_first=True).to(device), torch.tensor([len(x) for x in values])


def _device(settings):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if settings["device"] == "auto" else torch.device(settings["device"])


def predict(model, sequences, settings):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(sequences), int(settings["batch_size"])):
            x, lengths = _batch(sequences, range(start, min(start + int(settings["batch_size"]), len(sequences))), next(model.parameters()).device)
            scores.extend(torch.sigmoid(model(x, lengths)).cpu().numpy())
    return np.asarray(scores)


def fit_network(architecture, sequences, y, adjacency, settings, hidden, seed, validation=None, epochs=None):
    """Early stopping only on an inner validation fold; outer refits use fixed epochs."""
    seed_everything(seed)
    device = _device(settings)
    model = EEGNetwork(architecture, *sequences[0].shape[1:], hidden, settings["dropout"], adjacency).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    y = np.asarray(y, dtype=int)
    if set(y) != {0, 1}:
        raise ValueError("Training fold needs both classes")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y == 0).sum() / (y == 1).sum()), device=device))
    rng = np.random.default_rng(seed)
    best_auc, best_epoch, best_state, history = -np.inf, 1, None, []
    for epoch in range(1, int(epochs or settings["max_epochs"]) + 1):
        model.train()
        total_loss = 0.
        order = rng.permutation(len(y))
        for start in range(0, len(y), int(settings["batch_size"])):
            indices = order[start:start + int(settings["batch_size"])]
            x, lengths = _batch(sequences, indices, device)
            truth = torch.as_tensor(y[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = criterion(model(x, lengths), truth)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        row = {"epoch": epoch, "train_loss": total_loss / len(y)}
        if validation is not None:
            val_x, val_y = validation
            auc = roc_auc_score(val_y, predict(model, val_x, settings))
            row["validation_auc"] = auc
            if auc > best_auc + 1e-6:
                best_auc, best_epoch = auc, epoch
                best_state = copy.deepcopy(model.state_dict())
            history.append(row)
            if epoch - best_epoch >= int(settings["patience"]):
                break
        else:
            history.append(row)
            best_epoch = epoch
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, history


def tune(architecture, sequences, y, meta, adjacency, config, seed):
    settings = config["neural"]
    folds = int(config["validation"]["inner_folds"])
    if np.bincount(y, minlength=2).min() < folds:
        raise ValueError("Too few participants per class for inner CV")
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, composite_strata(y, meta.acquisition, folds)))
    candidates, traces = [], []
    for hidden in settings["hidden_sizes"]:
        oof, epoch_counts = np.full(len(y), np.nan), []
        for fold, (train, valid) in enumerate(splits):
            scaler = SequenceScaler().fit([sequences[i] for i in train])
            train_x = scaler.transform([sequences[i] for i in train])
            val_x = scaler.transform([sequences[i] for i in valid])
            model, epoch, history = fit_network(architecture, train_x, y[train], adjacency, settings, int(hidden), seed + fold, (val_x, y[valid]))
            oof[valid] = predict(model, val_x, settings)
            epoch_counts.append(epoch)
            traces.extend({"hidden": hidden, "inner_fold": fold, **row} for row in history)
        candidates.append({"hidden": int(hidden), "epochs": max(1, int(np.median(epoch_counts))), "auc": float(roc_auc_score(y, oof)), "scores": oof})
    best = max(candidates, key=lambda c: (c["auc"], -c["hidden"]))
    return best, traces


def integrated_gradients(model, sequences, steps=16):
    """Signed logit attributions, summed over time; zero = training mean.

    These are integrated gradients, not SHAP values. CPU avoids cuDNN GRU
    eval-backward restrictions and keeps the small explanation runs portable.
    """
    model = copy.deepcopy(model).cpu().eval()
    outputs = []
    for sequence in sequences:
        x = torch.tensor(sequence[None], dtype=torch.float32)
        lengths = torch.tensor([len(sequence)])
        gradient = torch.zeros_like(x)
        for alpha in (np.arange(int(steps)) + .5) / int(steps):
            interpolated = (x * float(alpha)).requires_grad_(True)
            gradient += torch.autograd.grad(model(interpolated, lengths).sum(), interpolated)[0]
        outputs.append((x * gradient / int(steps)).sum(dim=1).squeeze(0).detach().numpy().reshape(-1))
    return np.stack(outputs)


def _save_lock(path, model, scaler, schema, metadata):
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "mean": torch.tensor(scaler.mean), "scale": torch.tensor(scaler.scale),
                "schema": schema, **metadata}, path)


def _load_lock(path, config):
    lock = torch.load(path, map_location="cpu", weights_only=True)
    if lock["config_hash"] != config_hash(config):
        raise ValueError("Locked model configuration differs; use its saved config snapshot")
    schema, settings = lock["schema"], config["neural"]
    model = EEGNetwork(lock["architecture"], len(schema["channels"]), len(schema["node_features"]), lock["hidden"], settings["dropout"], lock["state_dict"]["adjacency"])
    model.load_state_dict(lock["state_dict"])
    model.to(_device(settings))
    scaler = SequenceScaler()
    scaler.mean, scaler.scale = lock["mean"].numpy(), lock["scale"].numpy()
    return lock, model, scaler


def _directory(paths, config, architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Choose one of {ARCHITECTURES}")
    name = config["neural"]["run_name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("run_name must be one directory name")
    return paths.results / "neural" / name / architecture


def _importance(directory, values, schema, prefix):
    names = [f"{channel}__{feature}" for channel in schema["channels"] for feature in schema["node_features"]]
    importance = pd.Series(np.abs(values).mean(axis=0), index=names, name="mean_abs_integrated_gradient")
    importance.sort_values(ascending=False).to_csv(directory / f"{prefix}_importance.csv")
    # Existing SHAP plot helper has a SHAP title; use a correctly labelled IG figure here.
    import matplotlib.pyplot as plt
    import seaborn as sns
    matrix = pd.DataFrame(np.abs(values).mean(axis=0).reshape(len(schema["channels"]), -1), index=schema["channels"], columns=schema["node_features"])
    fig, ax = plt.subplots(figsize=(10, max(4, .18 * len(matrix))))
    sns.heatmap(matrix, ax=ax, cmap="mako")
    ax.set_title("Mean absolute integrated gradients (logit)")
    fig.tight_layout()
    fig.savefig(directory / f"{prefix}_importance.png", dpi=150)
    plt.close(fig)


def run_neural(config, paths, architecture, explain=True):
    """Repeated nested CV; resume completed folds and lock a development-only model."""
    directory = _directory(paths, config, architecture)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "config.json"
    if snapshot.exists() and config_hash(json.loads(snapshot.read_text())) != config_hash(config):
        raise ValueError("Run exists with other settings: choose a new neural.run_name")
    if (directory / "development_complete.json").exists():
        return pd.read_csv(directory / "summary.csv")
    _json(snapshot, config)
    sequences, meta, schema = load_sequences(config, paths, "development")
    y = meta.label.to_numpy(dtype=int)
    # Fingerprint inputs prevents accidental reuse after changing features or participants.
    digest = hashlib.sha256()
    digest.update(json.dumps(schema, sort_keys=True).encode())
    digest.update(meta[["participant_id", "label", "acquisition"]].to_json().encode())
    for x in sequences:
        digest.update(str(x.shape).encode()); digest.update(x.tobytes())
    fingerprint = digest.hexdigest()
    input_file = directory / "inputs.json"
    if input_file.exists() and json.loads(input_file.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Development inputs changed: choose a new neural.run_name")
    _json(input_file, {"fingerprint": fingerprint, "schema": schema})
    settings, validation = config["neural"], config["validation"]
    adjacency = electrode_graph(schema["channels"], config["preprocessing"]["montage"], settings["graph_neighbors"], settings["graph"])
    np.save(directory / "adjacency.npy", adjacency)
    seed = int(config["project"]["seed"])
    splits = repeated_subject_splits(y, meta.acquisition, validation["outer_folds"], validation["outer_repeats"], seed)
    predictions, metrics, explanations, explanation_indices = [], [], [], []
    for repeat, fold, train, valid in splits:
        prefix = directory / f"repeat_{repeat}_fold_{fold}"
        done = prefix.with_suffix(".npz")
        print(f"{architecture}: repeat {repeat + 1}/{validation['outer_repeats']}, fold {fold + 1}/{validation['outer_folds']}", flush=True)
        if not done.exists():
            train_x, val_x = [sequences[i] for i in train], [sequences[i] for i in valid]
            fold_seed = seed + repeat * 100 + fold
            best, traces = tune(architecture, train_x, y[train], meta.iloc[train], adjacency, config, fold_seed)
            scaler = SequenceScaler().fit(train_x)
            model, _, history = fit_network(architecture, scaler.transform(train_x), y[train], adjacency, settings, best["hidden"], fold_seed, epochs=best["epochs"])
            transformed = scaler.transform(val_x)
            scores = predict(model, transformed, settings)
            threshold = select_threshold(y[train], best["scores"])
            attrs = integrated_gradients(model, transformed, settings["attribution_steps"]) if explain else np.empty((len(valid), 0))
            _save_lock(prefix.with_suffix(".pt"), model, scaler, schema, {"architecture": architecture, "hidden": best["hidden"], "epochs": best["epochs"], "threshold": threshold, "config_hash": config_hash(config), "train_ids": meta.iloc[train].participant_id.tolist()})
            pd.DataFrame(traces).to_csv(prefix.with_suffix(".inner.csv"), index=False)
            pd.DataFrame(history).to_csv(prefix.with_suffix(".history.csv"), index=False)
            np.savez_compressed(done, scores=scores, threshold=threshold, attributes=attrs, indices=valid)
        with np.load(done) as saved:
            if not np.array_equal(saved["indices"], valid):
                raise ValueError("Saved fold participants differ")
            scores, threshold, attrs = saved["scores"], float(saved["threshold"]), saved["attributes"]
        fold_result = {
            "model": architecture,
            "repeat": repeat,
            "fold": fold,
            **classification_metrics(y[valid], scores, threshold),
        }
        metrics.append(fold_result)
        pd.DataFrame(metrics).to_csv(directory / "fold_metrics.csv", index=False)
        print(
            f"{architecture}: completed repeat {repeat + 1}/{validation['outer_repeats']}, "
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
        predictions.extend({"model": architecture, "participant_id": meta.iloc[i].participant_id, "label": int(y[i]), "score": float(score), "fold_threshold": threshold, "repeat": repeat, "fold": fold} for i, score in zip(valid, scores))
        if attrs.shape[1]:
            explanations.append(attrs)
            explanation_indices.extend({"row_index": int(i), "repeat": repeat, "fold": fold} for i in valid)
    predictions = pd.DataFrame(predictions)
    predictions.to_parquet(directory / "oof_predictions.parquet", index=False)
    samples = bootstrap_oof_predictions(predictions, validation["bootstrap_resamples"], seed)
    samples.to_parquet(directory / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([.025, .975]).T.to_csv(directory / "internal_intervals.csv")
    pd.DataFrame(metrics).to_csv(directory / "fold_metrics.csv", index=False)
    aggregate = predictions.groupby(["participant_id", "label"], as_index=False).score.mean().set_index("participant_id").loc[meta.participant_id].reset_index()
    threshold = select_threshold(aggregate.label, aggregate.score)
    # Threshold-free AUC is primary. Report threshold metrics from held-out fold votes.
    votes = predictions.assign(vote=predictions.score >= predictions.fold_threshold).groupby("participant_id").vote.mean().loc[meta.participant_id].to_numpy()
    summary = classification_metrics(y, aggregate.score, threshold)
    vote_metrics = classification_metrics(y, votes, .5)
    for key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "tn", "fp", "fn", "tp"):
        summary[key] = vote_metrics[key]
    summary.update(model=architecture, threshold_source="development_OOF_for_external; internal_decisions_use_fold_votes")
    pd.DataFrame([summary]).to_csv(directory / "summary.csv", index=False)
    aggregate.to_parquet(directory / "participant_oof.parquet", index=False)
    if explanations:
        attributes = np.concatenate(explanations)
        indices = pd.DataFrame(explanation_indices)
        foldwise_stability(attributes, indices, validation["top_k"]).to_csv(directory / "fold_stability.csv", index=False)
        averaged = np.stack([attributes[indices.row_index.to_numpy() == i].mean(axis=0) for i in range(len(meta))])
        np.savez_compressed(directory / "oof_attributions.npz", values=averaged, participant_ids=meta.participant_id.to_numpy(dtype=str))
        _importance(directory, averaged, schema, "oof")
    best, traces = tune(architecture, sequences, y, meta, adjacency, config, seed)
    scaler = SequenceScaler().fit(sequences)
    model, _, history = fit_network(architecture, scaler.transform(sequences), y, adjacency, settings, best["hidden"], seed, epochs=best["epochs"])
    _save_lock(directory / "locked.pt", model, scaler, schema, {"architecture": architecture, "hidden": best["hidden"], "epochs": best["epochs"], "threshold": threshold, "config_hash": config_hash(config), "train_ids": meta.participant_id.tolist(), "input_fingerprint": fingerprint})
    pd.DataFrame(history).to_csv(directory / "final_history.csv", index=False)
    pd.DataFrame(traces).to_csv(directory / "final_tuning.csv", index=False)
    _json(directory / "development_complete.json", {"config_hash": config_hash(config), "torch_version": str(torch.__version__), "explanations": bool(explanations)})
    return pd.DataFrame([summary])


def evaluate_neural_external(config, paths, architecture):
    """Evaluate frozen model once; return existing saved results on rerun."""
    directory = _directory(paths, config, architecture)
    if not (directory / "development_complete.json").exists() or not (directory / "locked.pt").exists():
        raise RuntimeError("Complete development CV and lock the model first")
    lock, model, scaler = _load_lock(directory / "locked.pt", config)
    output = directory / "external"
    output.mkdir(exist_ok=True)
    if (output / "complete.json").exists():
        return pd.read_csv(output / "metrics.csv")
    # Cache scores immediately: retrying plots/statistics never re-evaluates the network.
    predictions_file = output / "predictions.parquet"
    if predictions_file.exists():
        predictions = pd.read_parquet(predictions_file)
    else:
        sequences, meta, schema = load_sequences(config, paths, "external")
        if schema != lock["schema"] or set(meta.participant_id) & set(lock["train_ids"]):
            raise ValueError("External schema mismatch or participant overlap")
        transformed = scaler.transform(sequences)
        scores = predict(model, transformed, config["neural"])
        predictions = meta[["participant_id", "label", "acquisition", "age", "sex", "medication_cpz"]].copy()
        predictions["score"] = scores
        predictions["prediction"] = (scores >= lock["threshold"]).astype(int)
        predictions.to_parquet(predictions_file, index=False)
    y, scores = predictions.label.to_numpy(), predictions.score.to_numpy()
    metrics = {"model": architecture, **classification_metrics(y, scores, lock["threshold"])}
    pd.DataFrame([metrics]).to_csv(output / "metrics.csv", index=False)
    validation, seed = config["validation"], int(config["project"]["seed"])
    draws = stratified_bootstrap_metrics(y, scores, lock["threshold"], validation["bootstrap_resamples"], seed)
    draws.to_parquet(output / "bootstrap_samples.parquet", index=False)
    draws.drop(columns="bootstrap_draw").quantile([.025, .975]).T.rename(columns={.025: "lower", .975: "upper"}).to_csv(output / "confidence_intervals.csv")
    _json(output / "permutation.json", permutation_auc_test(y, scores, validation["permutation_resamples"], seed))
    if (directory / "oof_attributions.npz").exists():
        sequences, meta, schema = load_sequences(config, paths, "external")
        if schema != lock["schema"] or meta.participant_id.tolist() != predictions.participant_id.tolist():
            raise ValueError("External attribution inputs differ from saved predictions")
        values = integrated_gradients(model, scaler.transform(sequences), config["neural"]["attribution_steps"])
        np.savez_compressed(output / "attributions.npz", values=values, participant_ids=meta.participant_id.to_numpy(dtype=str))
        _importance(output, values, schema, "external")
        with np.load(directory / "oof_attributions.npz") as data:
            internal = data["values"]
        _json(output / "transfer_stability.json", feature_stability(np.abs(internal).mean(0), np.abs(values).mean(0), validation["top_k"]))
        stability = bootstrap_stability(internal, values, validation["top_k"], validation["bootstrap_resamples"], seed)
        stability.to_csv(output / "stability_bootstrap.csv", index=False)
        stability.quantile([.025, .975]).T.to_csv(output / "stability_intervals.csv")
    _json(output / "complete.json", {"config_hash": config_hash(config), "status": "complete"})
    return pd.DataFrame([metrics])


def evaluate_neural_training(config, paths, architecture):
    """Score the final full-development refit on its own training participants."""
    directory = _directory(paths, config, architecture)
    if not (directory / "development_complete.json").exists() or not (directory / "locked.pt").exists():
        raise RuntimeError("Complete development CV and lock the model first")
    lock, model, scaler = _load_lock(directory / "locked.pt", config)
    sequences, meta, schema = load_sequences(config, paths, "development")
    if schema != lock["schema"] or meta.participant_id.tolist() != lock["train_ids"]:
        raise ValueError("Training inputs differ from the participants used for the locked model")
    scores = predict(model, scaler.transform(sequences), config["neural"])
    predictions = meta[["participant_id", "label"]].copy()
    predictions["score"] = scores
    predictions["prediction"] = (scores >= lock["threshold"]).astype(int)
    predictions.to_parquet(directory / "training_predictions.parquet", index=False)
    metrics = {
        "model": architecture,
        "evaluation": "in_sample_training_diagnostic",
        **classification_metrics(meta.label.to_numpy(), scores, lock["threshold"]),
    }
    result = pd.DataFrame([metrics])
    result.to_csv(directory / "training_metrics.csv", index=False)
    return result
