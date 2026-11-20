"""Run the pre-locked resting-EEG recipe.

The Riemannian logistic regression is the only model that may be scored on
Cohort 2, and only after the Cohort 1 rule passes. The nine-feature model stays
on Cohort 1. Dose prediction and the cohort check do not change that rule.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ProjectPaths, config_hash, load_config
from src.evaluation import repeated_subject_splits
from src.features import CONNECTIVITY_REGIONS, _channel_region

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "results" / "v6" / "locked_recipe"
SEED = 2026
N_REPEATS = 5
N_FOLDS = 4
PERMUTATIONS = 2000
BOOTSTRAPS = 2000
EXTERNAL_PERMUTATIONS = 10000
RIDGE_ALPHA = 10.0
BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0))
SAMPLE_RATE = 250.0
EXPECTED_SAMPLES = 1250


def _json_ready(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_ready), encoding="utf-8")


def spd_apply(values: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j,...kj->...ik", vectors, values, vectors, optimize=True)


def logm_spd(matrices: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrices)
    # Only the logarithm needs a positive floor. Negative values are valid inputs to the exponential.
    return spd_apply(np.log(np.maximum(values, 1e-12)), vectors)


def expm_spd(matrices: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrices)
    return spd_apply(np.exp(values), vectors)


def require_matrix_exponential_round_trip() -> None:
    sample = np.diag([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    restored = expm_spd(logm_spd(sample))
    if not np.allclose(restored, sample, atol=1e-8):
        raise RuntimeError("Matrix exponential does not invert the matrix logarithm")


def region_index(channels: list[str]) -> dict[str, np.ndarray]:
    mapping = {region: [] for region in CONNECTIVITY_REGIONS}
    unassigned = []
    for index, channel in enumerate(channels):
        region = _channel_region(channel)
        if region is None:
            unassigned.append(channel)
        else:
            mapping[region].append(index)
    if unassigned != ["M2"]:
        raise RuntimeError(f"Unexpected electrodes outside the six regions: {unassigned}")
    indices = {region: np.asarray(indexes, dtype=int) for region, indexes in mapping.items()}
    if any(len(indexes) == 0 for indexes in indices.values()):
        raise RuntimeError("A connectivity region has no electrodes")
    return indices


def band_masks(frequencies: np.ndarray) -> list[np.ndarray]:
    masks = []
    for name, low, high in BANDS:
        selected = (frequencies >= low) & (frequencies < high)
        if not np.any(selected):
            raise RuntimeError(f"No frequency bins in {name}")
        masks.append(selected)
    return masks


def subject_representations(path: Path, regions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        if not bool(stored["qc_pass"].item()):
            raise RuntimeError(f"QC artifact is not a pass: {path.name}")
        eeg = stored["x_clean_eeg"].astype(np.float64, copy=False)
        channels = stored["channels"].astype(str).tolist()
    if eeg.ndim != 3 or eeg.shape[1] != 50 or eeg.shape[2] != EXPECTED_SAMPLES:
        raise RuntimeError(f"Unexpected EEG shape {eeg.shape} in {path.name}")
    if not np.isfinite(eeg).all():
        raise RuntimeError(f"Non-finite EEG in {path.name}")
    windows, _, samples = eeg.shape
    frequencies = np.fft.rfftfreq(samples, d=1.0 / SAMPLE_RATE)
    if not np.isclose(frequencies[1], 0.2):
        raise RuntimeError("Frequency grid is not 0.2 Hz")
    hann = np.hanning(samples)
    regional = np.stack([eeg[:, regions[name]].mean(axis=1) for name in CONNECTIVITY_REGIONS], axis=1)
    regional = regional - regional.mean(axis=2, keepdims=True)
    spectra = np.fft.rfft(regional * hann, axis=2)
    covariances = []
    for selected in band_masks(frequencies):
        subset = spectra[:, :, selected]
        covariance = np.einsum("wcf,wdf->wcd", subset, np.conj(subset)).real
        covariance = 0.5 * (covariance + np.transpose(covariance, (0, 2, 1)))
        trace = np.trace(covariance, axis1=1, axis2=2)
        if np.any(trace <= 0):
            raise RuntimeError(f"Non-positive covariance trace in {path.name}")
        covariance = covariance / trace[:, None, None]
        covariance = 0.9 * covariance + 0.1 * (np.eye(6) / 6.0)
        covariances.append(expm_spd(logm_spd(covariance).mean(axis=0)))
    person = np.stack(covariances)
    electrode = eeg - eeg.mean(axis=2, keepdims=True)
    power = np.square(np.abs(np.fft.rfft(electrode * hann, axis=2))).mean(axis=0)
    return {
        "covariance": person,
        "minimum_eigenvalue": np.linalg.eigvalsh(person).min(axis=1),
        "n_windows": np.asarray(windows),
        "power": power,
        "frequencies": frequencies,
        "channels": np.asarray(channels),
    }


def load_cohort(
    table: pd.DataFrame, cohort: str, regions: dict[str, np.ndarray], expected_channels: list[str]
) -> dict[str, np.ndarray | pd.DataFrame]:
    rows = table.loc[(table["cohort"] == cohort) & table["qc_pass"].astype(bool)].sort_values("participant_id")
    rows = rows.reset_index(drop=True)
    covariances, powers, windows, eigenvalues = [], [], [], []
    for row in rows.itertuples(index=False):
        path = ROOT / "outputs" / "processed" / "v6" / "subjects" / cohort / f"{row.participant_id}.npz"
        print(f"reading {cohort} {row.participant_id}", flush=True)
        made = subject_representations(path, regions)
        if made["channels"].tolist() != expected_channels:
            raise RuntimeError(f"Channel order differs for {row.participant_id}")
        covariances.append(made["covariance"])
        powers.append(made["power"])
        windows.append(int(made["n_windows"]))
        eigenvalues.append(made["minimum_eigenvalue"])
        frequencies = made["frequencies"]
        channels = made["channels"].tolist()
    return {
        "table": rows,
        "covariance": np.stack(covariances),
        "power": np.stack(powers),
        "windows": np.asarray(windows),
        "minimum_eigenvalue": np.stack(eigenvalues),
        "frequencies": frequencies,
        "channels": channels,
    }


def tangent_features(covariances: np.ndarray, reference: np.ndarray) -> np.ndarray:
    upper_rows, upper_cols = np.triu_indices(6, k=1)
    pieces = []
    for band in range(4):
        values, vectors = np.linalg.eigh(reference[band])
        inverse_root = (vectors * (1.0 / np.sqrt(np.maximum(values, 1e-12)))) @ vectors.T
        centered = inverse_root @ covariances[:, band] @ inverse_root
        logged = logm_spd(centered)
        diagonal = np.diagonal(logged, axis1=1, axis2=2)
        upper = logged[:, upper_rows, upper_cols] * np.sqrt(2.0)
        pieces.append(np.concatenate([diagonal, upper], axis=1))
    return np.concatenate(pieces, axis=1)


def reference_from(covariances: np.ndarray) -> np.ndarray:
    return expm_spd(logm_spd(covariances).mean(axis=0))


def classifier(c_value: float) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                ),
            ),
        ]
    )


def out_of_fold(covariances: np.ndarray, labels: np.ndarray, acquisition: np.ndarray, c_value: float, seed: int):
    scores = np.full((N_REPEATS, len(labels)), np.nan)
    details = []
    for repeat, fold, train, test in repeated_subject_splits(labels, acquisition, N_FOLDS, N_REPEATS, seed):
        if len(np.unique(labels[train])) < 2:
            raise RuntimeError("A training fold has one class")
        reference = reference_from(covariances[train])
        features = tangent_features(covariances, reference)
        model = classifier(c_value)
        model.fit(features[train], labels[train])
        scores[repeat, test] = model.predict_proba(features[test])[:, 1]
        details.append(
            {
                "repeat": repeat,
                "fold": fold,
                "train": train,
                "test": test,
                "reference": reference,
                "scaler_mean": model.named_steps["scaler"].mean_.copy(),
                "scaler_scale": model.named_steps["scaler"].scale_.copy(),
                "coefficients": model.named_steps["model"].coef_.ravel().copy(),
                "intercept": float(model.named_steps["model"].intercept_[0]),
            }
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("A participant missed an out-of-fold score")
    return scores.mean(axis=0), details


def out_of_fold_matrix(features: np.ndarray, labels: np.ndarray, acquisition: np.ndarray, c_value: float, seed: int):
    scores = np.full((N_REPEATS, len(labels)), np.nan)
    for repeat, fold, train, test in repeated_subject_splits(labels, acquisition, N_FOLDS, N_REPEATS, seed):
        del fold
        model = classifier(c_value)
        model.fit(features[train], labels[train])
        scores[repeat, test] = model.predict_proba(features[test])[:, 1]
    if not np.isfinite(scores).all():
        raise RuntimeError("A participant missed an out-of-fold score")
    return scores.mean(axis=0)


def auc_interval(labels: np.ndarray, scores: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    draws = np.empty(BOOTSTRAPS)
    for draw in range(BOOTSTRAPS):
        chosen = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        draws[draw] = roc_auc_score(labels[chosen], scores[chosen])
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "lower": float(np.quantile(draws, 0.025)),
        "upper": float(np.quantile(draws, 0.975)),
        "draws": draws,
    }


def permutation_p(observed: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))


def shuffle_within_acquisition(labels: np.ndarray, acquisition: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shuffled = labels.copy()
    for level in np.unique(acquisition):
        chosen = np.flatnonzero(acquisition == level)
        shuffled[chosen] = rng.permutation(labels[chosen])
    return shuffled


def stored_progress(destination: Path, n_rows: int) -> tuple[np.ndarray, int]:
    if destination.exists():
        stored = np.load(destination)
        if len(stored) == n_rows:
            return stored, n_rows
        array = np.empty(n_rows)
        array[: len(stored)] = stored
        return array, len(stored)
    return np.empty(n_rows), 0


def covariance_null(covariances: np.ndarray, labels: np.ndarray, acquisition: np.ndarray, observed: float, c_value: float) -> np.ndarray:
    del observed
    destination = OUT / "primary" / "permutation_null_auc.npy"
    null, start = stored_progress(destination, PERMUTATIONS)
    if start == PERMUTATIONS:
        print("reusing completed Riemannian permutation null", flush=True)
        return null
    rng = np.random.default_rng(SEED)
    for index in range(PERMUTATIONS):
        shuffled = shuffle_within_acquisition(labels, acquisition, rng)
        if index < start:
            continue
        if index % 25 == 0:
            print(f"Riemannian permutation {index}/{PERMUTATIONS}", flush=True)
        scores, _ = out_of_fold(covariances, shuffled, acquisition, c_value, SEED)
        null[index] = roc_auc_score(shuffled, scores)
        if index % 25 == 24:
            np.save(destination, null[: index + 1])
    np.save(destination, null)
    print(f"Riemannian permutation {PERMUTATIONS}/{PERMUTATIONS}", flush=True)
    return null


def matrix_null(features: np.ndarray, labels: np.ndarray, acquisition: np.ndarray, c_value: float) -> tuple[float, np.ndarray, np.ndarray]:
    observed_scores = out_of_fold_matrix(features, labels, acquisition, c_value, SEED)
    observed = float(roc_auc_score(labels, observed_scores))
    destination = OUT / "secondary" / "permutation_null_auc.npy"
    rng = np.random.default_rng(SEED)
    null = np.empty(PERMUTATIONS)
    for index in range(PERMUTATIONS):
        if index % 50 == 0:
            print(f"nine-feature permutation {index}/{PERMUTATIONS}", flush=True)
            if index:
                np.save(destination, null[:index])
        shuffled = shuffle_within_acquisition(labels, acquisition, rng)
        scores = out_of_fold_matrix(features, shuffled, acquisition, c_value, SEED)
        null[index] = roc_auc_score(shuffled, scores)
    np.save(destination, null)
    return observed, observed_scores, null


def decision_counts(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predicted = scores >= threshold
    truth = labels.astype(bool)
    tn = int((~predicted & ~truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    tp = int((predicted & truth).sum())
    total = tn + fp + fn + tp
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "accuracy": (tn + tp) / total,
        "correct": tn + tp,
        "total": total,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "threshold": threshold,
    }


def small_features(power: np.ndarray, frequencies: np.ndarray, channels: list[str]) -> tuple[np.ndarray, list[str]]:
    regions = region_index(channels)
    total = (frequencies >= 1.0) & (frequencies < 40.0)
    relative = []
    for _, low, high in BANDS:
        band = (frequencies >= low) & (frequencies < high)
        relative.append(power[:, :, band].sum(axis=2) / power[:, :, total].sum(axis=2))
    relative = np.stack(relative, axis=2)
    global_power = np.log10(relative.mean(axis=1))

    def regional(band_index: int, region: str) -> np.ndarray:
        return np.log10(relative[:, regions[region], band_index].mean(axis=1))

    posterior = np.concatenate([regions["occipital"], regions["parietal"]])
    peak_band = (frequencies >= 7.0) & (frequencies <= 13.0)
    posterior_power = power[:, posterior][:, :, peak_band].mean(axis=1)
    peak = frequencies[peak_band][np.argmax(posterior_power, axis=1)]
    spectrum = power.mean(axis=1)
    kept = (frequencies >= 2.0) & (frequencies <= 30.0) & ~((frequencies >= 7.0) & (frequencies <= 14.0))
    slope = []
    for row in spectrum:
        x = np.log10(frequencies[kept])
        y = np.log10(np.maximum(row[kept], 1e-30))
        slope.append(np.polyfit(x, y, 1)[0])
    exponent = -np.asarray(slope)
    names = [
        "global_delta_log10_relative_power",
        "global_theta_log10_relative_power",
        "global_alpha_log10_relative_power",
        "global_beta_log10_relative_power",
        "occipital_parietal_alpha_peak_hz",
        "aperiodic_exponent",
        "frontal_theta_log10_relative_power",
        "occipital_alpha_log10_relative_power",
        "central_beta_log10_relative_power",
    ]
    values = np.column_stack(
        [
            global_power[:, 0],
            global_power[:, 1],
            global_power[:, 2],
            global_power[:, 3],
            peak,
            exponent,
            regional(1, "frontal"),
            regional(2, "occipital"),
            regional(3, "central"),
        ]
    )
    return values, names


def repeated_kfold(n_rows: int, seed: int):
    from sklearn.model_selection import KFold

    splits = []
    indices = np.arange(n_rows)
    for repeat in range(N_REPEATS):
        folder = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(folder.split(indices)):
            splits.append((repeat, fold, train, test))
    return splits


def _dose_null_values(covariances: np.ndarray, target: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    destination = OUT / "dose_check" / "permutation_null_spearman.npy"
    null = np.empty(PERMUTATIONS)
    for index in range(PERMUTATIONS):
        if index % 50 == 0:
            print(f"dose permutation {index}/{PERMUTATIONS}", flush=True)
            if index:
                np.save(destination, null[:index])
        shuffled = rng.permutation(target)
        null[index] = spearmanr(shuffled, dose_predictions(covariances, shuffled)).statistic
    np.save(destination, null)
    return null


def dose_predictions(covariances: np.ndarray, target: np.ndarray) -> np.ndarray:
    scores = np.full((N_REPEATS, len(target)), np.nan)
    for repeat, fold, train, test in repeated_kfold(len(target), SEED):
        del fold
        reference = reference_from(covariances[train])
        features = tangent_features(covariances, reference)
        model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=RIDGE_ALPHA))])
        model.fit(features[train], target[train])
        scores[repeat, test] = model.predict(features[test])
    return scores.mean(axis=0)


def dose_check(covariances: np.ndarray, frame: pd.DataFrame) -> dict:
    psychosis = frame["label"].to_numpy() == 1
    dose = pd.to_numeric(frame["medication_cpz"], errors="coerce").to_numpy()
    chosen = psychosis & np.isfinite(dose)
    subset = covariances[chosen]
    target = dose[chosen]
    predicted = dose_predictions(subset, target)
    rho = float(spearmanr(target, predicted).statistic)
    null = _dose_null_values(subset, target)
    return {
        "n": int(len(target)),
        "n_zero_dose": int(np.sum(target == 0)),
        "n_positive_dose": int(np.sum(target > 0)),
        "spearman_rho": float(rho),
        "permutation_p": permutation_p(float(rho), null),
        "ridge_alpha": RIDGE_ALPHA,
        "feature_source": "84 Riemannian features, reference fit inside each training fold",
    }


def cohort_discriminator(first: dict, second: dict) -> dict:
    covariances = np.concatenate([first["covariance"], second["covariance"]])
    cohort = np.concatenate([np.zeros(len(first["table"]), dtype=int), np.ones(len(second["table"]), dtype=int)])
    acquisition = np.concatenate(
        [first["table"]["acquisition"].astype(str).to_numpy(), second["table"]["acquisition"].astype(str).to_numpy()]
    )
    scores = out_of_fold_matrix_from_covariance(covariances, cohort, acquisition)
    interval = auc_interval(cohort, scores, SEED)
    return {
        "auc": interval["auc"],
        "lower": interval["lower"],
        "upper": interval["upper"],
        "n_cohort1": int(len(first["table"])),
        "n_cohort2": int(len(second["table"])),
        "label": "cohort membership only; diagnosis was not used",
    }


def out_of_fold_matrix_from_covariance(covariances: np.ndarray, labels: np.ndarray, acquisition: np.ndarray) -> np.ndarray:
    return out_of_fold(covariances, labels, acquisition, 0.01, SEED)[0]


def save_fold_table(details, participant_ids: np.ndarray, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    references, means, scales, coefficients = [], [], [], []
    for item in details:
        for role, indexes in (("train", item["train"]), ("test", item["test"])):
            for index in indexes:
                rows.append(
                    {
                        "repeat": int(item["repeat"]),
                        "fold": int(item["fold"]),
                        "role": role,
                        "participant_id": participant_ids[index],
                    }
                )
        references.append(item["reference"])
        means.append(item["scaler_mean"])
        scales.append(item["scaler_scale"])
        coefficients.append(np.concatenate([item["coefficients"], [item["intercept"]]]))
    pd.DataFrame(rows).to_csv(destination / "cross_validation_participant_assignments.csv", index=False)
    np.savez_compressed(
        destination / "cross_validation_model_parameters.npz",
        reference_matrices=np.stack(references),
        scaler_mean=np.stack(means),
        scaler_scale=np.stack(scales),
        coefficients_and_intercept=np.stack(coefficients),
    )


def library_record() -> dict[str, str]:
    import scipy
    import sklearn

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
    }


def main() -> None:
    require_matrix_exponential_round_trip()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("primary", "secondary", "dose_check", "cohort_check"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "configs" / "base.yaml")
    paths = ProjectPaths.from_config(config, ROOT / "outputs")
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    development = table.loc[(table["cohort"] == "ds003944") & table["qc_pass"].astype(bool)].copy()
    channels = json.loads((paths.processed / "channels.json").read_text(encoding="utf-8"))
    regions = region_index(channels)
    write_json(
        OUT / "region_membership.json",
        {
            "rule": "existing _channel_region membership; M2 has no region and is excluded from regional signals",
            "regions": {name: [channels[int(index)] for index in indexes] for name, indexes in regions.items()},
            "unassigned": ["M2"],
        },
    )
    print("loading Cohort 1 EEG", flush=True)
    cohort1 = load_cohort(table, "ds003944", regions, channels)
    frame = cohort1["table"]
    labels = frame["label"].astype(int).to_numpy()
    acquisition = frame["acquisition"].astype(str).to_numpy()
    if sorted(np.unique(acquisition, return_counts=True)[1].tolist()) != [9, 56]:
        counts = {str(k): int(v) for k, v in zip(*np.unique(acquisition, return_counts=True))}
        raise RuntimeError(f"Expected 56 and 9 acquisition counts, found {counts}")
    if float(np.std(cohort1["covariance"])) < 1e-6:
        raise RuntimeError("Person covariances have no variation, so the matrix exponential is still wrong")
    np.savez_compressed(
        OUT / "cohort1_person_covariances.npz",
        covariance=cohort1["covariance"],
        minimum_eigenvalue=cohort1["minimum_eigenvalue"],
        n_windows=cohort1["windows"],
    )
    frame[["participant_id", "label", "acquisition"]].to_csv(OUT / "cohort1_participants.csv", index=False)
    (OUT / "primary_run_has_not_opened_cohort2_eeg.txt").write_text(
        "Cohort 2 EEG files were not opened during the Cohort 1 Riemannian run.\n",
        encoding="utf-8",
    )
    print("fitting Riemannian cross-validation", flush=True)
    scores, details = out_of_fold(cohort1["covariance"], labels, acquisition, 0.01, SEED)
    save_fold_table(details, frame["participant_id"].to_numpy(), OUT / "primary")
    interval = auc_interval(labels, scores, SEED)
    print("running Riemannian permutation test", flush=True)
    null = covariance_null(cohort1["covariance"], labels, acquisition, interval["auc"], 0.01)
    primary_p = permutation_p(interval["auc"], null)
    primary_counts = decision_counts(labels, scores)
    success = interval["lower"] > 0.50 and primary_p <= 0.025
    primary = {
        "model": "Riemannian tangent-space logistic regression",
        "C": 0.01,
        "threshold": 0.5,
        "config_hash": config_hash(config),
        "libraries": library_record(),
        "auc": interval["auc"],
        "auc_lower": interval["lower"],
        "auc_upper": interval["upper"],
        "permutation_p": primary_p,
        "n_permutations": PERMUTATIONS,
        "cohort1_success": success,
        "metrics_at_threshold_0.5": primary_counts,
        "cohort2_eeg_opened_for_diagnosis": False,
    }
    write_json(OUT / "primary" / "cohort1_decision.json", primary)
    np.save(OUT / "primary" / "permutation_null_auc.npy", null)
    pd.DataFrame(
        {"participant_id": frame["participant_id"], "label": labels, "acquisition": acquisition, "score": scores}
    ).to_csv(OUT / "primary" / "cohort1_participant_scores.csv", index=False)

    diagnosis_external = None
    if success:
        print("Cohort 1 rule passed; scoring Cohort 2 once", flush=True)
        (OUT / "primary_run_has_not_opened_cohort2_eeg.txt").write_text(
            "Cohort 2 EEG was opened only after the Cohort 1 success rule passed.\n",
            encoding="utf-8",
        )
        cohort2 = load_cohort(table, "ds003947", regions, channels)
        reference = reference_from(cohort1["covariance"])
        train = tangent_features(cohort1["covariance"], reference)
        test = tangent_features(cohort2["covariance"], reference)
        model = classifier(0.01)
        model.fit(train, labels)
        external_labels = cohort2["table"]["label"].astype(int).to_numpy()
        external_scores = model.predict_proba(test)[:, 1]
        external_counts = decision_counts(external_labels, external_scores)
        rng = np.random.default_rng(SEED)
        external_null = np.array(
            [roc_auc_score(rng.permutation(external_labels), external_scores) for _ in range(EXTERNAL_PERMUTATIONS)]
        )
        diagnosis_external = {
            **external_counts,
            "permutation_p": permutation_p(external_counts["auc"], external_null),
            "corrected_p_threshold": 0.05 / 6,
            "replicated": permutation_p(external_counts["auc"], external_null) <= 0.05 / 6,
        }
        write_json(OUT / "primary" / "cohort2_metrics.json", diagnosis_external)
        pd.DataFrame(
            {
                "participant_id": cohort2["table"]["participant_id"],
                "label": external_labels,
                "score": external_scores,
                "prediction": (external_scores >= 0.5).astype(int),
            }
        ).to_csv(OUT / "primary" / "cohort2_participant_scores.csv", index=False)
        primary["cohort2_eeg_opened_for_diagnosis"] = True
        write_json(OUT / "primary" / "cohort1_decision.json", primary)
    else:
        cohort2 = None
        print("Cohort 1 rule failed; Cohort 2 diagnosis test will not run", flush=True)

    print("fitting nine-feature model", flush=True)
    features, names = small_features(cohort1["power"], cohort1["frequencies"], cohort1["channels"])
    observed, feature_scores, feature_null = matrix_null(features, labels, acquisition, 0.1)
    feature_interval = auc_interval(labels, feature_scores, SEED)
    secondary = {
        "model": "nine locked spectral features, logistic regression C=0.1",
        "features": names,
        "auc": feature_interval["auc"],
        "auc_lower": feature_interval["lower"],
        "auc_upper": feature_interval["upper"],
        "permutation_p": permutation_p(observed, feature_null),
        "metrics_at_threshold_0.5": decision_counts(labels, feature_scores),
        "cohort2_scored": False,
    }
    if abs(secondary["auc"] - observed) > 1e-12:
        raise RuntimeError("Secondary AUC mismatch")
    write_json(OUT / "secondary" / "cohort1_metrics.json", secondary)
    pd.DataFrame(features, columns=names).assign(participant_id=frame["participant_id"].to_numpy()).to_csv(
        OUT / "secondary" / "cohort1_feature_values.csv", index=False
    )
    pd.DataFrame(
        {"participant_id": frame["participant_id"], "label": labels, "score": feature_scores}
    ).to_csv(OUT / "secondary" / "cohort1_participant_scores.csv", index=False)

    print("running dose check", flush=True)
    dose = dose_check(cohort1["covariance"], frame)
    write_json(OUT / "dose_check" / "result.json", dose)

    print("running cohort-membership check", flush=True)
    (OUT / "cohort_check_opened_cohort2_eeg_without_using_diagnosis.txt").write_text(
        "Cohort 2 EEG was opened for the label-free cohort-membership check after the primary decision was saved.\n",
        encoding="utf-8",
    )
    if cohort2 is None:
        cohort2 = load_cohort(table, "ds003947", regions, channels)
    discriminator = cohort_discriminator(cohort1, cohort2)
    write_json(OUT / "cohort_check" / "result.json", discriminator)
    write_report(primary, secondary, dose, discriminator, diagnosis_external)
    print(json.dumps({"primary_success": success, "primary_auc": primary["auc"], "primary_p": primary_p}, indent=2))


def write_report(primary: dict, secondary: dict, dose: dict, discriminator: dict, external: dict | None) -> None:
    from docx import Document
    from docx.shared import Pt

    lines = [
        "Locked-recipe results",
        "",
        "The primary model was Riemannian logistic regression with the settings fixed before this run. Cohort 1 has 65 participants. Cohort 2 was used for a diagnosis score only if the written Cohort 1 rule passed.",
        "",
        f"Riemannian Cohort 1 AUC: {primary['auc']:.3f} (interval {primary['auc_lower']:.3f} to {primary['auc_upper']:.3f}).",
        f"Permutation p: {primary['permutation_p']:.4f}. Success requires the interval to start above 0.50 and p at or below 0.025.",
        f"Cohort 1 rule passed: {primary['cohort1_success']}.",
        (
            f"At the fixed cutoff 0.5, Cohort 1 accuracy was {primary['metrics_at_threshold_0.5']['correct']} of {primary['metrics_at_threshold_0.5']['total']}."
        ),
        "",
    ]
    if external is None:
        lines.append("Cohort 2 was not scored for diagnosis because the Cohort 1 rule failed.")
    else:
        lines.append(
            f"Cohort 2 AUC: {external['auc']:.3f}. Permutation p: {external['permutation_p']:.4f}. The corrected threshold is 0.0083. Replicated: {external['replicated']}."
        )
        lines.append(
            f"Cohort 2 accuracy at cutoff 0.5: {external['correct']} of {external['total']}."
        )
    lines.extend(
        [
            "",
            f"Nine-feature Cohort 1 AUC: {secondary['auc']:.3f} (interval {secondary['auc_lower']:.3f} to {secondary['auc_upper']:.3f}). Permutation p: {secondary['permutation_p']:.4f}. This model was not scored on Cohort 2.",
            "",
            f"Dose check: among {dose['n']} Cohort 1 Psychosis participants with a numeric dose ({dose['n_zero_dose']} zero, {dose['n_positive_dose']} above zero), Spearman correlation between predicted and recorded dose was {dose['spearman_rho']:.3f}. Permutation p: {dose['permutation_p']:.4f}.",
            "",
            f"Cohort-membership check, using no diagnosis labels: AUC {discriminator['auc']:.3f} (interval {discriminator['lower']:.3f} to {discriminator['upper']:.3f}).",
            "",
            "A near-chance primary result means this sample can miss an effect as large as about 0.69. It does not prove that no EEG difference exists.",
        ]
    )
    text_path = OUT / "RESULTS.txt"
    text_path.write_text("\n".join(lines), encoding="utf-8")
    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    for index, line in enumerate(lines):
        paragraph = document.add_paragraph(line)
        if index == 0:
            paragraph.runs[0].bold = True
            paragraph.runs[0].font.size = Pt(18)
    document.save(ROOT / "Locked_recipe_results.docx")


if __name__ == "__main__":
    main()
