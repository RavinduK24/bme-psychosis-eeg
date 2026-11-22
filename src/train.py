"""Command-line orchestration used by the Colab notebooks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import ProjectPaths, config_hash, load_config, seed_everything
from .data import (
    build_manifest,
    common_eeg_channels,
    load_feature_table,
    materialize_local_dataset,
    run_nemar_download,
    save_manifest,
    validate_manifest,
)
from .evaluation import (
    acquisition_shift_auc,
    acquisition_shift_auc_after_combat,
    choose_model,
    classification_metrics,
    combat_cross_validate_fixed,
    combat_external_sensitivity,
    evaluate_external,
    feature_stability,
    fit_locked_model,
    holm_adjust,
    nested_cv_evaluate,
    paired_bootstrap_difference,
    permutation_auc_test,
    select_threshold,
    stratified_bootstrap_metrics,
    bootstrap_oof_predictions,
)
from .explain import (
    bootstrap_stability,
    compute_shap_values,
    foldwise_stability,
    heldout_shap,
    mean_absolute_importance,
    plot_band_topomaps,
    plot_importance_heatmap,
)
from .features import aggregate_subject_artifacts, save_feature_schema
from .models import (
    ModelSpec,
    SCORE_VERSION,
    build_model_registry,
    demographic_pipeline,
    eeg_demographic_pipeline,
)
from .preprocessing import preprocess_manifest, runtime_metadata


BASELINE_MODEL_NAMES = (
    "dummy",
    "logistic_regression",
    "linear_svm",
    "rbf_svm",
    "gaussian_process",
    "random_forest",
    "xgboost",
    "paper_svm",
    "paper_ann",
    "tabpfn",
    "wst_rf",
    "eegpt",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _write_result_metadata(
    config: Mapping[str, Any], directory: Path, feature_set: str, feature_columns: Sequence[str]
) -> None:
    _write_json(
        {
            "config_hash": config_hash(config),
            "feature_version": str(config["project"]["feature_version"]),
            "seed": int(config["project"]["seed"]),
            "feature_set": feature_set,
            "feature_columns": list(feature_columns),
        },
        directory / "run_metadata.json",
    )


def _feature_columns(table: pd.DataFrame, feature_set: str) -> list[str]:
    suffixes = {
        "relative": ("__rel",),
        "log_absolute": ("__logabs",),
        "proposal": ("__rel", "__entropy", "__stat"),
        "proposal_log_absolute": ("__logabs", "__entropy", "__stat"),
        "connectivity": ("__connectivity",),
        "proposal_connectivity": ("__rel", "__entropy", "__stat", "__connectivity"),
        "proposal_log_absolute_connectivity": ("__logabs", "__entropy", "__stat", "__connectivity"),
        "paper_raw": ("__paper_raw",),
        "paper_cissa": ("__paper_cissa",),
    }
    if feature_set not in suffixes:
        raise ValueError(f"Unknown feature set: {feature_set}")
    columns = [column for column in table if column.endswith(suffixes[feature_set])]
    if not columns:
        raise ValueError(f"No {feature_set} feature columns found")
    return columns


def _save_fold_selected_features(result: Any, columns: Sequence[str], directory: Path) -> None:
    """Persist fold-local LASSO choices using the original feature names."""
    rows: list[dict[str, Any]] = []
    for fitted in result.fitted_folds:
        selector = getattr(fitted["estimator"], "named_steps", {}).get("selector")
        if selector is None:
            continue
        for index in selector.get_support(indices=True):
            rows.append(
                {
                    "model": fitted["model"], "repeat": fitted["repeat"], "fold": fitted["fold"],
                    "feature_index": int(index), "feature": str(columns[index]),
                    "lasso_coefficient": float(selector.coefficients_[index]),
                }
            )
    selected = pd.DataFrame(rows)
    selected.to_csv(directory / "selected_features.csv", index=False)
    if not selected.empty:
        selected.groupby(["model", "repeat", "fold"], as_index=False).size().rename(
            columns={"size": "n_selected"}
        ).to_csv(directory / "selected_feature_counts.csv", index=False)


def _require_processed_coverage(
    table: pd.DataFrame, config: Mapping[str, Any], roles: Sequence[str]
) -> None:
    """Refuse modelling until every raw participant has a QC artifact."""
    for role in roles:
        spec = config["datasets"][role]
        cohort = spec["openneuro_id"]
        observed = int((table["cohort"] == cohort).sum())
        expected = int(spec["expected_subjects"])
        if observed != expected:
            raise RuntimeError(
                f"Processed coverage incomplete for {cohort}: expected {expected} participants, found {observed}"
            )
        cohort_qc = table.loc[table["cohort"] == cohort, "qc_pass"]
        if cohort_qc.isna().any():
            raise RuntimeError(f"Processed coverage incomplete for {cohort}: missing QC decisions")
        if "exclusion_reason" in table:
            errors = table.loc[table["cohort"] == cohort, "exclusion_reason"].fillna("").str.startswith(("preprocessing_error:", "missing_brainvision_header"))
            if errors.any():
                raise RuntimeError(f"{cohort}: {int(errors.sum())} processing failures must be repaired; these are not scientific QC exclusions")


def prepare_manifest(config: Mapping[str, Any], paths: ProjectPaths, download: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    if download:
        for role in ("development", "external"):
            spec = config["datasets"][role]
            run_nemar_download(
                spec["nemar_id"],
                paths.raw,
                spec["nemar_version"],
                backend=str(config["project"].get("download_backend", "http")),
            )
    raw_root = paths.raw
    if config["project"].get("materialize_local_annex"):
        raw_root = paths.cache / "materialized_raw"
        for role in ("development", "external"):
            dataset = config["datasets"][role]["nemar_id"]
            materialize_local_dataset(paths.raw / dataset, raw_root / dataset)
    manifest = build_manifest(raw_root, config)
    validation = validate_manifest(manifest, config, require_downloads=True)
    save_manifest(manifest, paths.processed / "manifest.parquet")
    _write_json(validation, paths.processed / "manifest_validation.json")
    if not validation["ok"]:
        raise ValueError("Dataset validation failed: " + "; ".join(validation["problems"]))
    excluded = {name.casefold() for name in config["preprocessing"].get("exclude_channels", [])}
    channels = [name for name in common_eeg_channels(manifest) if name.casefold() not in excluded]
    if not channels:
        raise ValueError("Channel exclusions removed every common EEG channel")
    save_feature_schema(channels, list(config["preprocessing"]["bands"]), paths.processed)
    return manifest, validation


def run_preprocessing(
    config: Mapping[str, Any],
    paths: ProjectPaths,
    *,
    limit: int | None = None,
    force: bool = False,
    role: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest_path = paths.processed / "manifest.parquet"
    manifest = pd.read_parquet(manifest_path)
    channels_path = paths.processed / "channels.json"
    channels = json.loads(channels_path.read_text(encoding="utf-8")) if channels_path.exists() else common_eeg_channels(manifest)
    excluded = {name.casefold() for name in config["preprocessing"].get("exclude_channels", [])}
    expected = [name for name in common_eeg_channels(manifest) if name.casefold() not in excluded]
    if channels != expected:
        raise ValueError("Channel schema differs from configuration; run manifest in a separate feature version first")
    updated, report = preprocess_manifest(
        manifest,
        config,
        channels,
        paths.processed / "subjects",
        limit=limit,
        force=force,
        role=role,
    )
    save_manifest(updated, manifest_path)
    report.to_csv(paths.processed / "qc_summary.csv", index=False)
    aggregate_subject_artifacts(updated, paths.processed / "subjects", paths.processed / "features_subject.parquet")
    _write_json(runtime_metadata(config), paths.processed / "runtime.json")
    _write_json(dict(config), paths.processed / "config_snapshot.json")
    return updated, report


def _save_nested_result(result: Any, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    result.predictions.to_parquet(directory / "oof_predictions.parquet", index=False)
    result.fold_metrics.to_csv(directory / "fold_metrics.csv", index=False)
    result.summary.to_csv(directory / "model_summary.csv", index=False)


def run_baseline_model(
    config: Mapping[str, Any],
    paths: ProjectPaths,
    model_name: str,
    *,
    feature_set: str = "proposal",
) -> dict[str, Any]:
    """Evaluate and save one development-cohort baseline independently.

    Individual runs are exploratory checkpoints. They never create locked
    models or authorize external-cohort evaluation; the complete baseline run
    remains the only path that performs model selection and locking.
    """
    if model_name in {"tabpfn", "wst_rf"}:
        if (model_name == "wst_rf") != (feature_set == "wavelet_scattering"):
            raise ValueError("wst_rf requires --feature-set wavelet_scattering; TabPFN requires a tabular feature set")
        from .additional_baselines import run_additional_baseline
        return run_additional_baseline(config, paths, model_name, feature_set=feature_set)
    if model_name == "eegpt":
        if feature_set != "eegpt_frozen":
            raise ValueError("eegpt requires --feature-set eegpt_frozen")
        from .eegpt_baseline import run_eegpt_baseline
        return run_eegpt_baseline(config, paths)
    if feature_set in {"wavelet_scattering", "eegpt_frozen"}:
        raise ValueError(f"{feature_set} is available only with its matching model")
    paper_feature_set = feature_set in {"paper_raw", "paper_cissa"}
    if model_name in {"paper_svm", "paper_ann"} and not paper_feature_set:
        raise ValueError("paper_svm and paper_ann require paper_raw or paper_cissa features")
    registry = build_model_registry(
        config,
        feature_selection=paper_feature_set,
        include_paper_models=True,
    )
    if model_name not in registry:
        raise ValueError(f"Unknown baseline model: {model_name}")
    output_dir = paths.results / "baseline_individual" / feature_set / model_name
    completed = output_dir / "development_complete.json"
    if completed.exists():
        saved = json.loads(completed.read_text(encoding="utf-8"))
        if saved.get("score_version") != SCORE_VERSION:
            raise RuntimeError("Existing results use an older scoring protocol; use a new result root")
        if saved["config_hash"] != config_hash(config):
            raise RuntimeError("Individual baseline results use different settings; preserve them and use a new result root")
        return {
            "model": model_name,
            "summary": pd.read_csv(output_dir / "model_summary.csv"),
            "baseline_dir": output_dir,
            "status": "already_complete",
        }

    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["development"])
    development = table.loc[
        (table["cohort"] == config["datasets"]["development"]["openneuro_id"])
        & table["qc_pass"].astype(bool)
    ].reset_index(drop=True)
    columns = _feature_columns(development, feature_set)
    X = development[columns]
    y = development["label"].astype(int)
    metadata = development[
        [column for column in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz") if column in development]
    ]
    result = nested_cv_evaluate(X, y, metadata, registry, config, model_names=[model_name])
    _save_nested_result(result, output_dir)
    if paper_feature_set:
        _save_fold_selected_features(result, columns, output_dir)
    samples = bootstrap_oof_predictions(
        result.predictions,
        config["validation"]["bootstrap_resamples"],
        config["project"]["seed"],
    )
    samples.to_parquet(output_dir / "internal_bootstrap.parquet", index=False)
    samples.drop(columns="bootstrap_draw").quantile([0.025, 0.975]).T.to_csv(
        output_dir / "internal_intervals.csv"
    )
    _write_result_metadata(config, output_dir, feature_set, columns)
    _write_json(
        {
            "config_hash": config_hash(config),
            "score_version": SCORE_VERSION,
            "model": model_name,
            "feature_set": feature_set,
            "status": "complete",
            "external_evaluation_authorized": False,
        },
        completed,
    )
    return {
        "model": model_name,
        "summary": result.summary,
        "baseline_dir": output_dir,
        "status": "complete",
    }


def _aggregate_repeated_shap(values: np.ndarray, index_table: pd.DataFrame) -> np.ndarray:
    unique = sorted(index_table["row_index"].unique())
    return np.stack([values[index_table["row_index"].to_numpy() == index].mean(axis=0) for index in unique])


def run_baselines(
    config: Mapping[str, Any],
    paths: ProjectPaths,
    *,
    feature_set: str = "proposal",
    include_shap: bool = True,
    include_ablations: bool = True,
) -> dict[str, Any]:
    baseline_dir = paths.results / "baseline" / feature_set
    completed = baseline_dir / "development_complete.json"
    if completed.exists():
        saved = json.loads(completed.read_text())
        if saved.get("score_version") != SCORE_VERSION:
            raise RuntimeError("Existing results use an older scoring protocol; use a new result root")
        if saved["config_hash"] != config_hash(config):
            raise RuntimeError("Baseline results have different settings; preserve them and use a new result root")
        return {"selected_model": saved["selected_model"], "summary": pd.read_csv(baseline_dir / "model_summary.csv"), "baseline_dir": baseline_dir}
    if (paths.results / "external" / feature_set / "evaluation_complete.json").exists():
        raise RuntimeError("External evaluation already exists; do not retrain these baseline locks")
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["development"])
    development = table.loc[(table["cohort"] == "ds003944") & table["qc_pass"].astype(bool)].reset_index(drop=True)
    columns = _feature_columns(development, feature_set)
    X = development[columns]
    y = development["label"].astype(int)
    metadata = development[[column for column in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz") if column in development]]
    registry = build_model_registry(config)
    result = nested_cv_evaluate(X, y, metadata, registry, config)
    baseline_dir = paths.results / "baseline" / feature_set
    _save_nested_result(result, baseline_dir)
    for name, group in result.predictions.groupby("model"):
        samples = bootstrap_oof_predictions(group, config["validation"]["bootstrap_resamples"], config["project"]["seed"])
        samples.to_parquet(baseline_dir / f"internal_bootstrap_{name}.parquet", index=False)
        samples.drop(columns="bootstrap_draw").quantile([.025, .975]).T.to_csv(baseline_dir / f"internal_intervals_{name}.csv")
    _write_result_metadata(config, baseline_dir, feature_set, columns)
    selected = choose_model(result.summary, registry, float(config["validation"]["simplicity_tolerance_auc"]))
    nested_thresholds = {}
    for name, predictions in result.predictions.groupby("model"):
        participant_scores = predictions.groupby(["participant_id", "label"], as_index=False)["score"].mean()
        nested_thresholds[name] = select_threshold(participant_scores["label"], participant_scores["score"])
    locked_models = {}
    for name, spec in registry.items():
        locked_models[name] = fit_locked_model(
            name,
            spec,
            X,
            y,
            metadata,
            config,
            baseline_dir / f"locked_{name}.joblib",
            threshold=float(nested_thresholds[name]),
        )
    selection = {
        "selected_model": selected,
        "selection_metric": "roc_auc",
        "simplicity_tolerance_auc": float(config["validation"]["simplicity_tolerance_auc"]),
        "feature_set": feature_set,
    }
    _write_json(selection, baseline_dir / "selection.json")

    explanations = sorted({selected, "logistic_regression"}) if include_shap else []
    for name in explanations:
        values, index_table = heldout_shap(
            result.fitted_folds,
            name,
            X,
            seed=int(config["project"]["seed"]),
            y=y,
        )
        aggregated = _aggregate_repeated_shap(values, index_table)
        np.savez_compressed(
            baseline_dir / f"shap_internal_{name}.npz",
            values=aggregated,
            row_indices=np.sort(index_table["row_index"].unique()),
            feature_names=np.asarray(columns),
        )
        importance = mean_absolute_importance(aggregated, columns)
        importance.to_csv(baseline_dir / f"shap_importance_internal_{name}.csv", header=True)
        internal_stability = foldwise_stability(values, index_table, config["validation"]["top_k"])
        internal_stability.to_csv(baseline_dir / f"shap_internal_stability_{name}.csv", index=False)
        plot_importance_heatmap(importance, baseline_dir / f"shap_heatmap_internal_{name}.png")
        try:
            plot_band_topomaps(importance, baseline_dir / f"shap_topomaps_internal_{name}.png")
        except ValueError:
            pass

    selected_lock = locked_models[selected]
    combat_predictions = combat_cross_validate_fixed(
        registry[selected],
        selected_lock["best_params"],
        X,
        y,
        metadata,
        config,
        fitted_folds=result.fitted_folds,
    )
    combat_aggregated = combat_predictions.groupby(["participant_id", "label"], as_index=False)["score"].mean()
    combat_threshold = select_threshold(combat_aggregated["label"], combat_aggregated["score"])
    combat_metrics = classification_metrics(combat_aggregated["label"], combat_aggregated["score"], combat_threshold)
    combat_predictions.to_parquet(baseline_dir / "combat_oof_predictions.parquet", index=False)
    shift = {
        "before_combat_auc": acquisition_shift_auc(X, metadata["acquisition"], int(config["project"]["seed"])),
        "after_combat_auc": acquisition_shift_auc_after_combat(X, metadata, int(config["project"]["seed"])),
        "combat_cv_metrics": combat_metrics,
    }
    _write_json(shift, baseline_dir / "combat_sensitivity.json")
    # Freeze the complete sensitivity pipeline now, before any external evaluation.
    from sklearn.impute import SimpleImputer
    from sklearn.base import clone
    from .harmonization import CombatHarmonizer
    combat_imputer = SimpleImputer(strategy="median").fit(X)
    combat_harmonizer = CombatHarmonizer()
    combat_train = combat_harmonizer.fit_transform(combat_imputer.transform(X), metadata)
    combat_estimator = clone(registry[selected].estimator).set_params(**selected_lock["best_params"]).fit(combat_train, y)
    joblib.dump({"imputer": combat_imputer, "harmonizer": combat_harmonizer,
                 "estimator": combat_estimator, "threshold": combat_threshold,
                 "config_hash": config_hash(config)}, baseline_dir / "locked_combat.joblib")

    if include_ablations:
        ablation_rows = []
        log_feature_set = {
            "proposal": "proposal_log_absolute",
            "proposal_connectivity": "proposal_log_absolute_connectivity",
        }.get(feature_set, "log_absolute")
        log_columns = _feature_columns(development, log_feature_set)
        for label, ablation_columns in [("log_absolute", log_columns)] + [
            (f"without_{band}", [column for column in columns if f"__{band}__" not in column])
            for band in config["preprocessing"]["bands"]
        ]:
            ablation = nested_cv_evaluate(
                development[ablation_columns],
                y,
                metadata,
                {selected: registry[selected]},
                config,
                [selected],
            )
            row = ablation.summary.iloc[0].to_dict()
            row["ablation"] = label
            ablation_rows.append(row)
        pd.DataFrame(ablation_rows).to_csv(baseline_dir / "ablation_summary.csv", index=False)

        demographic_spec = ModelSpec("age_sex", demographic_pipeline(int(config["project"]["seed"])), {}, 1)
        demographics = development[["age", "sex"]]
        demographic_result = nested_cv_evaluate(demographics, y, metadata, {"age_sex": demographic_spec}, config)
        combined = pd.concat([X, development[["age", "sex"]]], axis=1)
        combined_spec = ModelSpec(
            "eeg_age_sex",
            eeg_demographic_pipeline(columns, int(config["project"]["seed"])),
            {"model__C": list(config["models"]["logistic_regression"]["C"])},
            1,
        )
        combined_result = nested_cv_evaluate(combined, y, metadata, {"eeg_age_sex": combined_spec}, config)
        confounds = pd.concat(
            [
                result.summary.loc[result.summary["model"] == "logistic_regression"].assign(input="eeg_only"),
                demographic_result.summary.assign(input="age_sex_only"),
                combined_result.summary.assign(input="eeg_plus_age_sex"),
            ],
            ignore_index=True,
        )
        confounds.to_csv(baseline_dir / "confound_sensitivity.csv", index=False)
    _write_json({"config_hash": config_hash(config), "score_version": SCORE_VERSION, "selected_model": selected,
                 "include_shap": include_shap, "include_ablations": include_ablations}, completed)
    return {"selected_model": selected, "summary": result.summary, "baseline_dir": baseline_dir}


def run_external_validation(
    config: Mapping[str, Any],
    paths: ProjectPaths,
    *,
    feature_set: str = "proposal",
) -> dict[str, Any]:
    if feature_set in {"paper_raw", "paper_cissa"}:
        raise ValueError("Paper-derived feature sets are development-only exploratory runs and cannot authorize external evaluation")
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    _require_processed_coverage(table, config, ["development", "external"])
    development = table.loc[(table["cohort"] == "ds003944") & table["qc_pass"].astype(bool)].reset_index(drop=True)
    external = table.loc[(table["cohort"] == "ds003947") & table["qc_pass"].astype(bool)].reset_index(drop=True)
    columns = _feature_columns(development, feature_set)
    if columns != _feature_columns(external, feature_set):
        raise ValueError("Development and external feature schemas differ")
    dev_X, dev_y = development[columns], development["label"].astype(int)
    ext_X, ext_y = external[columns], external["label"].astype(int)
    metadata_columns = [column for column in ("participant_id", "cohort", "acquisition", "age", "sex", "medication_cpz") if column in table]
    dev_meta, ext_meta = development[metadata_columns], external[metadata_columns]
    baseline_dir = paths.results / "baseline" / feature_set
    external_dir = paths.results / "external" / feature_set
    external_dir.mkdir(parents=True, exist_ok=True)
    completion_path = external_dir / "evaluation_complete.json"
    if completion_path.exists():
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if completion.get("score_version") != SCORE_VERSION:
            raise RuntimeError("External results use an older scoring protocol; preserve them and use a new result root")
        if completion.get("config_hash") != config_hash(config):
            raise RuntimeError("External results exist for a different configuration; increment feature_version")
        return {
            "selected_model": completion["selected_model"],
            "metrics": pd.read_csv(external_dir / "metrics.csv"),
            "external_dir": external_dir,
            "status": "already_complete",
        }
    selection_path = baseline_dir / "selection.json"
    baseline_completion = baseline_dir / "development_complete.json"
    if not baseline_completion.exists() or json.loads(baseline_completion.read_text(encoding="utf-8")).get("score_version") != SCORE_VERSION:
        raise RuntimeError("External evaluation requires development locks made with the current scoring protocol")
    if not selection_path.exists():
        raise RuntimeError("External evaluation requires a completed and locked baseline run")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = selection["selected_model"]
    registry = build_model_registry(config)
    missing_locks = [name for name in registry if not (baseline_dir / f"locked_{name}.joblib").exists()]
    if missing_locks:
        raise RuntimeError(f"External evaluation requires locked model artifacts: {missing_locks}")
    if not (baseline_dir / "locked_combat.joblib").exists():
        raise RuntimeError("Complete the baseline ComBat sensitivity before external evaluation")
    _write_result_metadata(config, external_dir, feature_set, columns)
    all_predictions = []
    metric_rows = []
    confidence_frames = []
    bootstrap_frames = []
    locked_models = {}
    for name in registry:
        locked = joblib.load(baseline_dir / f"locked_{name}.joblib")
        if locked["config_hash"] != config_hash(config):
            raise RuntimeError("Baseline lock/config mismatch; use the original run configuration")
        locked_models[name] = locked
        metrics, predictions = evaluate_external(locked, ext_X, ext_y, ext_meta)
        metric_rows.append({"model": name, **metrics})
        predictions["model"] = name
        all_predictions.append(predictions)
        bootstrap = stratified_bootstrap_metrics(
            predictions["label"],
            predictions["score"],
            float(locked["threshold"]),
            int(config["validation"]["bootstrap_resamples"]),
            int(config["project"]["seed"]),
        )
        bootstrap["model"] = name
        bootstrap_frames.append(bootstrap)
        metric_samples = bootstrap.drop(columns=["bootstrap_draw", "model"])
        ci = pd.DataFrame(
            {
                "estimate": classification_metrics(
                    predictions["label"], predictions["score"], float(locked["threshold"])
                ),
                "lower": metric_samples.quantile(0.025),
                "upper": metric_samples.quantile(0.975),
            }
        ).reset_index(names="metric")
        ci["model"] = name
        confidence_frames.append(ci)
    prediction_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.DataFrame(metric_rows)
    prediction_table.to_parquet(external_dir / "predictions.parquet", index=False)
    metrics_table.to_csv(external_dir / "metrics.csv", index=False)
    pd.concat(confidence_frames, ignore_index=True).to_csv(external_dir / "confidence_intervals.csv", index=False)
    pd.concat(bootstrap_frames, ignore_index=True).to_parquet(external_dir / "bootstrap_samples.parquet", index=False)

    selected_predictions = prediction_table.loc[prediction_table["model"] == selected].sort_values("participant_id")
    comparisons = []
    for name in registry:
        if name == selected:
            continue
        other = prediction_table.loc[prediction_table["model"] == name].sort_values("participant_id")
        for metric in ("roc_auc", "balanced_accuracy"):
            comparison = paired_bootstrap_difference(
                selected_predictions["label"],
                selected_predictions["score"],
                other["score"],
                int(config["validation"]["bootstrap_resamples"]),
                int(config["project"]["seed"]),
                metric=metric,
                threshold_a=float(locked_models[selected]["threshold"]),
                threshold_b=float(locked_models[name]["threshold"]),
            )
            comparisons.append({"selected": selected, "comparison": name, **comparison})
    comparison_table = pd.DataFrame(comparisons)
    if not comparison_table.empty:
        comparison_table["p_holm"] = holm_adjust(comparison_table["p_two_sided"])
        comparison_table.to_csv(external_dir / "paired_model_comparisons.csv", index=False)
    permutation = permutation_auc_test(
        selected_predictions["label"],
        selected_predictions["score"],
        int(config["validation"]["permutation_resamples"]),
        int(config["project"]["seed"]),
    )
    _write_json(permutation, external_dir / "permutation_test.json")

    selected_lock = locked_models[selected]
    combat_summary = json.loads((baseline_dir / "combat_sensitivity.json").read_text(encoding="utf-8"))
    combat_threshold = float(combat_summary["combat_cv_metrics"]["threshold"])
    from .models import continuous_scores
    combat_lock = joblib.load(baseline_dir / "locked_combat.joblib")
    if combat_lock["config_hash"] != config_hash(config):
        raise RuntimeError("ComBat lock/config mismatch")
    combat_values = combat_lock["harmonizer"].transform(combat_lock["imputer"].transform(ext_X), ext_meta)
    combat_scores = continuous_scores(combat_lock["estimator"], combat_values)
    combat_metrics = classification_metrics(ext_y, combat_scores, combat_lock["threshold"])
    combat_predictions = pd.DataFrame({"participant_id": ext_meta.participant_id, "label": ext_y,
                                      "score": combat_scores, "prediction": (combat_scores >= combat_lock["threshold"]).astype(int)})
    combat_predictions.to_parquet(external_dir / "combat_predictions.parquet", index=False)
    _write_json(combat_metrics, external_dir / "combat_metrics.json")

    for name in sorted({selected, "logistic_regression"}):
        locked = locked_models[name]
        external_shap = compute_shap_values(
            locked["estimator"],
            ext_X,
            dev_X,
            seed=int(config["project"]["seed"]),
            background_labels=dev_y,
        )
        np.savez_compressed(
            external_dir / f"shap_external_{name}.npz",
            values=external_shap,
            feature_names=np.asarray(columns),
        )
        external_importance = mean_absolute_importance(external_shap, columns)
        external_importance.to_csv(external_dir / f"shap_importance_external_{name}.csv", header=True)
        plot_importance_heatmap(external_importance, external_dir / f"shap_heatmap_external_{name}.png")
        internal_file = baseline_dir / f"shap_internal_{name}.npz"
        if internal_file.exists():
            with np.load(internal_file, allow_pickle=False) as internal:
                internal_shap = internal["values"]
            stability = feature_stability(
                np.mean(np.abs(internal_shap), axis=0),
                np.mean(np.abs(external_shap), axis=0),
                config["validation"]["top_k"],
            )
            bootstrap = bootstrap_stability(
                internal_shap,
                external_shap,
                config["validation"]["top_k"],
                int(config["validation"]["bootstrap_resamples"]),
                int(config["project"]["seed"]),
            )
            stability["bootstrap_intervals"] = {
                column: [float(bootstrap[column].quantile(0.025)), float(bootstrap[column].quantile(0.975))]
                for column in bootstrap
            }
            bootstrap.to_csv(external_dir / f"stability_bootstrap_{name}.csv", index=False)
            _write_json(stability, external_dir / f"feature_stability_{name}.json")

    medication = external.loc[(external["label"] == 1) & external["medication_cpz"].notna()].copy()
    if len(medication) >= 3:
        score_map = selected_predictions.set_index("participant_id")["score"]
        medication["score"] = medication["participant_id"].map(score_map)
        rho, p_value = spearmanr(medication["medication_cpz"], medication["score"], nan_policy="omit")
        _write_json(
            {"n": len(medication), "spearman_rho": float(rho), "p_value": float(p_value)},
            external_dir / "medication_score_association.json",
        )
    _write_json(
        {"config_hash": config_hash(config), "score_version": SCORE_VERSION, "selected_model": selected, "status": "complete"},
        completion_path,
    )
    return {"selected_model": selected, "metrics": metrics_table, "external_dir": external_dir, "status": "complete"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--root", default=None, help="Override the configured Google Drive root")
    subcommands = parser.add_subparsers(dest="command", required=True)
    manifest = subcommands.add_parser("manifest")
    manifest.add_argument("--download", action="store_true")
    preprocess = subcommands.add_parser("preprocess")
    preprocess.add_argument("--limit", type=int, default=None)
    preprocess.add_argument("--force", action="store_true")
    preprocess.add_argument("--role", choices=["development", "external"], default=None)
    baseline = subcommands.add_parser("baseline")
    feature_sets = [
        "proposal", "proposal_log_absolute", "relative", "log_absolute",
        "connectivity", "proposal_connectivity", "proposal_log_absolute_connectivity",
        "paper_raw", "paper_cissa", "wavelet_scattering", "eegpt_frozen",
    ]
    baseline.add_argument("--feature-set", choices=feature_sets, default="proposal")
    baseline.add_argument("--model", choices=BASELINE_MODEL_NAMES, default=None)
    baseline.add_argument("--skip-shap", action="store_true")
    baseline.add_argument("--skip-ablations", action="store_true")
    external = subcommands.add_parser("external")
    external.add_argument("--feature-set", choices=[item for item in feature_sets if item not in {"paper_raw", "paper_cissa", "wavelet_scattering", "eegpt_frozen"}], default="proposal")
    neural = subcommands.add_parser("neural")
    neural.add_argument("architecture", choices=["gru", "gnn", "gnn_gru"])
    neural_mode = neural.add_mutually_exclusive_group()
    neural_mode.add_argument("--external", action="store_true")
    neural_mode.add_argument("--training-metrics", action="store_true")
    neural.add_argument("--skip-explanations", action="store_true")
    raw_neural = subcommands.add_parser("raw-neural")
    raw_neural.add_argument("architecture", choices=["eegnet", "cnn", "tcn", "shallow_convnet", "deep_convnet", "eeg_conformer"])
    raw_neural.add_argument("--external", action="store_true")
    window_diagnostic = subcommands.add_parser("window-diagnostic")
    window_diagnostic.add_argument("--model", choices=["rbf_svm", "gpc"], default="rbf_svm")
    window_diagnostic.add_argument("--rebuild-features", action="store_true")
    window_diagnostic.add_argument("--permute-labels", action="store_true")
    window_diagnostic.add_argument("--permutation-repeats", type=int, default=0)
    tiny_30s = subcommands.add_parser("tiny-30s")
    tiny_30s.add_argument("architecture", choices=["gru", "gnn", "gnn_gru", "deepset"])
    top5_30s = subcommands.add_parser("top5-30s")
    top5_mode = top5_30s.add_mutually_exclusive_group()
    top5_mode.add_argument("--external", action="store_true")
    top5_mode.add_argument("--explain", action="store_true")
    top5_mode.add_argument("--statistics", action="store_true")
    top5_30s.add_argument("--permutations", type=int, default=10000)
    top5_30s.add_argument("--bootstraps", type=int, default=5000)
    refine = subcommands.add_parser("refine-30s")
    refine.add_argument("--repeats", type=int, default=1,
                        help="Outer CV repeats; default 1 for the bounded quick run")
    ensemble = subcommands.add_parser("ensemble-30s")
    ensemble.add_argument("--repeats", type=int, default=1)
    ensemble.add_argument("--external", action="store_true")
    stacking = subcommands.add_parser("stacking-30s")
    stacking.add_argument("--repeats", type=int, default=1)
    stacking.add_argument("--external", action="store_true")
    advanced = subcommands.add_parser("advanced-30s")
    advanced.add_argument("experiment", choices=["deepset", "bagged-gru", "compact-spectral", "riemannian"])
    advanced.add_argument("--repeats", type=int, default=1)
    advanced.add_argument("--external", action="store_true")
    domain_analysis = subcommands.add_parser("domain-analysis")
    domain_analysis.add_argument("--repeats", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    seed_everything(int(config["project"]["seed"]))
    paths = ProjectPaths.from_config(config, args.root).create()
    if args.command == "manifest":
        _, validation = prepare_manifest(config, paths, download=args.download)
        print(json.dumps(validation, indent=2))
    elif args.command == "preprocess":
        _, report = run_preprocessing(
            config,
            paths,
            limit=args.limit,
            force=args.force,
            role=args.role,
        )
        print(report.to_string(index=False))
    elif args.command == "baseline":
        if not args.model and args.feature_set in {"paper_raw", "paper_cissa", "wavelet_scattering", "eegpt_frozen"}:
            parser.error(f"{args.feature_set} is an exploratory individual-model feature set; pass --model")
        if args.model:
            output = run_baseline_model(config, paths, args.model, feature_set=args.feature_set)
        else:
            output = run_baselines(
                config,
                paths,
                feature_set=args.feature_set,
                include_shap=not args.skip_shap,
                include_ablations=not args.skip_ablations,
            )
        print(output["summary"].to_string(index=False))
        if args.model:
            print(f"Saved individual model: {output['baseline_dir']}")
        else:
            print(f"Selected model: {output['selected_model']}")
    elif args.command == "external":
        output = run_external_validation(config, paths, feature_set=args.feature_set)
        print(output["metrics"].to_string(index=False))
    elif args.command == "neural":
        from .neural import evaluate_neural_external, evaluate_neural_training, run_neural
        if args.external:
            result = evaluate_neural_external(config, paths, args.architecture)
        elif args.training_metrics:
            result = evaluate_neural_training(config, paths, args.architecture)
        else:
            result = run_neural(config, paths, args.architecture, explain=not args.skip_explanations)
        print(result.to_string(index=False))
    elif args.command == "raw-neural":
        from .raw_neural import evaluate_raw_neural_external, run_raw_neural
        result = evaluate_raw_neural_external(config, paths, args.architecture) if args.external else run_raw_neural(config, paths, args.architecture)
        print(result.to_string(index=False))
    elif args.command == "window-diagnostic":
        from .window_diagnostic import run_window_diagnostic
        result = run_window_diagnostic(
            config,
            paths,
            model=args.model,
            rebuild_features=args.rebuild_features,
            permute_labels=args.permute_labels,
            permutation_repeats=args.permutation_repeats,
        )
        print(result.to_string(index=False))
    elif args.command == "tiny-30s":
        from .tiny_30s import run_tiny_30s
        result = run_tiny_30s(config, paths, args.architecture)
        print(result.to_string(index=False))
    elif args.command == "advanced-30s":
        from .advanced_30s import run_sequence_experiment, run_classical_experiment
        if args.experiment in {"deepset", "bagged-gru"}:
            result = run_sequence_experiment(config, paths, args.experiment, args.repeats, args.external)
        else:
            result = run_classical_experiment(config, paths, args.experiment, args.repeats, args.external)
        print(result.to_string(index=False))
    elif args.command == "stacking-30s":
        from .ensemble_30s import run_stacking
        result = run_stacking(config, paths, args.repeats, args.external)
        print(result.to_string(index=False))
    elif args.command == "ensemble-30s":
        from .ensemble_30s import run_ensemble
        result = run_ensemble(config, paths, args.repeats, args.external)
        print(result.to_string(index=False))
    elif args.command == "refine-30s":
        from .refine_30s import run_refinement
        result = run_refinement(config, paths, repeats=args.repeats)
        print(result.to_string(index=False))
    elif args.command == "top5-30s":
        from .top5_30s import run_top5_30s, run_top5_30s_external
        if args.statistics:
            from .top5_statistics import run_external_statistics
            result = run_external_statistics(config, paths, args.permutations, args.bootstraps)
        elif args.explain:
            from .top5_explain import run_top5_explanations
            result = run_top5_explanations(config, paths)
        else:
            result = run_top5_30s_external(config, paths) if args.external else run_top5_30s(config, paths)
        print(result.to_string(index=False))
    elif args.command == "domain-analysis":
        from .domain_analysis import run_domain_analysis
        result = run_domain_analysis(config, paths, repeats=args.repeats)
        print("\nDomain performance:")
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
