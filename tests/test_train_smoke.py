from copy import deepcopy

import numpy as np
import pandas as pd

from src.config import ProjectPaths, load_config
from src.train import run_baseline_model, run_baselines, run_external_validation


def test_synthetic_baseline_and_external_smoke(tmp_path):
    config = deepcopy(load_config())
    config["validation"].update(
        {
            "outer_folds": 4,
            "outer_repeats": 1,
            "inner_folds": 2,
            "bootstrap_resamples": 20,
            "permutation_resamples": 50,
            "top_k": [2, 4],
        }
    )
    config["datasets"]["development"]["expected_subjects"] = 40
    config["datasets"]["external"]["expected_subjects"] = 20
    config["models"]["logistic_regression"]["C"] = [1.0]
    config["models"]["linear_svm"]["C"] = [1.0]
    config["models"]["rbf_svm"].update({"C": [1.0], "gamma": ["scale"]})
    config["models"]["gaussian_process"]["length_scale"] = [1.0]
    config["models"]["random_forest"].update(
        {"n_estimators": [10], "max_depth": [3], "min_samples_leaf": [2]}
    )
    config["models"]["xgboost"].update(
        {"n_estimators": [5], "max_depth": [2], "learning_rate": [0.1]}
    )
    paths = ProjectPaths.from_config(config, tmp_path).create()
    rng = np.random.default_rng(2026)
    bands = ["delta", "theta", "alpha", "beta"]
    relative = [f"{channel}__{band}__rel" for channel in ("Fz", "Cz") for band in bands]
    absolute = [name.replace("__rel", "__logabs") for name in relative]
    rows = []
    for cohort, count in (("ds003944", 40), ("ds003947", 20)):
        labels = np.tile([0, 1], count // 2)
        for index, label in enumerate(labels):
            values = rng.normal(scale=0.25, size=len(relative))
            values[0] += 2.0 * label
            row = {
                "participant_id": f"{cohort}-sub-{index:03d}",
                "cohort": cohort,
                "role": "development" if cohort == "ds003944" else "external",
                "label": int(label),
                "diagnosis": "Psychosis" if label else "Control",
                "acquisition": "acquisition_2"
                if cohort == "ds003947" or index % 4 == 0
                else "acquisition_1",
                "age": 18 + index / 3,
                "sex": "F" if index % 2 else "M",
                "medication_cpz": 100.0 + index if label else np.nan,
                "qc_pass": True,
                "exclusion_reason": "",
                "artifact_path": "synthetic",
                "n_valid_windows": 40,
            }
            row.update(dict(zip(relative, values)))
            row.update(dict(zip(absolute, np.log10(np.abs(values) + 1.0))))
            rows.append(row)
    pd.DataFrame(rows).to_parquet(paths.processed / "features_subject.parquet", index=False)

    individual = run_baseline_model(config, paths, "dummy", feature_set="relative")
    assert individual["status"] == "complete"
    assert individual["summary"].iloc[0]["model"] == "dummy"
    assert (individual["baseline_dir"] / "development_complete.json").exists()
    repeated_individual = run_baseline_model(config, paths, "dummy", feature_set="relative")
    assert repeated_individual["status"] == "already_complete"

    baseline = run_baselines(
        config,
        paths,
        feature_set="relative",
        include_shap=False,
        include_ablations=False,
    )
    assert set(baseline["summary"]["model"]) == {
        "dummy",
        "logistic_regression",
        "linear_svm",
        "rbf_svm",
        "gaussian_process",
        "random_forest",
        "xgboost",
    }
    external = run_external_validation(config, paths, feature_set="relative")
    assert external["status"] == "complete"
    assert (external["external_dir"] / "bootstrap_samples.parquet").exists()
    assert (external["external_dir"] / "evaluation_complete.json").exists()
    repeated = run_external_validation(config, paths, feature_set="relative")
    assert repeated["status"] == "already_complete"
