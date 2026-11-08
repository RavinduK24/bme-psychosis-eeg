from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import src.explain as explain_module
from src.config import load_config
from src.evaluation import (
    choose_model,
    evaluate_external,
    feature_stability,
    jaccard_top_k,
    nested_cv_evaluate,
    repeated_subject_splits,
)
from src.explain import heldout_shap
from src.harmonization import CombatHarmonizer
from src.models import (
    BalancedGaussianProcessClassifier,
    BalancedSampleWeightClassifier,
    build_model_registry,
)


def _synthetic():
    rng = np.random.default_rng(2026)
    y = np.tile([0, 1], 20)
    X = pd.DataFrame(rng.normal(size=(40, 8)), columns=[f"F{i}__alpha__rel" for i in range(8)])
    X.iloc[:, 0] += y * 1.5
    metadata = pd.DataFrame(
        {
            "participant_id": [f"sub-{i:03d}" for i in range(40)],
            "cohort": "ds003944",
            "acquisition": np.where(np.arange(40) % 4 == 0, "acquisition_2", "acquisition_1"),
            "age": 20 + rng.normal(size=40),
            "sex": np.where(np.arange(40) % 2, "F", "M"),
        }
    )
    return X, pd.Series(y), metadata


def test_fold_local_balancing_for_gaussian_process_and_weighted_estimators():
    X = np.arange(30, dtype=float).reshape(10, 3)
    y = np.asarray([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    gaussian = BalancedGaussianProcessClassifier(random_state=7, optimizer=None).fit(X, y)
    assert gaussian.training_class_counts_ == {0: 7, 1: 7}
    weighted = BalancedSampleWeightClassifier(LogisticRegression()).fit(X, y)
    totals = list(weighted.sample_weight_class_totals_.values())
    assert totals[0] == pytest.approx(totals[1])


def test_repeated_splits_are_deterministic_and_disjoint():
    X, y, metadata = _synthetic()
    first = repeated_subject_splits(y, metadata["acquisition"], 4, 2, 3)
    second = repeated_subject_splits(y, metadata["acquisition"], 4, 2, 3)
    assert len(first) == 8
    for a, b in zip(first, second):
        assert np.array_equal(a[2], b[2])
        assert np.array_equal(a[3], b[3])
        assert not set(a[2]) & set(a[3])


def test_nested_cv_and_simplicity_selection():
    X, y, metadata = _synthetic()
    config = deepcopy(load_config())
    config["validation"].update({"outer_folds": 4, "outer_repeats": 1, "inner_folds": 3})
    config["models"]["logistic_regression"]["C"] = [1.0]
    registry = build_model_registry(config, include_xgboost=False)
    result = nested_cv_evaluate(
        X, y, metadata, registry, config, model_names=["dummy", "logistic_regression"]
    )
    assert set(result.summary["model"]) == {"dummy", "logistic_regression"}
    assert result.predictions.groupby(["participant_id", "model"]).size().eq(1).all()
    assert choose_model(result.summary, registry, tolerance=1.0) == "logistic_regression"
    fitted = next(item for item in result.fitted_folds if item["model"] == "logistic_regression")
    train = fitted["train_indices"]
    pipeline = fitted["estimator"]
    train_imputed = pipeline.named_steps["imputer"].transform(X.iloc[train])
    assert np.allclose(pipeline.named_steps["scaler"].mean_, train_imputed.mean(axis=0))
    repeated = nested_cv_evaluate(
        X, y, metadata, registry, config, model_names=["logistic_regression"]
    )
    first_scores = result.predictions.loc[result.predictions["model"] == "logistic_regression", "score"]
    assert np.allclose(first_scores, repeated.predictions["score"])


def test_external_guard_rejects_overlap_and_wrong_schema():
    X, y, metadata = _synthetic()
    estimator = LogisticRegression().fit(X, y)
    locked = {
        "estimator": estimator,
        "threshold": 0.5,
        "feature_columns": list(X.columns),
        "development_subject_ids": [metadata.iloc[0]["participant_id"]],
        "external_cohort": "ds003947",
    }
    external_meta = metadata.iloc[:4].copy()
    external_meta["cohort"] = "ds003947"
    with pytest.raises(ValueError, match="leakage"):
        evaluate_external(locked, X.iloc[:4], y.iloc[:4], external_meta)
    external_meta["participant_id"] = [f"external-{i}" for i in range(4)]
    with pytest.raises(ValueError, match="schema"):
        evaluate_external(locked, X.iloc[:4, ::-1], y.iloc[:4], external_meta)


def test_external_evaluation_refuses_missing_lock(tmp_path):
    X, y, metadata = _synthetic()
    external_meta = metadata.iloc[:4].copy()
    external_meta["cohort"] = "ds003947"
    with pytest.raises(FileNotFoundError):
        evaluate_external(tmp_path / "missing.joblib", X.iloc[:4], y.iloc[:4], external_meta)


def test_stability_and_combat_unseen_site_guard():
    assert jaccard_top_k([4, 3, 2, 1], [4, 3, 0, 0], 2) == 1.0
    stable = feature_stability([1, 2, 3], [1, 2, 3], [2])
    assert stable["spearman_rho"] == pytest.approx(1.0)
    harmonizer = CombatHarmonizer()
    train = pd.DataFrame({"acquisition": ["a", "b"], "age": [20, 21], "sex": ["F", "M"]})
    harmonizer._covariates(train, fitting=True)
    unseen = pd.DataFrame({"acquisition": ["c"], "age": [22], "sex": ["F"]})
    with pytest.raises(ValueError, match="unseen"):
        harmonizer._covariates(unseen, fitting=False)


def test_combat_round_trip_when_validation_has_one_known_site():
    rng = np.random.default_rng(17)
    features = rng.normal(size=(20, 6))
    metadata = pd.DataFrame(
        {
            "acquisition": ["a"] * 10 + ["b"] * 10,
            "age": np.arange(20) + 18,
            "sex": ["F", "M"] * 10,
        }
    )
    harmonizer = CombatHarmonizer()
    adjusted = harmonizer.fit_transform(features, metadata)
    single_site = harmonizer.transform(features[:4], metadata.iloc[:4])
    assert adjusted.shape == features.shape
    assert single_site.shape == (4, 6)
    assert np.isfinite(adjusted).all()
    assert np.isfinite(single_site).all()


def test_shap_background_uses_outer_training_rows(monkeypatch):
    X, y, _ = _synthetic()
    folds = [
        {
            "model": "logistic_regression",
            "repeat": 0,
            "fold": 0,
            "estimator": object(),
            "train_indices": np.arange(20, 40),
            "validation_indices": np.arange(0, 20),
        }
    ]
    seen = {}

    def fake_values(estimator, validation, background, **kwargs):
        seen["validation"] = set(validation.index)
        seen["background"] = set(background.index)
        seen["labels"] = np.asarray(kwargs["background_labels"])
        return np.zeros((len(validation), validation.shape[1]), dtype=np.float32)

    monkeypatch.setattr(explain_module, "compute_shap_values", fake_values)
    values, _ = heldout_shap(folds, "logistic_regression", X, y=y)
    assert values.shape == (20, X.shape[1])
    assert not seen["validation"] & seen["background"]
    assert np.array_equal(seen["labels"], np.asarray(y)[20:40])
