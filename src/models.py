"""Small, prespecified classical baseline registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Pipeline
    parameter_grid: dict[str, list[Any]]
    complexity_rank: int


def _scaled_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def build_model_registry(config: Mapping[str, Any], include_xgboost: bool = True) -> dict[str, ModelSpec]:
    seed = int(config["project"]["seed"])
    grids = config["models"]
    registry: dict[str, ModelSpec] = {
        "dummy": ModelSpec(
            "dummy",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", DummyClassifier(strategy="stratified", random_state=seed))]),
            {},
            0,
        ),
        "logistic_regression": ModelSpec(
            "logistic_regression",
            _scaled_pipeline(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
            {"model__C": list(grids["logistic_regression"]["C"])},
            1,
        ),
        "linear_svm": ModelSpec(
            "linear_svm",
            _scaled_pipeline(SVC(kernel="linear", class_weight="balanced", probability=True, random_state=seed)),
            {"model__C": list(grids["linear_svm"]["C"])},
            2,
        ),
        "rbf_svm": ModelSpec(
            "rbf_svm",
            _scaled_pipeline(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed)),
            {
                "model__C": list(grids["rbf_svm"]["C"]),
                "model__gamma": list(grids["rbf_svm"]["gamma"]),
            },
            3,
        ),
        "gaussian_process": ModelSpec(
            "gaussian_process",
            _scaled_pipeline(
                GaussianProcessClassifier(
                    kernel=ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(1.0),
                    random_state=seed,
                    n_restarts_optimizer=0,
                    optimizer=None,
                    max_iter_predict=200,
                )
            ),
            {"model__kernel__k2__length_scale": list(grids["gaussian_process"]["length_scale"])},
            4,
        ),
        "random_forest": ModelSpec(
            "random_forest",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=seed,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": list(grids["random_forest"]["n_estimators"]),
                "model__max_depth": list(grids["random_forest"]["max_depth"]),
                "model__min_samples_leaf": list(grids["random_forest"]["min_samples_leaf"]),
            },
            5,
        ),
    }
    if include_xgboost:
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise RuntimeError("Install xgboost or call build_model_registry(..., include_xgboost=False)") from error
        xgb = grids["xgboost"]
        registry["xgboost"] = ModelSpec(
            "xgboost",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        XGBClassifier(
                            objective="binary:logistic",
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=1,
                            subsample=float(xgb["subsample"]),
                            colsample_bytree=float(xgb["colsample_bytree"]),
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": list(xgb["n_estimators"]),
                "model__max_depth": list(xgb["max_depth"]),
                "model__learning_rate": list(xgb["learning_rate"]),
            },
            6,
        )
    return registry


def continuous_scores(estimator: Any, X: Any) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1]
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float)
    return np.asarray(estimator.predict(X), dtype=float)


def demographic_pipeline(seed: int = 2026) -> Pipeline:
    """Age/sex-only confounding comparator."""
    transformer = ColumnTransformer(
        [
            ("age", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age"]),
            ("sex", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["sex"]),
        ]
    )
    return Pipeline(
        [
            ("features", transformer),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
        ]
    )


def eeg_demographic_pipeline(eeg_columns: list[str], seed: int = 2026) -> Pipeline:
    """Logistic comparator that adds age and sex to the EEG feature table."""
    numeric = list(eeg_columns) + ["age"]
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
            (
                "sex",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                ["sex"],
            ),
        ]
    )
    return Pipeline(
        [
            ("features", transformer),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
        ]
    )
