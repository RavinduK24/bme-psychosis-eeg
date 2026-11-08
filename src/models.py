"""Small, prespecified classical baseline registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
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
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Pipeline
    parameter_grid: dict[str, list[Any]]
    complexity_rank: int


class BalancedSampleWeightClassifier(ClassifierMixin, BaseEstimator):
    """Fit an estimator with class-balanced weights from the current fold only."""

    def __init__(self, estimator: Any):
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> "BalancedSampleWeightClassifier":
        labels = np.asarray(y)
        weights = compute_sample_weight(class_weight="balanced", y=labels)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, labels, sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        self.sample_weight_class_totals_ = {
            int(label): float(weights[labels == label].sum()) for label in np.unique(labels)
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


class BalancedGaussianProcessClassifier(ClassifierMixin, BaseEstimator):
    """Gaussian process fitted after deterministic within-fold oversampling."""

    def __init__(
        self,
        kernel: Any = None,
        *,
        random_state: int | None = None,
        optimizer: Any = "fmin_l_bfgs_b",
        n_restarts_optimizer: int = 0,
        max_iter_predict: int = 100,
    ):
        self.kernel = kernel
        self.random_state = random_state
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.max_iter_predict = max_iter_predict

    def fit(self, X: Any, y: Any) -> "BalancedGaussianProcessClassifier":
        labels = np.asarray(y)
        classes, counts = np.unique(labels, return_counts=True)
        if len(classes) != 2:
            raise ValueError("Balanced Gaussian process requires both binary classes")
        rng = np.random.default_rng(self.random_state)
        target = int(counts.max())
        balanced_indices = []
        for label, count in zip(classes, counts):
            indices = np.flatnonzero(labels == label)
            if count < target:
                indices = np.concatenate([indices, rng.choice(indices, target - int(count), replace=True)])
            balanced_indices.append(indices)
        selected = np.concatenate(balanced_indices)
        selected = selected[rng.permutation(len(selected))]
        values = X.iloc[selected] if hasattr(X, "iloc") else np.asarray(X)[selected]
        balanced_labels = labels[selected]
        self.estimator_ = GaussianProcessClassifier(
            kernel=self.kernel,
            random_state=self.random_state,
            optimizer=self.optimizer,
            n_restarts_optimizer=self.n_restarts_optimizer,
            max_iter_predict=self.max_iter_predict,
        ).fit(values, balanced_labels)
        self.classes_ = self.estimator_.classes_
        self.training_class_counts_ = {
            int(label): int((balanced_labels == label).sum()) for label in classes
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)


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
                BalancedGaussianProcessClassifier(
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
                        BalancedSampleWeightClassifier(
                            XGBClassifier(
                                objective="binary:logistic",
                                eval_metric="logloss",
                                random_state=seed,
                                n_jobs=1,
                                subsample=float(xgb["subsample"]),
                                colsample_bytree=float(xgb["colsample_bytree"]),
                            )
                        ),
                    ),
                ]
            ),
            {
                "model__estimator__n_estimators": list(xgb["n_estimators"]),
                "model__estimator__max_depth": list(xgb["max_depth"]),
                "model__estimator__learning_rate": list(xgb["learning_rate"]),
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
