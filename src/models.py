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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted


SCORE_VERSION = "decision_margin_first_v2"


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


class BalancedOversamplingClassifier(ClassifierMixin, BaseEstimator):
    """Fit an estimator after deterministic minority oversampling within a fold."""

    def __init__(self, estimator: Any, *, random_state: int | None = None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "BalancedOversamplingClassifier":
        labels = np.asarray(y)
        classes, counts = np.unique(labels, return_counts=True)
        if len(classes) != 2:
            raise ValueError("Balanced oversampling requires both binary classes")
        rng = np.random.default_rng(self.random_state)
        target = int(counts.max())
        selected_parts = []
        for label, count in zip(classes, counts):
            indices = np.flatnonzero(labels == label)
            if count < target:
                indices = np.concatenate([indices, rng.choice(indices, target - int(count), replace=True)])
            selected_parts.append(indices)
        selected = np.concatenate(selected_parts)
        selected = selected[rng.permutation(len(selected))]
        values = X.iloc[selected] if hasattr(X, "iloc") else np.asarray(X)[selected]
        self.estimator_ = clone(self.estimator).fit(values, labels[selected])
        self.classes_ = self.estimator_.classes_
        self.training_class_counts_ = {
            int(label): int((labels[selected] == label).sum()) for label in classes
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


class FoldLocalLassoSelector(BaseEstimator):
    """Leakage-safe L1 logistic selector for high-dimensional paper features."""

    def __init__(self, C: float = 0.1, *, random_state: int | None = None, tolerance: float = 1e-12):
        self.C = C
        self.random_state = random_state
        self.tolerance = tolerance

    def fit(self, X: Any, y: Any) -> "FoldLocalLassoSelector":
        values = np.asarray(X, dtype=float)
        self.selector_ = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=float(self.C),
            class_weight="balanced",
            random_state=self.random_state,
            max_iter=5000,
        ).fit(values, np.asarray(y))
        coefficients = np.abs(np.asarray(self.selector_.coef_).reshape(-1))
        self.support_mask_ = coefficients > float(self.tolerance)
        if not self.support_mask_.any():
            # The L1 model can be intercept-only at small C. Select a feature
            # using this training fold instead of silently choosing column zero.
            labels = np.asarray(y)
            standardized = values - values.mean(axis=0)
            scale = np.linalg.norm(standardized, axis=0)
            label_centered = (labels == self.selector_.classes_[1]).astype(float)
            label_centered -= label_centered.mean()
            association = np.divide(
                np.abs(standardized.T @ label_centered), scale,
                out=np.zeros(values.shape[1]), where=scale > 0,
            )
            if not np.any(association > 0):
                raise ValueError("L1 selector found no features and no training-fold association")
            self.support_mask_[int(np.argmax(association))] = True
        self.coefficients_ = np.asarray(self.selector_.coef_).reshape(-1)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return np.asarray(X, dtype=float)[:, self.support_mask_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        check_is_fitted(self, "support_mask_")
        return np.flatnonzero(self.support_mask_) if indices else self.support_mask_.copy()


def _scaled_pipeline(model: Any, *, feature_selection: bool = False, seed: int | None = None) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if feature_selection:
        steps.append(("selector", FoldLocalLassoSelector(random_state=seed)))
    steps.append(("model", model))
    return Pipeline(
        steps
    )


def build_model_registry(
    config: Mapping[str, Any], include_xgboost: bool = True, *, feature_selection: bool = False,
    include_paper_models: bool = False,
) -> dict[str, ModelSpec]:
    seed = int(config["project"]["seed"])
    grids = config["models"]
    selector_grid = {"selector__C": list(grids["paper_lasso"]["C"])} if feature_selection else {}
    registry: dict[str, ModelSpec] = {
        "dummy": ModelSpec(
            "dummy",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", DummyClassifier(strategy="stratified", random_state=seed))]),
            {},
            0,
        ),
        "logistic_regression": ModelSpec(
            "logistic_regression",
            _scaled_pipeline(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed), feature_selection=feature_selection, seed=seed),
            {"model__C": list(grids["logistic_regression"]["C"]), **selector_grid},
            1,
        ),
        "linear_svm": ModelSpec(
            "linear_svm",
            _scaled_pipeline(SVC(kernel="linear", class_weight="balanced", probability=True, random_state=seed), feature_selection=feature_selection, seed=seed),
            {"model__C": list(grids["linear_svm"]["C"]), **selector_grid},
            2,
        ),
        "rbf_svm": ModelSpec(
            "rbf_svm",
            _scaled_pipeline(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed), feature_selection=feature_selection, seed=seed),
            {
                "model__C": list(grids["rbf_svm"]["C"]),
                "model__gamma": list(grids["rbf_svm"]["gamma"]),
                **selector_grid,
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
                ), feature_selection=feature_selection, seed=seed
            ),
            {"model__kernel__k2__length_scale": list(grids["gaussian_process"]["length_scale"]), **selector_grid},
            4,
        ),
        "random_forest": ModelSpec(
            "random_forest",
            _scaled_pipeline(
                RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1),
                feature_selection=feature_selection, seed=seed,
            ),
            {
                "model__n_estimators": list(grids["random_forest"]["n_estimators"]),
                "model__max_depth": list(grids["random_forest"]["max_depth"]),
                "model__min_samples_leaf": list(grids["random_forest"]["min_samples_leaf"]),
                **selector_grid,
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
            _scaled_pipeline(
                BalancedSampleWeightClassifier(
                    XGBClassifier(
                        objective="binary:logistic", eval_metric="logloss", random_state=seed, n_jobs=1,
                        subsample=float(xgb["subsample"]), colsample_bytree=float(xgb["colsample_bytree"]),
                    )
                ), feature_selection=feature_selection, seed=seed,
            ),
            {
                "model__estimator__n_estimators": list(xgb["n_estimators"]),
                "model__estimator__max_depth": list(xgb["max_depth"]),
                "model__estimator__learning_rate": list(xgb["learning_rate"]),
                **selector_grid,
            },
            6,
        )
    if include_paper_models:
        registry["paper_svm"] = ModelSpec(
            "paper_svm",
            _scaled_pipeline(
                SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
                feature_selection=feature_selection, seed=seed,
            ),
            {
                "model__C": [0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", 0.1, 0.01, 0.001],
                **selector_grid,
            },
            7,
        )
        registry["paper_ann"] = ModelSpec(
            "paper_ann",
            _scaled_pipeline(
                BalancedOversamplingClassifier(
                    MLPClassifier(
                        activation="logistic",
                        solver="adam",
                        max_iter=1000,
                        early_stopping=True,
                        validation_fraction=0.2,
                        n_iter_no_change=30,
                        random_state=seed,
                    ),
                    random_state=seed,
                ),
                feature_selection=feature_selection, seed=seed,
            ),
            {
                "model__estimator__hidden_layer_sizes": [(16,), (32,), (32, 16)],
                "model__estimator__alpha": [0.0001, 0.001, 0.01],
                "model__estimator__learning_rate_init": [0.001],
                **selector_grid,
            },
            8,
        )
    return registry


def continuous_scores(estimator: Any, X: Any) -> np.ndarray:
    # GridSearchCV's roc_auc scorer uses the decision margin when available.
    # SVC probabilities have an additional calibration fit and can even reverse
    # the ranking on small folds; use the same score for all AUROC evaluations.
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float)
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1]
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
