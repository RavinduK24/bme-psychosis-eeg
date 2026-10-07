"""Train-only ComBat wrapper for acquisition-batch sensitivity analyses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class CombatHarmonizer:
    """Fit ComBat on training data and apply it only to known acquisition sites."""

    model_: dict | None = None
    age_median_: float | None = None
    sex_levels_: list[str] = field(default_factory=list)
    sites_: set[str] = field(default_factory=set)
    feature_mean_: np.ndarray | None = None

    def _covariates(self, metadata: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        required = {"acquisition", "age", "sex"}
        missing = required - set(metadata.columns)
        if missing:
            raise ValueError(f"ComBat metadata lacks {sorted(missing)}")
        sites = metadata["acquisition"].astype(str)
        if fitting:
            self.sites_ = set(sites)
            age = pd.to_numeric(metadata["age"], errors="coerce")
            self.age_median_ = float(age.median()) if age.notna().any() else 0.0
            self.sex_levels_ = sorted(metadata["sex"].fillna("missing").astype(str).unique())
        unknown = set(sites) - self.sites_
        if unknown:
            raise ValueError(f"Cannot apply ComBat to unseen acquisition sites: {sorted(unknown)}")
        age = pd.to_numeric(metadata["age"], errors="coerce").fillna(self.age_median_)
        sex = metadata["sex"].fillna("missing").astype(str)
        sex_map = {level: index for index, level in enumerate(self.sex_levels_)}
        sex_numeric = sex.map(sex_map).fillna(-1).astype(float)
        return pd.DataFrame({"SITE": sites.to_numpy(), "AGE": age.to_numpy(), "SEX": sex_numeric.to_numpy()})

    def fit_transform(self, X: np.ndarray, metadata: pd.DataFrame) -> np.ndarray:
        try:
            from neuroHarmonize import harmonizationLearn
        except ImportError as error:
            raise RuntimeError("Install neuroHarmonize to run the ComBat sensitivity analysis") from error
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[0] != len(metadata):
            raise ValueError("ComBat features must be a 2D array aligned with metadata rows")
        self.feature_mean_ = np.nanmean(values, axis=0)
        covariates = self._covariates(metadata.reset_index(drop=True), fitting=True)
        self.model_, adjusted = harmonizationLearn(values, covariates)
        return np.asarray(adjusted, dtype=float)

    def transform(self, X: np.ndarray, metadata: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ComBat harmonizer has not been fitted")
        from neuroHarmonize import harmonizationApply

        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[0] != len(metadata):
            raise ValueError("ComBat features must be a 2D array aligned with metadata rows")
        if self.feature_mean_ is None or values.shape[1] != len(self.feature_mean_):
            raise ValueError("ComBat feature schema does not match its fitted schema")
        covariates = self._covariates(metadata.reset_index(drop=True), fitting=False)

        # neuroHarmonize constructs its application design matrix from the sites
        # present in the new batch. If a validation fold contains only one of the
        # fitted sites, its matrix loses a column and cannot be multiplied by the
        # fitted coefficients. Add one inert row for each absent fitted site and
        # discard those rows after applying the frozen model. No parameters are
        # learned from the validation data.
        fitted_sites = [str(site) for site in self.model_["SITE_labels"]]
        present_sites = set(covariates["SITE"].astype(str))
        missing_sites = [site for site in fitted_sites if site not in present_sites]
        original_rows = len(values)
        if missing_sites:
            padding_covariates = pd.DataFrame(
                {
                    "SITE": missing_sites,
                    "AGE": [float(self.age_median_)] * len(missing_sites),
                    "SEX": [0.0] * len(missing_sites),
                }
            )
            covariates = pd.concat([covariates, padding_covariates], ignore_index=True)
            padding_values = np.repeat(self.feature_mean_[None, :], len(missing_sites), axis=0)
            values = np.vstack([values, padding_values])
        adjusted = harmonizationApply(values, covariates, self.model_)
        return np.asarray(adjusted[:original_rows], dtype=float)
