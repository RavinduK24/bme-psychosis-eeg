"""Synthetic checks only; these never train on the user's participants."""
import importlib.util
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.evaluation import nested_cv_evaluate
from src.models import ModelSpec
from src.riemann_baseline import (CovarianceTangentSpace, FilterBankTangentSpace,
                                  model_spec, participant_covariance, participant_filter_bank)


class RiemannBaselineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(52)

    def test_shrinkage_handles_average_reference_and_equal_window_pooling(self):
        x = self.rng.normal(size=(4, 5, 100)) * 1e-6
        x -= x.mean(axis=1, keepdims=True)
        covariance = participant_covariance(x)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(), 0)
        individual = np.mean([participant_covariance(np.repeat(w[None], 2, axis=0)) for w in x], axis=0)
        np.testing.assert_allclose(covariance, individual)

    def test_rejects_invalid_waveforms(self):
        with self.assertRaises(ValueError):
            participant_covariance(np.full((2, 5, 100), np.nan))
        with self.assertRaises(ValueError):
            participant_covariance(np.zeros((2, 5, 100)))

    @unittest.skipUnless(importlib.util.find_spec("pyriemann"),
                         "optional pyriemann dependency is not installed")
    def test_heldout_batch_cannot_change_reference_or_prediction_features(self):
        a = self.rng.normal(size=(10, 5, 5))
        matrices = a @ a.transpose(0, 2, 1) + np.eye(5)
        rows = matrices.reshape(10, -1)
        transformer = CovarianceTangentSpace().fit(rows[:8])
        reference = transformer.tangent_.reference_.copy()
        alone = transformer.transform(rows[8:9])
        together = transformer.transform(rows[8:])[:1]
        np.testing.assert_allclose(alone, together)
        np.testing.assert_array_equal(reference, transformer.tangent_.reference_)
        self.assertEqual(alone.shape, (1, 15))

    @unittest.skipUnless(importlib.util.find_spec("pyriemann"),
                         "optional pyriemann dependency is not installed")
    def test_pipeline_clones_and_predicts_synthetic_subjects(self):
        a = self.rng.normal(size=(12, 5, 5))
        rows = (a @ a.transpose(0, 2, 1) + np.eye(5)).reshape(12, -1)
        estimator = clone(model_spec(2026).estimator)
        estimator.fit(rows[:10], np.arange(10) % 2)
        probabilities = estimator.predict_proba(rows[10:])
        self.assertEqual(probabilities.shape, (2, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    @unittest.skipUnless(importlib.util.find_spec("pyriemann"),
                         "optional pyriemann dependency is not installed")
    def test_existing_nested_evaluator_accepts_covariance_pipeline(self):
        a = self.rng.normal(size=(20, 3, 3))
        X = pd.DataFrame((a @ a.transpose(0, 2, 1) + np.eye(3)).reshape(20, -1))
        y = np.arange(20) % 2
        metadata = pd.DataFrame({"participant_id": [f"synthetic-{i}" for i in range(20)],
                                 "acquisition": ["acquisition_1"] * 20})
        spec = model_spec(2026)
        registry = {spec.name: ModelSpec(spec.name, spec.estimator, {"model__C": [0.1]}, 1)}
        config = {"project": {"seed": 2026}, "validation": {
            "outer_folds": 2, "outer_repeats": 2, "inner_folds": 2, "n_jobs": 1}}
        result = nested_cv_evaluate(X, y, metadata, registry, config, retain_fitted_folds=False)
        self.assertEqual(len(result.predictions), 40)
        self.assertTrue((result.predictions.groupby("participant_id").size() == 2).all())
        self.assertTrue(np.isfinite(result.summary.roc_auc).all())

    def test_filter_bank_preserves_alpha_signal_and_positive_definiteness(self):
        times = np.arange(1250) / 250
        x = self.rng.normal(size=(3, 5, 1250)) * 0.1e-6
        x += self.rng.normal(size=(3, 5, 1)) * np.sin(2 * np.pi * 10 * times) * 3e-6
        x -= x.mean(axis=1, keepdims=True)
        covariance = participant_filter_bank(x, 250)
        self.assertEqual(covariance.shape, (4, 5, 5))
        self.assertTrue((np.linalg.eigvalsh(covariance) > 0).all())
        powers = np.trace(covariance, axis1=1, axis2=2)
        self.assertGreater(powers[2], 5 * max(powers[0], powers[1], powers[3]))

    @unittest.skipUnless(importlib.util.find_spec("pyriemann"),
                         "optional pyriemann dependency is not installed")
    def test_filter_bank_references_stay_training_only_and_pipeline_clones(self):
        a = self.rng.normal(size=(12, 4, 3, 3))
        rows = (a @ a.transpose(0, 1, 3, 2) + np.eye(3)).reshape(12, -1)
        transformer = FilterBankTangentSpace().fit(rows[:10])
        references = [t.tangent_.reference_.copy() for t in transformer.transforms_]
        np.testing.assert_allclose(transformer.transform(rows[10:11]),
                                   transformer.transform(rows[10:])[:1])
        for reference, fitted in zip(references, transformer.transforms_):
            np.testing.assert_array_equal(reference, fitted.tangent_.reference_)
        self.assertEqual(transformer.transform(rows[10:]).shape, (2, 24))
        estimator = clone(model_spec(2026, filter_bank=True).estimator)
        estimator.fit(rows[:10], np.arange(10) % 2)
        self.assertTrue(np.isfinite(estimator.predict_proba(rows[10:])).all())


if __name__ == "__main__":
    unittest.main()
