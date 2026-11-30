"""Verify setup and fold-local data handling without downloading/fitting TabPFN."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier

from src.additional_baselines import build_tabpfn_pipeline
from src.tabpfn_local import run


class TabPFNLocalTests(unittest.TestCase):
    def test_actual_v2_constructor_clones_without_loading_weights(self):
        pipeline = build_tabpfn_pipeline(500, 2026)
        classifier = clone(pipeline).named_steps["model"]
        self.assertTrue(is_classifier(classifier))
        self.assertEqual(classifier.device, "cpu")
        self.assertEqual(classifier.n_estimators, 8)
        self.assertEqual(classifier.random_state, 2026)
        self.assertNotEqual(classifier.model_path, "auto")
        self.assertFalse(hasattr(classifier, "models_"))

    def test_imputer_uses_training_values_and_preserves_empty_columns(self):
        preprocessing = build_tabpfn_pipeline(3, 2026)[:-1]
        train = np.array([[1, 2, np.nan], [3, 4, np.nan], [5, 6, np.nan]])
        preprocessing.fit(train)
        heldout = np.array([[np.nan, 1000, 9]])
        transformed = preprocessing.transform(heldout)
        self.assertEqual(transformed.shape, (1, 3))
        self.assertEqual(transformed[0, 0], 3)
        np.testing.assert_array_equal(preprocessing.named_steps["imputer"].statistics_, [3, 4, 0])

    def test_large_feature_selector_does_not_refit_on_heldout_rows(self):
        rng = np.random.default_rng(2026)
        X = rng.normal(size=(12, 505))
        y = np.arange(12) % 2
        preprocessing = build_tabpfn_pipeline(505, 2026)[:-1].fit(X, y)
        support = preprocessing.named_steps["selector"].get_support().copy()
        transformed = preprocessing.transform(rng.normal(size=(3, 505)) * 100)
        self.assertEqual(transformed.shape, (3, 500))
        np.testing.assert_array_equal(support, preprocessing.named_steps["selector"].get_support())

    def test_check_command_never_calls_evaluation(self):
        table = pd.DataFrame({"Fp1__alpha__rel": [0.2, 0.3]})
        with (
            patch("src.additional_baselines._development", return_value=table),
            patch("src.train._feature_columns", return_value=list(table.columns)),
            patch("src.tabpfn_local.split_plan") as make_plan,
            patch("src.additional_baselines.run_additional_baseline") as evaluate,
            patch("src.tabpfn_local.importlib.metadata.version", return_value="6.4.1"),
        ):
            run("configs/local.example.yaml", check=True)
            make_plan.assert_called_once()
            evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
