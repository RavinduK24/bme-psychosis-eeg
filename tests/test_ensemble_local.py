import unittest

import numpy as np
import pandas as pd

from src.ensemble_local import combine_predictions, summarize


class FixedEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.gp = pd.DataFrame({"participant_id": ["a", "b", "c", "d"], "repeat": [0]*4,
            "fold": [0, 0, 1, 1], "label": [0, 1, 0, 1], "score": [0.2, 0.8, 0.4, 0.6],
            "fold_threshold": [0.6, 0.6, 0.5, 0.5]})
        self.riemann = self.gp.copy()
        self.riemann["score"] = [0.4, 0.6, 0.2, 0.8]
        self.riemann["fold_threshold"] = [0.4]*4

    def test_alignment_and_fixed_arithmetic(self):
        result = combine_predictions(self.gp, self.riemann.iloc[::-1])
        np.testing.assert_allclose(result.score, [0.3, 0.7, 0.3, 0.7])
        np.testing.assert_allclose(result.fold_threshold, [0.5, 0.5, 0.45, 0.45])
        self.assertEqual(summarize(result, "test")["roc_auc"], 1)

    def test_labels_cannot_change_combined_scores_or_thresholds(self):
        original = combine_predictions(self.gp, self.riemann)
        self.gp["label"] = 1 - self.gp.label
        self.riemann["label"] = 1 - self.riemann.label
        changed = combine_predictions(self.gp, self.riemann)
        np.testing.assert_array_equal(original.score, changed.score)
        np.testing.assert_array_equal(original.fold_threshold, changed.fold_threshold)

    def test_rejects_missing_duplicate_or_misaligned_predictions(self):
        for broken in [self.riemann.iloc[:-1], pd.concat([self.riemann, self.riemann.iloc[:1]])]:
            with self.assertRaises(ValueError):
                combine_predictions(self.gp, broken)
        changed = self.riemann.copy()
        changed.loc[0, "label"] = 1
        with self.assertRaises(ValueError):
            combine_predictions(self.gp, changed)

    def test_rejects_invalid_probability(self):
        self.riemann.loc[0, "score"] = np.nan
        with self.assertRaises(ValueError):
            combine_predictions(self.gp, self.riemann)


if __name__ == "__main__":
    unittest.main()
