"""Synthetic checks; never fit or evaluate the user's cohort models."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.config import ProjectPaths, config_hash
from src.external_top5 import METHODS, prepare, report, validate_lock


class ExternalTopFiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = {"project": {"seed": 2026, "drive_root": str(self.root), "feature_version": "test"},
                       "neural": {"run_name": "test"}, "validation": {"bootstrap_resamples": 20}}
        self.paths = ProjectPaths.from_config(self.config)
        self.meta = pd.DataFrame({"participant_id": ["dev-a", "dev-b"], "label": [0, 1],
                                  "cohort": ["ds003944"]*2, "acquisition": ["a"]*2})
        self.output = self.root / "external"
        self.output.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_rejects_changed_training_ids_config_and_invalid_threshold(self):
        lock = {"config_hash": config_hash(self.config), "threshold": 0.4,
                "development_subject_ids": ["dev-a", "dev-b"]}
        validate_lock(lock, self.config, ["dev-a", "dev-b"], "test")
        for changes in ({"threshold": np.nan}, {"threshold": 2},
                        {"config_hash": "changed"}, {"development_subject_ids": ["external-a"]}):
            with self.assertRaises(ValueError):
                validate_lock({**lock, **changes}, self.config, ["dev-a", "dev-b"], "test")

    def test_freezes_both_cohort_one_fits_and_fixed_ensemble_before_manifest(self):
        gp_source = self.paths.results / "baseline/proposal/locked_gaussian_process.joblib"
        gp_source.parent.mkdir(parents=True)
        gp_source.write_bytes(b"synthetic GP source")
        gnn_source = self.paths.results / "neural/test/gnn/locked.pt"
        gnn_source.parent.mkdir(parents=True)
        gnn_source.write_bytes(b"synthetic GNN source")
        X = pd.DataFrame(np.tile(np.eye(2).reshape(1, -1), (2, 1)))
        matrices = {"riemann_lr": X, "filter_bank_riemann_lr": X}
        thresholds = {"riemann_lr": 0.4, "filter_bank_riemann_lr": 0.3}
        provenance = {"ids": self.meta.participant_id.tolist()}
        inputs = self.meta, matrices, thresholds, {"threshold": 0.6}, {"threshold": 0.7}, provenance

        def fake_fit(name, spec, features, labels, meta, config, destination, threshold):
            self.assertEqual(set(meta.cohort), {"ds003944"})
            self.assertFalse((self.output / "frozen/manifest.json").exists())
            locked = {"config_hash": config_hash(config), "development_subject_ids": meta.participant_id.tolist(),
                      "feature_columns": list(features.columns), "threshold": threshold}
            joblib.dump(locked, destination)
            return locked

        package_versions = {"scikit-learn": "test", "pyriemann": "test",
                            "numpy": "test", "torch": "test"}
        with (patch("src.external_top5.fit_locked_model", side_effect=fake_fit) as fitting,
              patch("src.external_top5.importlib.metadata.version",
                    side_effect=lambda name: package_versions[name])):
            manifest = prepare(self.config, self.paths, self.output, inputs)
            self.assertEqual(fitting.call_count, 2)
        self.assertEqual(manifest["thresholds"][METHODS[0]], 0.5)
        self.assertEqual(len(manifest["locks"]), 4)
        with (patch("src.external_top5.fit_locked_model") as fitting,
              patch("src.external_top5.importlib.metadata.version",
                    side_effect=lambda name: package_versions[name])):
            prepare(self.config, self.paths, self.output, inputs)
            fitting.assert_not_called()
        (self.output / "frozen/gnn.pt").write_bytes(b"changed")
        with self.assertRaises(RuntimeError):
            prepare(self.config, self.paths, self.output, inputs)

    def test_changed_preparation_inputs_cannot_reuse_partial_fits(self):
        frozen = self.output / "frozen"
        frozen.mkdir()
        (frozen / "preparation_inputs.json").write_text(json.dumps({"source": "old"}))
        inputs = self.meta, {}, {}, {}, {}, {"source": "new"}
        with self.assertRaises(RuntimeError):
            prepare(self.config, self.paths, self.output, inputs)

    def test_reports_all_five_at_frozen_thresholds_and_reuses_completed_report(self):
        frames = []
        for name in METHODS:
            frames.append(pd.DataFrame({"model": [name]*4,
                "participant_id": ["external-a", "external-b", "external-c", "external-d"],
                "label": [0, 0, 1, 1], "score": [0.1, 0.2, 0.8, 0.9], "threshold": [0.5]*4}))
        with contextlib.redirect_stdout(io.StringIO()):
            report(self.config, self.output, pd.concat(frames))
        summary = pd.read_csv(self.output / "model_summary.csv")
        self.assertEqual(summary.model.tolist(), list(METHODS))
        self.assertEqual(summary.role.tolist(), ["primary"] + ["comparison"]*4)
        self.assertTrue((summary.roc_auc == 1).all())
        with patch("src.external_top5.stratified_bootstrap_metrics") as bootstrap:
            with contextlib.redirect_stdout(io.StringIO()):
                report(self.config, self.output, pd.concat(frames))
            bootstrap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
