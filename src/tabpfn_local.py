"""Local development-only TabPFN entry point. --check fits nothing."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os

import numpy as np
from sklearn.base import clone

from .config import ProjectPaths, config_hash, load_config
from .riemann_baseline import split_plan


def run(config_path, check=False):
    config = load_config(config_path)
    paths = ProjectPaths.from_config(config)
    # Keep checkpoints next to this project's other caches, not in a global cache.
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(paths.cache / "tabpfn"))
    from .additional_baselines import _development, build_tabpfn_pipeline, run_additional_baseline
    from .train import _feature_columns

    table = _development(config, paths)
    columns = _feature_columns(table, "proposal")
    values = table[columns].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("EEG features contain infinity; repair preprocessing first")
    if not np.isfinite(values).any():
        raise ValueError("No usable EEG feature values")
    plan = split_plan(table, config)
    version = importlib.metadata.version("tabpfn")
    if version != "6.4.1":
        raise RuntimeError("Install the pinned release: python -m pip install -r requirements-tabpfn.txt")
    estimator = build_tabpfn_pipeline(len(columns), int(config["project"]["seed"]))
    clone(estimator)  # Verify compatibility with the shared nested-CV evaluator.
    print(f"TabPFN package: {version}; checkpoint: V2; device: CPU; ensemble: 8", flush=True)
    print(f"Development participants: {len(table)}; EEG features: {len(columns)}", flush=True)
    print(f"Cross-validation: {config['validation']['outer_folds']} folds x "
          f"{config['validation']['outer_repeats']} repeats; "
          f"{config['validation']['inner_folds']} inner folds", flush=True)
    print("External cohort is not evaluated. All preprocessing is fitted within training folds.", flush=True)
    if check:
        print("SETUP CHECK PASSED; no model fitted or checkpoint downloaded.")
        return
    directory = paths.results / "baseline_individual/proposal/tabpfn"
    directory.mkdir(parents=True, exist_ok=True)
    table_path = paths.processed / "features_subject.parquet"
    provenance = {"config_hash": config_hash(config), "package_version": version,
                  "checkpoint": "V2", "device": "cpu", "ensemble": 8,
                  "pipeline_revision": 1, "feature_columns": columns,
                  "features_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
                  "participant_ids": table.participant_id.tolist()}
    provenance_path = directory / "input_provenance.json"
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A TabPFN run is already using this folder") from exc
        if provenance_path.exists():
            if json.loads(provenance_path.read_text()) != provenance:
                raise RuntimeError("Saved TabPFN inputs/settings differ; preserve these results and use a new result root")
        elif (directory / "development_complete.json").exists():
            raise RuntimeError("Existing TabPFN results lack provenance; preserve them before running this version")
        provenance_path.write_text(json.dumps(provenance, indent=2))
        plan.to_csv(directory / "split_plan.csv", index=False)
        print("First fit may download the pretrained V2 checkpoint; EEG rows stay local.", flush=True)
        result = run_additional_baseline(config, paths, "tabpfn", feature_set="proposal")
        print(result["summary"].to_string(index=False))
        print(f"TABPFN DEVELOPMENT RUN COMPLETE: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--check", action="store_true", help="Validate inputs and construct estimator; fit nothing")
    args = parser.parse_args()
    try:
        run(args.config, args.check)
    except importlib.metadata.PackageNotFoundError as exc:
        raise SystemExit("TabPFN is not installed. Run: python -m pip install -r requirements-tabpfn.txt") from exc


if __name__ == "__main__":
    main()
