"""Controlled nested GP search; external scoring is an explicit second command."""
import argparse
import json

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, Matern
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ProjectPaths, load_config, config_hash
from .evaluation import (nested_cv_evaluate, fit_locked_model, evaluate_external,
                         bootstrap_oof_predictions, stratified_bootstrap_ci)
from .models import BalancedGaussianProcessClassifier, ModelSpec
from .train import _feature_columns, _require_processed_coverage, _save_nested_result


def specification(seed):
    kernels = [ConstantKernel(a, "fixed") * kernel(l, length_scale_bounds="fixed")
               for a in (0.1, 1.0)
               for l in (1.0, 10.0)
               for kernel in (RBF, lambda x, **kw: Matern(x, nu=1.5, **kw),
                              lambda x, **kw: Matern(x, nu=2.5, **kw))]
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("pca", "passthrough"),
                         ("model", GaussianProcessClassifier(random_state=seed, optimizer=None))])
    grid = {"pca": ["passthrough", PCA(n_components=5, svd_solver="full"),
                     PCA(n_components=10, svd_solver="full")],
            "model": [GaussianProcessClassifier(random_state=seed, optimizer=None),
                      BalancedGaussianProcessClassifier(random_state=seed, optimizer=None)],
            "model__kernel": kernels}
    return ModelSpec("gp_tuned", pipeline, grid, 0)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=["development", "external"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = ProjectPaths.from_config(config, args.root)
    directory = paths.results / "gp_tuned_v1"
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "config.json"
    if snapshot.exists() and config_hash(json.loads(snapshot.read_text())) != config_hash(config):
        raise ValueError("Existing GP run has different settings")
    snapshot.write_text(json.dumps(config, indent=2))
    table = pd.read_parquet(paths.processed / "features_subject.parquet")
    role = "development" if args.stage == "development" else "external"
    _require_processed_coverage(table, config, [role])
    frame = table.loc[(table.cohort == config["datasets"][role]["openneuro_id"]) & table.qc_pass.astype(bool)].reset_index(drop=True)
    columns = _feature_columns(frame, "proposal")
    X, y = frame[columns], frame.label.astype(int)
    lock = directory / "locked.joblib"
    if args.stage == "development":
        if (directory / "development_complete.json").exists():
            print(pd.read_csv(directory / "model_summary.csv").to_string(index=False))
            return
        spec = specification(config["project"]["seed"])
        print("144 configurations per inner search; cohort 1 only", flush=True)
        result = nested_cv_evaluate(X, y, frame, {"gp_tuned": spec}, config)
        _save_nested_result(result, directory)
        draws = bootstrap_oof_predictions(result.predictions, config["validation"]["bootstrap_resamples"], config["project"]["seed"])
        draws.to_parquet(directory / "bootstrap.parquet", index=False)
        draws.drop(columns="bootstrap_draw").quantile([.025, .975]).T.to_csv(directory / "intervals.csv")
        fit_locked_model("gp_tuned", spec, X, y, frame, config, lock)
        (directory / "development_complete.json").write_text(json.dumps({"config_hash": config_hash(config)}))
        print(result.summary.to_string(index=False))
    else:
        if not (directory / "development_complete.json").exists():
            raise RuntimeError("Finish development before external evaluation")
        output = directory / "external_metrics.csv"
        if output.exists():
            print(pd.read_csv(output).to_string(index=False))
            return
        metrics, predictions = evaluate_external(lock, X, y, frame)
        predictions.to_parquet(directory / "external_predictions.parquet", index=False)
        stratified_bootstrap_ci(y, predictions.score, metrics["threshold"],
                                config["validation"]["bootstrap_resamples"], config["project"]["seed"]).to_csv(directory / "external_intervals.csv")
        pd.DataFrame([metrics]).to_csv(output, index=False)
        print(pd.DataFrame([metrics]).to_string(index=False))


if __name__ == "__main__":
    main()
