"""Freeze a study comparison, then collect its final tables and figures."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay
from scipy.stats import spearmanr
from .evaluation import paired_bootstrap_difference, holm_adjust


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_comparison(config, paths, feature_set="proposal"):
    """Select using development AUC only and fingerprint every prespecified lock."""
    from .neural import ARCHITECTURES, _directory
    baseline = paths.results / "baseline" / feature_set
    if not (baseline / "development_complete.json").exists():
        raise RuntimeError("Finish the baseline notebook, including its sensitivity analyses, first")
    tables = [pd.read_csv(baseline / "model_summary.csv")]
    files = list(baseline.glob("locked_*.joblib"))
    oof = pd.read_parquet(baseline / "oof_predictions.parquet")
    ids = set(oof.participant_id)
    for name in ARCHITECTURES:
        directory = _directory(paths, config, name)
        if not (directory / "development_complete.json").exists():
            raise RuntimeError(f"Finish development training for {name}")
        tables.append(pd.read_csv(directory / "summary.csv"))
        files.append(directory / "locked.pt")
        other = pd.read_parquet(directory / "oof_predictions.parquet")
        if set(other.participant_id) != ids:
            raise ValueError("Models used different development participants")
        expected = oof[["participant_id", "label", "repeat", "fold"]].drop_duplicates().sort_values(["participant_id", "repeat", "fold"]).reset_index(drop=True)
        observed = other[["participant_id", "label", "repeat", "fold"]].sort_values(["participant_id", "repeat", "fold"]).reset_index(drop=True)
        if not expected.equals(observed):
            raise ValueError("Models must use the same participant folds and labels")
    summary = pd.concat(tables, ignore_index=True)
    ranks = ["logistic_regression", "linear_svm", "rbf_svm", "gaussian_process", "random_forest", "xgboost", "gru", "gnn", "gnn_gru"]
    eligible = summary.loc[summary.model != "dummy"]
    eligible = eligible.loc[eligible.roc_auc >= eligible.roc_auc.max() - config["validation"]["simplicity_tolerance_auc"]]
    selected = min(eligible.model, key=ranks.index)
    root = paths.results / "comparison" / config["neural"]["run_name"]
    root.mkdir(parents=True, exist_ok=True)
    plan = {"selected_model": selected, "feature_set": feature_set, "locks": {str(p.relative_to(paths.results)): _digest(p) for p in sorted(files)}}
    destination = root / "frozen_comparison.json"
    if destination.exists() and json.loads(destination.read_text()) != plan:
        raise RuntimeError("Comparison already frozen with different locks; do not replace it after seeing external results")
    destination.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    summary.to_csv(root / "internal_comparison.csv", index=False)
    return summary, plan


def final_comparison(config, paths):
    """Evaluate all prespecified models and compare to the development-selected model."""
    from .neural import ARCHITECTURES, _directory, evaluate_neural_external
    from .train import run_external_validation
    root = paths.results / "comparison" / config["neural"]["run_name"]
    plan_file = root / "frozen_comparison.json"
    if not plan_file.exists():
        raise RuntimeError("Run freeze_comparison before external evaluation")
    plan = json.loads(plan_file.read_text())
    for relative, fingerprint in plan["locks"].items():
        if _digest(paths.results / relative) != fingerprint:
            raise RuntimeError(f"Frozen model changed: {relative}")
    baseline = run_external_validation(config, paths, feature_set=plan["feature_set"])
    summaries = [baseline["metrics"]]
    tables = [pd.read_parquet(baseline["external_dir"] / "predictions.parquet")]
    for name in ARCHITECTURES:
        summaries.append(evaluate_neural_external(config, paths, name))
        tables.append(pd.read_parquet(_directory(paths, config, name) / "external" / "predictions.parquet").assign(model=name))
    summary = pd.concat(summaries, ignore_index=True)
    predictions = pd.concat(tables, ignore_index=True)
    summary.to_csv(root / "external_comparison.csv", index=False)
    predictions.to_parquet(root / "external_predictions.parquet", index=False)
    reference = predictions.loc[predictions.model == plan["selected_model"]].set_index("participant_id").sort_index()
    thresholds = summary.set_index("model").threshold
    comparisons = []
    for name, frame in predictions.groupby("model"):
        other = frame.set_index("participant_id").sort_index()
        if not other.index.equals(reference.index) or not np.array_equal(other.label, reference.label):
            raise ValueError("Paired comparisons need identical participants and labels")
        if name == plan["selected_model"]:
            continue
        for metric in ("roc_auc", "balanced_accuracy"):
            result = paired_bootstrap_difference(reference.label, reference.score, other.score,
                config["validation"]["bootstrap_resamples"], config["project"]["seed"], metric,
                float(thresholds[plan["selected_model"]]), float(thresholds[name]))
            comparisons.append({"reference": plan["selected_model"], "comparison": name, **result})
    differences = pd.DataFrame(comparisons)
    differences["p_holm"] = holm_adjust(differences.p_two_sided)
    differences.to_csv(root / "paired_differences.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, frame in predictions.groupby("model"):
        fpr, tpr, _ = roc_curve(frame.label, frame.score)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Frozen external evaluation")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(root / "external_roc.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(confusion_matrix(reference.label, reference.score >= thresholds[plan["selected_model"]], labels=[0, 1]), display_labels=["Control", "FEP"]).plot(ax=ax)
    ax.set_title(plan["selected_model"]); fig.tight_layout(); fig.savefig(root / "selected_confusion.png", dpi=180); plt.close(fig)
    # Report subgroup metrics only for sufficiently large groups containing both labels.
    from .evaluation import classification_metrics
    feature_table = pd.read_parquet(paths.processed / "features_subject.parquet")
    # Post-hoc dataset shift only: never feed this analysis back into selection.
    from .train import _feature_columns
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from .harmonization import CombatHarmonizer
    shift_table = feature_table.loc[feature_table.qc_pass.astype(bool)].reset_index(drop=True)
    domain_y = (shift_table.cohort == config['datasets']['external']['openneuro_id']).to_numpy(dtype=int)
    domain_x = shift_table[_feature_columns(shift_table, plan['feature_set'])]
    domain_scores = {"before": np.empty(len(domain_y)), "after": np.empty(len(domain_y))}
    try:
        for train, valid in StratifiedKFold(4, shuffle=True, random_state=config['project']['seed']).split(domain_x, domain_y):
            imputer = SimpleImputer(strategy='median').fit(domain_x.iloc[train])
            a, b = imputer.transform(domain_x.iloc[train]), imputer.transform(domain_x.iloc[valid])
            classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced'))
            domain_scores['before'][valid] = classifier.fit(a, domain_y[train]).predict_proba(b)[:, 1]
            harmonizer = CombatHarmonizer()
            a = harmonizer.fit_transform(a, shift_table.iloc[train])
            b = harmonizer.transform(b, shift_table.iloc[valid])
            domain_scores['after'][valid] = classifier.fit(a, domain_y[train]).predict_proba(b)[:, 1]
        shift = {key + '_combat_dataset_auc': float(roc_auc_score(domain_y, value)) for key, value in domain_scores.items()}
    except (ValueError, np.linalg.LinAlgError) as error:
        shift = {'status': 'not_estimable', 'reason': str(error)}
    (root / 'posthoc_dataset_shift.json').write_text(json.dumps(shift, indent=2))
    metadata = feature_table.loc[feature_table.cohort == config["datasets"]["external"]["openneuro_id"]].set_index("participant_id")
    selected = reference[["label", "score"]].join(metadata[["sex", "acquisition", "medication_cpz"]])
    subgroup_rows = []
    for variable in ("sex", "acquisition"):
        for value, group in selected.groupby(variable):
            if len(group) >= 10 and group.label.nunique() == 2:
                subgroup_rows.append({"variable": variable, "value": value, "n": len(group), **classification_metrics(group.label, group.score, thresholds[plan["selected_model"]])})
    pd.DataFrame(subgroup_rows).to_csv(root / "subgroups.csv", index=False)
    medication = selected.loc[selected.label == 1].dropna(subset=["medication_cpz"])
    if len(medication) >= 3:
        rho, p = spearmanr(medication.medication_cpz, medication.score)
        (root / "medication_association.json").write_text(json.dumps({"n": len(medication), "rho": float(rho), "p": float(p)}, indent=2))
    return summary, differences, root
