"""Generate the report's primary ROC figures from tracked participant scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, roc_curve


COLORS = {
    "tiny_30s_gru": "#6D28D9",
    "gpc_regional_median_iqr": "#2563EB",
    "rbf_svm_regional_median_iqr": "#EA580C",
    "linear_svm_regional_median_iqr": "#16A34A",
    "gpc_regional_median": "#DB2777",
    "stack": "#4C1D95",
    "equal_ensemble": "#7C3AED",
    "gru": "#2563EB",
    "gpc": "#EA580C",
    "RBF-SVM": "#EA580C",
    "GPC": "#6D28D9",
}

LABELS = {
    "tiny_30s_gru": "Tiny 30-second GRU",
    "gpc_regional_median_iqr": "GPC median + IQR",
    "rbf_svm_regional_median_iqr": "RBF-SVM median + IQR",
    "linear_svm_regional_median_iqr": "Linear SVM median + IQR",
    "gpc_regional_median": "GPC median",
    "stack": "Cross-fitted GRU-GPC stack",
    "equal_ensemble": "Equal-weight GRU-GPC",
    "gru": "GRU component",
    "gpc": "GPC component",
}


def _style_axis(axis, title: str) -> None:
    axis.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", linewidth=1.2, label="Chance (AUC 0.500)")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", title=title)
    axis.grid(alpha=0.18)
    axis.set_aspect("equal", adjustable="box")


def _plot_models(axis, table: pd.DataFrame, order: list[str]) -> None:
    for model in order:
        part = table.loc[table["model"].eq(model)]
        fpr, tpr, _ = roc_curve(part["label"].astype(int), part["score"].astype(float))
        value = auc(fpr, tpr)
        axis.plot(fpr, tpr, linewidth=2.4, color=COLORS[model], label=f"{LABELS[model]} (AUC {value:.3f})")


def plot_cross_cohort(data: Path, output: Path) -> None:
    development = pd.read_csv(data / "top5_cohort1_participant_mean_scores.csv")
    external = pd.read_csv(data / "top5_cohort2_external_predictions.csv")
    order = [
        "tiny_30s_gru", "rbf_svm_regional_median_iqr", "gpc_regional_median_iqr",
        "gpc_regional_median", "linear_svm_regional_median_iqr",
    ]
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.6), constrained_layout=True)
    for axis, table, title in zip(
        axes,
        (development, external),
        ("A. Cohort 1 repeated OOF", "B. Cohort 2 external test"),
    ):
        _style_axis(axis, title)
        _plot_models(axis, table, order)
        axis.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    figure.suptitle("Final Five Models: Within- and Cross-Cohort ROC Performance", fontsize=17, fontweight="bold")
    figure.savefig(output / "roc_final_five_cross_cohort.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_ensembles(data: Path, output: Path) -> None:
    table = pd.read_csv(data / "ensemble_cohort2_external_predictions.csv")
    order = ["stack", "equal_ensemble", "gru", "gpc"]
    figure, axis = plt.subplots(figsize=(8.5, 7.2), constrained_layout=True)
    _style_axis(axis, "Independent Cohort 2 (n = 59)")
    _plot_models(axis, table, order)
    axis.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    figure.suptitle("External ROC Comparison of GRU-GPC Ensembles", fontsize=17, fontweight="bold")
    figure.savefig(output / "roc_external_ensembles.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_leakage(data: Path, output: Path) -> None:
    sources = {
        ("RBF-SVM", "Random windows"): data / "leakage_rbf_svm_random_window_predictions.csv",
        ("GPC", "Random windows"): data / "leakage_gpc_random_window_predictions.csv",
        ("RBF-SVM", "Grouped participants"): data / "leakage_rbf_svm_grouped_participant_predictions.csv",
        ("GPC", "Grouped participants"): data / "leakage_gpc_grouped_participant_predictions.csv",
    }
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 6.3), constrained_layout=True)
    for axis, protocol in zip(axes, ("Random windows", "Grouped participants")):
        _style_axis(axis, protocol)
        for model in ("RBF-SVM", "GPC"):
            table = pd.read_csv(sources[(model, protocol)])
            fpr, tpr, _ = roc_curve(table["label"].astype(int), table["score"].astype(float))
            value = auc(fpr, tpr)
            axis.plot(fpr, tpr, linewidth=2.7, color=COLORS[model], label=f"{model} (AUC {value:.3f})")
        axis.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    figure.suptitle("Participant-Leakage Diagnostic", fontsize=17, fontweight="bold")
    figure.savefig(output / "roc_participant_leakage_diagnostic.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("reported_results/07_final_visualization_data"))
    parser.add_argument("--output", type=Path, default=Path("reported_results/07_final_visualization_data/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlesize": 13})
    plot_cross_cohort(args.data, args.output)
    plot_ensembles(args.data, args.output)
    plot_leakage(args.data, args.output)
    print(f"Saved ROC figures to {args.output}")


if __name__ == "__main__":
    main()
