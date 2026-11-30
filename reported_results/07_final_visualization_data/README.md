# Final visualization data

Cleaned, model-level results used to reproduce the ROC-AUC curves and the other
figures in the final presentation. No raw EEG, no model weight files, and no
large bootstrap artifacts are here — only participant-level scores, labels,
predictions, and the summary metrics and statistical tests derived from them.

One participant is one sample. `score` is the continuous model output used as
the ROC score; `label` is the ground truth (1 = Psychosis, 0 = Control).

## Drawing ROC curves

Group a prediction file by `model`, then call
`sklearn.metrics.roc_auc_score(label, score)`.

To regenerate the three report-ready ROC figures from this folder:

```powershell
.\.venv\Scripts\python.exe -u -m src.plot_report_roc
```

The PNG files are written to `figures/`. Cohort 1 curves average repeated
out-of-fold scores to one score per participant before calculating the ROC;
Cohort 2 and leakage-diagnostic curves already contain one score per
participant.

| File | Contents |
|---|---|
| `ensemble_cohort1_oof_predictions.csv` | Cohort 1 out-of-fold predictions. Columns: `model`, `participant_id`, `label`, `score`, `fold_threshold`, `repeat`, `fold`. Models: `gpc`, `gru`, `equal_ensemble`, `stack`. |
| `top5_cohort1_oof_predictions_all_repeats.csv` | The same for the top-5 feature-set models, across every repeat and fold. Columns: `participant_id`, `model`, `repeat`, `fold`, `label`, `score`, `fold_threshold`, `fold_prediction`. |
| `ensemble_cohort2_external_predictions.csv` | Cohort 2 (external) scores for the ensemble members, with a thresholded `prediction`. |
| `top5_cohort2_external_predictions.csv` | Cohort 2 (external) scores for the top-5 feature-set models. |
| `leakage_gpc_random_window_predictions.csv` | Participant-level GPC scores from the intentionally leaky random-window protocol. |
| `leakage_gpc_grouped_participant_predictions.csv` | Participant-level GPC scores from participant-grouped validation. |
| `leakage_rbf_svm_random_window_predictions.csv` | Participant-level RBF-SVM scores from the intentionally leaky random-window protocol. |
| `leakage_rbf_svm_grouped_participant_predictions.csv` | Participant-level RBF-SVM scores from participant-grouped validation. |

## Generated ROC figures

| File | Intended use |
|---|---|
| `figures/roc_final_five_cross_cohort.png` | Main model figure: final five models in Cohort 1 repeated OOF validation and the independent Cohort 2 test. |
| `figures/roc_external_ensembles.png` | Ensemble comparison on Cohort 2. |
| `figures/roc_participant_leakage_diagnostic.png` | Validation-method figure contrasting random-window leakage with participant-grouped evaluation. |

## Per-participant mean scores

| File | Contents |
|---|---|
| `ensemble_cohort1_participant_mean_scores.csv` | One averaged score per Cohort 1 participant (`model`, `participant_id`, `label`, `score`). |
| `top5_cohort1_participant_mean_scores.csv` | The same for the top-5 feature-set models. |

## Summary metrics

| File | Contents |
|---|---|
| `ensemble_cohort1_metrics.csv` | Per-model ROC AUC, accuracy, balanced accuracy, sensitivity, specificity, precision, F1, Brier score, confusion counts (`tn/fp/fn/tp`), threshold, and fold-AUC mean/SD. |
| `ensemble_cohort2_metrics.csv` | The same metrics for the external cohort. |
| `top5_cohort1_metrics.csv` | Top-5 feature-set models ranked on Cohort 1, including the feature set and parameters. |
| `top5_cohort2_metrics.csv` | The same ranked models scored on Cohort 2. |

## Statistics and domain analyses

| File | Contents |
|---|---|
| `external_paired_model_differences.csv` | Paired model-vs-model differences with 95% and Bonferroni-corrected confidence intervals. |
| `external_permutation_tests.csv` | Label-permutation p-values for the external AUCs (`auc`, `p_one_sided`, `p_holm_five_models`, `permutations`). |
| `feature_importance_stability.csv` | Feature-importance stability across repeats (Spearman rho, top-k overlap/Jaccard). |
| `consensus_band_importance.csv` | Consensus feature importance by EEG band. |
| `consensus_region_band_importance.csv` | Consensus feature importance by region and band. |
| `domain_feature_stability.csv` | Feature stability aggregated by feature domain. |
| `domain_performance.csv` | Performance of each feature domain alone. |
| `leakage_gpc_summary.csv` | Leakage diagnostic for the GPC run (random-window protocol). |
| `leakage_rbf_svm_summary.csv` | Leakage diagnostic for the RBF-SVM run. |

## Model naming

- Ensemble members: `gpc` (Gaussian process classifier), `gru`, and the two
  combination rules `equal_ensemble` and `stack`.
- Top-5 feature-set models: `tiny_30s_gru`, `gpc_regional_median`,
  `gpc_regional_median_iqr`, `rbf_svm_regional_median_iqr`, and
  `linear_svm_regional_median_iqr`.
