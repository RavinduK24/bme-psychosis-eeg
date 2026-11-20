# Results after the logistic-regression baseline

Cohort 1 is the development set, OpenNeuro `ds003944`: 65 participants after quality control (42 Psychosis, 23 Control).

Cohort 2 is the external set, OpenNeuro `ds003947`: 51 participants after quality control (25 Psychosis, 26 Control).

The five models in the table below were trained on Cohort 1 only and then scored once on Cohort 2. One person is one sample. The first logistic-regression baseline, which used the 500 band-power features, is not in this folder.

The later Riemannian logistic regression is in `06_riemannian_logistic_regression`. An earlier copy of that result, AUC 0.594, was produced while every covariance matrix was the identity. That number has been replaced. The corrected Cohort 1 AUC is 0.501. Cohort 1 did not pass the locked rule, so Cohort 2 was not scored for diagnosis. The same corrected features do separate the two cohorts when diagnosis is ignored (AUC 0.666).

The training code for the first five models was already in this repository (`src/train.py`, `src/neural.py`, and `src/models.py`). No change was made to that code for these runs. The two files named `code_used_to_score_cohort2.py` are the scripts that scored connectivity logistic regression and the paper-feature model on Cohort 2. The Riemannian run is `analysis/run_locked_recipe.py`, copied into its results folder as `code_used_to_run_the_locked_recipe.py`. Folder 06 has its own file list.

Start with `results_at_a_glance.csv` or `supervisor_progress_note.docx`.

| Model | Folder | Cohort 1 accuracy | Cohort 1 AUC | Cohort 2 accuracy | Cohort 2 AUC |
|---|---|---|---|---|---|
| GRU | `01_gru` | 29/65 (44.6%) | 0.526 | 30/51 (58.8%) | 0.537 |
| Static GNN | `02_static_gnn` | 32/65 (49.2%) | 0.561 | 27/51 (52.9%) | 0.574 |
| GNN + GRU | `03_gnn_plus_gru` | 37/65 (56.9%) | 0.481 | 25/51 (49.0%) | 0.392 |
| Connectivity logistic regression | `04_connectivity_logistic_regression` | 32/65 (49.2%) | 0.566 | 24/51 (47.1%) | 0.425 |
| Paper-feature LASSO logistic regression | `05_paper_feature_lasso_logistic_regression` | 28/65 (43.1%) | 0.425 | 24/51 (47.1%) | 0.458 |
| Riemannian logistic regression | `06_riemannian_logistic_regression` | 37/65 (56.9%) | 0.501 | not scored | not scored |

Cohort 1 accuracy for the first five models is the repeated cross-validation vote. Their Cohort 2 accuracy uses one threshold chosen on Cohort 1. The Riemannian accuracy uses the fixed cutoff 0.5. Chance AUC is 0.50. Every reported AUC interval includes 0.50. Calling every Cohort 1 participant Psychosis is right for 42 of 65 people (64.6%).

## What each file means

The same names are used in every model folder.

| File | What it contains |
|---|---|
| `cohort1_cross_validation_summary.csv` | One row of Cohort 1 metrics: AUC, sensitivity, specificity, and the confusion counts. |
| `cohort1_uncertainty_intervals.csv` | The 2.5% and 97.5% bootstrap limits for the Cohort 1 metrics. |
| `cohort1_each_fold_metrics.csv` | The metric for every cross-validation fold. |
| `cohort1_one_score_per_participant.parquet` | Neural models only. One averaged score for each Cohort 1 participant. |
| `cohort1_score_from_every_cross_validation_fold.parquet` | The score from each held-out fold before averaging. |
| `cohort1_bootstrap_draws.parquet` | The individual bootstrap resamples behind the Cohort 1 intervals. |
| `cohort1_training_complete.json` | Confirmation that Cohort 1 training finished, with the configuration hash. |
| `cohort2_metrics.csv` or `cohort2_metrics.json` | Cohort 2 accuracy, AUC, sensitivity, specificity, and confusion counts. |
| `cohort2_uncertainty_intervals.csv` | The 2.5% and 97.5% bootstrap limits for the Cohort 2 metrics. |
| `cohort2_one_score_per_participant.parquet` | One score and one prediction for each Cohort 2 participant. |
| `cohort2_bootstrap_draws.parquet` | Neural models only. The individual bootstrap resamples behind the Cohort 2 intervals. |
| `cohort2_permutation_test.json` | Neural models only. The label-permutation p-value for the Cohort 2 AUC. |
| `cohort2_evaluation_complete.json` | Neural models only. Confirmation that the Cohort 2 test was saved. |
| `locked_model_trained_on_all_cohort1_participants.pt` | Neural model weights after the final refit on all 65 Cohort 1 participants. |
| `locked_model_trained_on_all_cohort1_participants.joblib` | The refit logistic-regression model used to score Cohort 2. |
| `training_settings.json` | Neural models only. The settings used for that run. |
| `input_description.json` | Neural models only. Which features entered the network. |
| `final_refit_chosen_settings.csv` | Neural models only. The hidden size and epoch count chosen for the final refit. |
| `final_refit_training_history.csv` | Neural models only. Loss by epoch for that final refit. |
| `electrode_neighbour_graph.npy` | Static GNN and GNN+GRU only. The fixed four-nearest-electrode graph. |
| `features_kept_by_lasso_in_each_fold.csv` | Paper-feature model only. The exact features LASSO kept in each training fold. |
| `how_many_features_lasso_kept_in_each_fold.csv` | Paper-feature model only. The count of kept features in each fold. |
| `run_metadata.json` | The feature names and configuration hash for that logistic-regression run. |
| `code_used_to_score_cohort2.py` | The script that refit the model on Cohort 1 and scored Cohort 2 once. |

Per-fold neural weight files remain in the local `outputs` folder. They are resume checkpoints, not a separate result.
