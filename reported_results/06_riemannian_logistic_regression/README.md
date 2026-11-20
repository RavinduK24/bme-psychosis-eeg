# Riemannian logistic regression

This is the locked model chosen after the five models above. It was fit on Cohort 1 only. Cohort 2 was not scored for diagnosis because the corrected Cohort 1 result did not pass the rule written before the run.

The rule required both of these:

- the lower end of the 95% participant bootstrap interval for AUC above 0.50
- a full-pipeline label-permutation p-value at or below 0.025, from 2000 permutations

The corrected Cohort 1 AUC is 0.501 (interval 0.345 to 0.661). The permutation p-value is 0.496. At the fixed cutoff 0.5 the model was right for 37 of 65 people: 26 of 42 Psychosis and 11 of 23 Control. Calling every person Psychosis is right for 42 of 65.

An earlier result, AUC 0.594, is invalid. A bug in the matrix exponential turned every person’s covariance into the identity, so that number was not an EEG result. The files in this folder are the rerun after the fix. The earlier window review quoted that invalid AUC and has been removed from this folder.

Settings stayed frozen: 84 tangent-space features from four frequency bands, logistic regression with C = 0.01, class-balanced fitting, cutoff 0.5, seed 2026, and the same 4-by-5 participant cross-validation. M2 is the only channel without a region and is left out of the regional signals.

The nine-feature model does not use the matrix exponential. Its Cohort 1 AUC remains 0.489 (p 0.529, 30 of 65 correct). It was not scored on Cohort 2.

The dose check and the cohort-membership check use the corrected Riemannian features. Neither one authorizes a diagnosis score on Cohort 2. The cohort-membership check did open Cohort 2 EEG, and it did not use diagnosis labels. Its AUC is 0.666 (interval 0.568 to 0.764).

`locked_recipe_results.txt` and `locked_recipe_results.docx` are the same machine-written result. `METHODS_AND_REASONING.md` explains the pipeline, the bug, the corrected numbers, and how to read the dose p-value.

| File | What it contains |
|---|---|
| `code_used_to_run_the_locked_recipe.py` | The corrected script. The same script is `analysis/run_locked_recipe.py`. |
| `cohort1_decision.json` | The corrected Riemannian AUC, interval, permutation p-value, confusion counts, and the pass/fail decision. |
| `cohort1_participant_scores.csv` | One averaged out-of-fold score for each of the 65 Cohort 1 participants. |
| `cohort1_participants.csv` | Participant id, diagnosis label, and acquisition wave. |
| `cohort1_cross_validation_participant_assignments.csv` | Which participants were in the training and test side of each fold. |
| `cohort1_cross_validation_model_parameters.npz` | The reference matrix, scaler, and coefficients saved from each training fold. |
| `cohort1_person_covariances.npz` | The four corrected band covariance matrices for each Cohort 1 participant, before the tangent-space step. |
| `cohort1_permutation_null_auc.npy` | The 2000 AUC values from diagnosis labels shuffled inside each acquisition wave. |
| `region_membership.json` | Which electrodes belong to each of the six regions. |
| `primary_run_did_not_open_cohort2_eeg_for_diagnosis.txt` | Confirmation that the diagnosis run did not open Cohort 2 EEG. |
| `nine_feature_cohort1_metrics.json` | Cohort 1 result for the nine locked spectral features. AUC 0.489, p 0.529, 30 of 65 correct. Not scored on Cohort 2. |
| `nine_feature_cohort1_feature_values.csv` | The nine feature values for each Cohort 1 participant. |
| `nine_feature_cohort1_participant_scores.csv` | One averaged out-of-fold score for the nine-feature model. |
| `nine_feature_permutation_null_auc.npy` | The 2000 shuffled-label AUC values for the nine-feature model. |
| `dose_check_result.json` | Dose prediction from the corrected features among 41 Cohort 1 Psychosis participants. Spearman -0.225. The saved p-value 0.809 is one-sided. |
| `dose_check_permutation_null_spearman.npy` | The 2000 Spearman values from shuffled doses. |
| `cohort_membership_check_result.json` | Label-free separation of Cohort 1 from Cohort 2. AUC 0.666 (interval 0.568 to 0.764). |
| `cohort2_eeg_opened_only_for_cohort_membership_check.txt` | Confirmation that Cohort 2 EEG was opened only for that label-free check. |
