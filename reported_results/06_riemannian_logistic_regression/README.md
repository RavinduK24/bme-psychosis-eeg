# Riemannian logistic regression

This is the locked model chosen after the five models above. It was fit on Cohort 1 only. Cohort 2 was not scored for diagnosis because Cohort 1 did not pass the rule written before the run.

The rule required both of these:

- the lower end of the 95% participant bootstrap interval for AUC above 0.50
- a full-pipeline label-permutation p-value at or below 0.025, from 2000 permutations

Cohort 1 AUC was 0.594 (interval 0.444 to 0.742). The permutation p-value was 0.169. At the fixed cutoff 0.5 the model was right for 40 of 65 people: 30 of 42 Psychosis and 10 of 23 Control.

Settings were frozen before looking at the AUC: 84 tangent-space features from four frequency bands, logistic regression with C = 0.01, class-balanced fitting, cutoff 0.5, seed 2026, and the same 4-by-5 participant cross-validation. M2 is the only channel without a region. It is left out of the regional signals.

The nine-feature logistic regression, the dose check, and the cohort-membership check are supporting results. None of them authorizes a diagnosis score on Cohort 2. The cohort-membership check did open Cohort 2 EEG, and it did not use diagnosis labels. Its AUC was 0.478.

`locked_recipe_results.txt` and `locked_recipe_results.docx` are the same written result. `why_changing_the_5_second_window_cannot_meet_the_target.docx` is the later review of whether a different window could meet this rule. The conclusion is that it could not. A longer explanation is in `REASONING.md`.

| File | What it contains |
|---|---|
| `code_used_to_run_the_locked_recipe.py` | The script that built the features, fit the models, and wrote these files. The same script is `analysis/run_locked_recipe.py`. |
| `cohort1_decision.json` | The Riemannian AUC, interval, permutation p-value, confusion counts, and the pass/fail decision. |
| `cohort1_participant_scores.csv` | One averaged out-of-fold score for each of the 65 Cohort 1 participants. |
| `cohort1_participants.csv` | Participant id, diagnosis label, and acquisition wave. |
| `cohort1_cross_validation_participant_assignments.csv` | Which participants were in the training and test side of each fold. |
| `cohort1_cross_validation_model_parameters.npz` | The reference matrix, scaler, and coefficients saved from each training fold. |
| `cohort1_person_covariances.npz` | The four band covariance matrices for each Cohort 1 participant, before the tangent-space step. |
| `cohort1_permutation_null_auc.npy` | The 2000 AUC values from diagnosis labels shuffled inside each acquisition wave. |
| `region_membership.json` | Which electrodes belong to each of the six regions. |
| `primary_run_did_not_open_cohort2_eeg_for_diagnosis.txt` | Confirmation that the diagnosis run did not open Cohort 2 EEG. |
| `nine_feature_cohort1_metrics.json` | Cohort 1 result for the nine locked spectral features. AUC 0.489, p 0.529, 30 of 65 correct. Not scored on Cohort 2. |
| `nine_feature_cohort1_feature_values.csv` | The nine feature values for each Cohort 1 participant. |
| `nine_feature_cohort1_participant_scores.csv` | One averaged out-of-fold score for the nine-feature model. |
| `nine_feature_permutation_null_auc.npy` | The 2000 shuffled-label AUC values for the nine-feature model. |
| `dose_check_result.json` | Whether the 84 Riemannian features predict chlorpromazine-equivalent dose among 41 Cohort 1 Psychosis participants. Spearman -0.084, p 0.569. |
| `dose_check_permutation_null_spearman.npy` | The 2000 Spearman values from shuffled doses. |
| `cohort_membership_check_result.json` | Whether the same Riemannian features separate Cohort 1 from Cohort 2 without using diagnosis. AUC 0.478. |
| `cohort2_eeg_opened_only_for_cohort_membership_check.txt` | Confirmation that Cohort 2 EEG was opened only for that label-free check. |
