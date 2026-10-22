# Suggested undergraduate report structure

1. **Question:** Do EEG features and model explanations transfer from Task 1 to
   Task 2? Does adding spatial or temporal modelling help over simple baselines?
2. **Data:** Report pre-QC counts, acquisition formats, label counts and demographics.
   Report overlap checks and exclusions with reasons. Distinguish actual QC
   exclusions from missing files or software failures.
3. **Methods:** Describe the preprocessing pilot, shared feature schema, five-second
   windows, model architecture table, nested participant CV, simplicity rule,
   locked threshold and one external cohort. State adaptations from the proposal.
4. **Internal results:** Use `internal_comparison.csv` and fold metrics. Report
   AUC/Brier from OOF scores and classification metrics from held-out decisions.
   Include learning curves from neural `*.history.csv` and chosen settings.
5. **External results:** Use `external_comparison.csv`, model-specific bootstrap
   intervals, `paired_differences.csv`, `external_roc.png` and
   `selected_confusion.png`. The reference model was chosen on development data.
6. **Interpretability:** Show SHAP for the classical selected model/LR and IG for
   neural models. Include feature rankings, electrode-band heatmaps, fold and
   transfer Spearman/Jaccard, and their bootstrap intervals. Avoid causal claims.
7. **Sensitivities:** Report ComBat and residual acquisition AUC, age/sex inputs,
   log-absolute and leave-band-out baselines, graph/feature neural ablations,
   medication associations and eligible subgroups. Report failed/inapplicable
   analyses rather than silently omitting them.
8. **Limitations:** Small cohorts, recording/acquisition shifts, QC attrition,
   temporal gaps, geometry rather than functional graphs, automated ICA decisions,
   uncalibrated neural probabilities, conditional bootstrap uncertainty,
   exploratory multiplicity and external evaluation already exposed in any
   earlier experiments. Results are not evidence of clinical readiness.

Record code commit, config snapshot/hash, preprocessing version, package
versions, hardware and runtime. Fill in actual observed values only after
running the notebooks. The repository does not contain fabricated accuracy
numbers or a prewritten conclusion that neural models outperform baselines.
