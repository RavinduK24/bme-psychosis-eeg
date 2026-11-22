# EEG model implementation review

This review covers the earlier v6 results and the implementation updates now in
the working tree. The changes have not been used to regenerate model results;
old v6 scores remain results of the old code and preprocessing.

## Problems identified

- **SVM evaluation used inconsistent scores.** Inner selection used ROC AUC,
  which consumes SVC decision margins, but saved predictions used separately
  calibrated probabilities. On small folds, calibration can reorder examples.
- **CiSSA was not the published decomposition.** The earlier code grouped FFT
  bins directly. The replacement ports trajectory construction, Fourier
  projection, conjugate grouping, and diagonal averaging from the method
  authors' implementation. The paper leaves embedding length and component
  grouping unspecified, so the configured length 250 and nine groups are
  recorded as project choices.
- **The feature and neural recipes were adapted without clearly recording the
  deviations.** Paper-derived features now use the first 180 seconds of the
  cleaned continuous signal. The raw branch uses reference EEGNet,
  ShallowFBCSPNet, Deep4Net, and EEG Conformer layer defaults; participant
  pooling and its binary head remain necessary adaptations for these labels.
- **The cohort is small after QC.** The inspected v6 feature table had 65 of 82
  development participants passing QC (42 psychosis, 23 controls). Additional
  model capacity cannot substitute for independent participants or establish
  that the data contain a strong generalizable signal.

## Changes in this version

- SVC predictions use decision margins consistently; Brier score is withheld
  for margin outputs instead of clipping them into pseudo-probabilities.
- CiSSA uses a reference-method decomposition, and its features are extracted
  over the paper's first-three-minute period.
- The current preprocessing config uses 0.5–45 Hz and PyPREP windowed channel
  correlation; ICA fit decimation is 1. These choices change eligibility and
  invalidate prior processed artifacts.
- Raw models now use 250 Hz cleaned waveforms, reference EEGNet max-norm
  constraints, and the published Shallow/Deep/Conformer widths and attention
  settings. The project still uses participant-level nested CV and its own
  class-weighted training and early stopping.
- Outputs use `v7_reference`, preserving old v6 outputs for historical review.

## Interpretation and next step

These changes address confirmed implementation mismatches; they do not promise
better AUC. Reprocess development participants, run the prespecified internal
comparison, review exclusions without using labels or performance, then freeze
the protocol before a single external-cohort evaluation. Do not mix old v6 and
new v7 results as if they were the same experiment.

## Primary implementation sources

- [EEGNet reference code](https://github.com/vlawhern/arl-eegmodels)
- [Braindecode ShallowFBCSPNet and Deep4Net](https://github.com/braindecode/braindecode)
- [EEG Conformer reference code](https://github.com/eeyhsong/EEG-Conformer)
- [CiSSA authors' repository](https://github.com/jbogalo/CiSSA)
- [FEP EEG feature paper](https://doi.org/10.1016/j.jpsychires.2022.12.012)
