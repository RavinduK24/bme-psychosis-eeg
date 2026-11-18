# Prototype methods and reasoning

This is an undergraduate research prototype. It implements classical baselines,
a temporal GRU, a spatial graph convolutional network (GNN), and a GNN+GRU.
It produces reproducible experiment artifacts, not clinical diagnoses.

## Cohorts and storage

`ds003944` / `on003944` is the development cohort (82 before QC).
`ds003947` / `on003947` is the external cohort (61 before QC). Expected labels
are 50/32 and 31/30 Psychosis/Control respectively. Both are pinned to NEMAR
v1.0.0, corresponding to OpenNeuro v1.0.1. Ten second-acquisition development
subjects allow that acquisition to be represented during training.

The validity notebook verifies metadata and readable recording components.
Existing local or Drive folders need no download. A `.vhdr` header and its
declared `.eeg` data file must contain actual bytes. A Git checkout containing
broken git-annex links is not a downloaded dataset. Marker files are required
only when the header declares them. Never bypass this validation to start a run.

Use `project.raw_root` to point to the parent containing both cohort folders.
Outputs use `project.drive_root` (Colab) or `outputs/` (local notebooks).
Keep these settings identical across notebooks. Processing is resumable at
participant level; neural training is resumable at completed outer-fold level.
Classical CV must be rerun if interrupted before its results are saved.

## Preprocessing and features

The existing proposal implementation uses canonical common EEG electrodes,
a standard montage, 60 Hz notch, 1–40 Hz FIR bandpass, resampling to 250 Hz,
automatic bad-channel detection/interpolation, average reference, extended
Infomax ICA and ICLabel. ICA uses up to 30 components and fits on at most the
first 120 seconds of a parallel 1–100 Hz copy; at most three high-confidence
artifact components are removed. This meets ICLabel's passband recommendation
while the saved modelling features retain the proposal's 1–40 Hz band. The
60 Hz notch is applied to both copies before filtering.

After trimming two seconds at each edge, use non-overlapping **5-second**
windows. Reject amplitude/flatness/RMS outliers and require at least 30 valid
windows and 50% retained. Annotation-rejected windows count against retention.
All thresholds live in YAML and must be settled without looking at diagnosis
or classifier performance. Processing errors block modelling rather than
silently becoming scientific QC exclusions.

Every accepted subject has tensors `(windows, electrodes, features)`:

| Saved array | Features per electrode |
|---|---|
| `x_clean_eeg` | artifact-cleaned waveform samples in volts for each valid 5-second window |
| `x_relative` | delta, theta, alpha, beta / total 1–40 Hz power |
| `x_log_absolute` | log10 absolute power in the same bands |
| `x_entropy` | normalized spectral entropy |
| `x_statistical` | variance, RMS, peak-to-peak, skewness, excess kurtosis |
| `x_connectivity` | participant-level debiased squared wPLI matrices for delta, theta, alpha and beta |
| `x_paper_raw` | 38 paper-derived features per valid window/electrode |
| `x_paper_cissa` | the same 38 features for each of nine ciSSA components per valid window/electrode |

The primary `proposal` representation concatenates relative power, entropy and
statistics (10 features per electrode). Classical models average all valid
windows. Neural models use the same 10-feature representation at every window.
`relative` is a four-feature spectral-only ablation; `proposal_log_absolute`
replaces relative power with log-absolute power. Original window indices are
retained. No diagnosis, age, sex or acquisition identifier enters primary EEG
prediction. Missing/non-finite neural tensors are rejected, not silently filled.

The direct-waveform branch does not use any derived feature arrays. It reads
only `x_clean_eeg`, deterministically retains up to 30 evenly spaced valid
windows, and downsamples 250 Hz to 125 Hz for tractable local training. Channel
means and standard deviations are estimated with equal participant weight using
the current training fold only. EEGNet, a compact 1D CNN, or a TCN encodes each
window; window embeddings are averaged before one participant-level logit and
class-weighted binary loss. Windows therefore never become nominally independent
samples and cannot cross participant folds.

The `connectivity` representation derives 44 compact participant-level features
from the four wPLI matrices. Each band contributes mean and standard deviation
of edge weight, weighted global efficiency, characteristic path length,
weighted clustering, and normalized strength for frontal, frontocentral,
central, temporal, parietal and occipital regions. `proposal_connectivity`
combines these features with the 500 proposal features. The full edge matrices
are retained in subject artifacts but the 4,900 individual edges do not enter
the classical models. This avoids an unstable edge-wise feature expansion in
the small development cohort.

`paper_raw` and `paper_cissa` are paper-derived exploratory representations.
They calculate Shannon, log-energy, Tsallis (q=2/3), and Renyi (alpha=2/3)
entropy; 17 amplitude/Hjorth/Teager statistics; and AR(10), four-band power,
and alpha/theta features. `paper_cissa` uses a 250-sample embedding-frequency
grid to partition the circulant Fourier reconstruction into nine ordered
components, which must reconstruct each input window within floating-point
tolerance. As the paper does not publish all ciSSA hyperparameters, this is a
documented leakage-safe adaptation, not an exact replication. Each participant
representation is averaged over valid windows then passed through median
imputation, standardization, and class-balanced L1-logistic selection fitted
only to the current training fold. Inner CV selects C from 0.01, 0.1, and 1.0.

The proposal diagram's 10-second windows and single train/validation/test split
are not the executable defaults: this prototype retains the previously agreed
5-second windows and repeated nested CV. Document that adaptation explicitly.
The existing neural GNN still uses electrode geometry. The wPLI matrices and
their compact summaries provide a separate functional-connectivity analysis.

## Models

| Model | Input and computation |
|---|---|
| Dummy | Stratified class draws, chance comparator |
| Logistic regression | L2, balanced class weights |
| Linear / RBF SVM | Standardized participant features, training-only probability fitting |
| Random forest | Balanced weights, shallow-depth/min-leaf grid |
| XGBoost | Small depth/tree/learning-rate grid with fold-local balanced sample weights |
| Gaussian process | Fixed RBF length-scale candidates with deterministic fold-local minority oversampling |
| Paper SVM | RBF SVM with balanced weights; C and gamma selected by inner CV after fold-local LASSO |
| Paper ANN | Sigmoid MLP with deterministic fold-local oversampling; topology and L2 penalty selected by inner CV |
| GRU | Flatten electrode features per window → one GRU → dropout → logit |
| Raw EEGNet | temporal convolution → depthwise spatial convolution → separable convolution → participant pooling → logit |
| Raw CNN | two temporal Conv1D blocks → participant pooling → logit |
| Raw TCN | residual dilated temporal blocks → participant pooling → logit |
| GNN | Mean windows → two GCN layers → mean electrode pooling → logit |
| GNN+GRU | Two GCN layers per window → electrode pooling → GRU → logit |

The GNN uses a symmetric four-nearest-electrode graph with self loops and
`D^-1/2 A D^-1/2` normalization. The same graph is used for every participant;
there are no participant nodes or inter-participant edges. Each graph layer is
`ReLU(A_normalized X W + b)`. The identity-graph ablation removes message passing.
The geometry graph contains no fitted dataset statistics.

Neural defaults: hidden sizes 16/32, dropout 0.3, AdamW learning rate 0.001,
weight decay 0.01, batch size 8, at most 60 epochs, early-stop patience 8,
gradient norm cap 1. Binary cross entropy uses the training-fold negative/positive
class ratio. Standardization uses equal-participant moments from training data
only, so longer recordings do not dominate the scaling statistics. Batches
contain complete participants; padding is masked/packed. `max_windows: null`
retains all windows. A deterministic cap is available only as an explicit
runtime sensitivity, not a way to select high-performing windows.

Retained windows are chronological, but the GRU does not explicitly model
elapsed time across rejected windows. This is a temporal-model limitation.

## Validation and model selection

All primary models use the same seeded four outer folds, five repeats and three
inner folds. Diagnosis × acquisition stratification is used when counts permit;
otherwise diagnosis stratification is used. Participants never cross folds.

Classical imputation/scaling/model selection occurs inside inner training folds.
Class balancing is also fitted inside each training fold: weighted classical
models compute balanced weights from that fold, while the Gaussian process
oversamples only its fold's minority participants to match the majority count.
Validation and external participants are never resampled.
Neural scaling is fitted independently in each inner training fold. Hidden size
is selected by inner OOF AUC, epochs by the median inner-fold early-stop epoch.
The outer refit uses that fixed epoch count and does not inspect outer labels.
Early stopping and configuration selection reuse inner validation data, which
is why inner AUC is a tuning score, not a reported generalization estimate.

Internal AUC and Brier use participant-averaged outer OOF probabilities.
Internal threshold-dependent metrics use votes from each outer fold's
training-derived threshold. A separate threshold derived from pooled development
OOF scores is frozen for external use; its in-sample threshold performance is
not reported as unbiased internal accuracy.

After development training, `freeze_comparison` records every model checksum
and chooses by AUC, favoring simpler models within 0.02 AUC. Simplicity order:
LR, linear SVM, RBF SVM, GPC, RF, XGBoost, GRU, GNN, GNN+GRU. This is a
predeclared convention rather than a claim about parameter counts. The Dummy
model cannot be selected. The external notebook evaluates every prespecified
model and preserves the development-selected reference for statistical contrasts.

Neural checkpoints include weights, graph, scaler, schema, IDs, configuration
hash, threshold and input fingerprint. Loading is restricted to the safe
PyTorch weight format. Completed neural external results are reused. Keep all
result files together; do not delete completion markers to rerun experiments
after inspecting external results.

## Explanations, statistics and sensitivity analyses

Classical models use held-out SHAP (linear, tree or capped kernel explainer).
Neural models use **integrated gradients of the output logit** along the path
from the training-mean input to each held-out participant, summed over windows.
These are not SHAP values. Signs may cancel when aggregating over time;
mean absolute participant attributions describe the model, not EEG causality.
Do not compare attribution magnitudes directly across model families.

Both workflows aggregate electrode-feature importance and report foldwise
Spearman rank correlation and top-10/top-20 Jaccard overlap, plus internal-to-
external stability and participant-bootstrap intervals. Repeated explanations
are averaged per participant before transfer-stability bootstrapping.

External uncertainty uses 2,000 class-stratified participant bootstraps.
Paired model differences align the same IDs and labels; approximate centered
bootstrap p-values receive Holm correction. A 10,000-label permutation test
evaluates frozen external scores. These intervals are conditional on trained
models and do not capture training-set or model-selection uncertainty.
Small samples and multiple analyses limit strong claims of superiority.

Classical sensitivities include ComBat on/off, relative/log-absolute power,
leave-one-band-out, age/sex-only and EEG-plus-age/sex models. ComBat uses
acquisition, age and sex, never diagnosis, and refuses unseen acquisition sites.
Acquisition-classifier AUC before/after ComBat measures residual batch signal.
ComBat sensitivity uses the selected model family and is exploratory; model-family
selection on development data is not an independent confirmatory test.

Neural ablations retrain the hybrid with identity adjacency, spectral-only input
and log-absolute features. The three main neural architectures also serve as
spatial/temporal comparisons. This prototype does not claim to apply ComBat to
individual temporal windows. Medication-score Spearman associations use FEP
participants only. Subgroup metrics require at least ten participants and both
classes. Neither establishes medication causality or subgroup fairness.

## Additional development-only baselines

TabPFN uses the official Prior Labs `TabPFNClassifier` and its V2 weights.
The input is one existing derived-feature row per QC-passing development
participant. Median imputation and, for sets wider than 500 columns, ANOVA
selection occur inside each training fold. Class probability balancing uses
only the training fold. No cohort 2 participant is read.

The wavelet-scattering RF uses Kymatio NumPy `Scattering1D`, `J=7`,
`Q=(8,1)`, two-second windows with 50% overlap, and the 16-channel montage
reported by Tawhid et al. (2026), with T3/T4/T5/T6 mapped to T7/T8/P7/P8.
Clean 250 Hz, five-second waveform windows are resampled to 128 Hz, converted
to microvolts, and split into four two-second segments. All zeroth-, first-,
and second-order scattering coefficients at both temporal positions are
retained. Epochs from training participants fit a training-only
`StandardScaler` and 200-tree, depth-20, class-balanced RF; mean epoch
probability is the participant score. Nested CV splits participants before
any learned preprocessing. Extraction is cached per participant with the
preprocessing hash and scattering settings.

The paper's 0.5–45 Hz filter, 50 Hz notch, own artifact rejection, and LOSO
evaluation differ from this project's preexisting 1–40 Hz, 60 Hz notch,
ICA-cleaned five-second QC and repeated nested participant CV. This is a
transfer of the feature and classifier method, not a replication of the
paper's reported performance.

EEGPT adds a frozen-encoder, linear-probe baseline. The Braindecode port loads
the authors' pretrained `target_encoder`; only its channel-matched output is
used with the original 19-channel downstream probe montage. Existing valid
five-second windows are resampled to 256 Hz and divided
into two overlapping four-second clips. Mean summary-token embeddings are
averaged to one participant row. The class-balanced logistic probe and its
standardization are fitted solely inside development training folds; inner
CV selects the L2 penalty. This representation uses raw cleaned EEG rather
than the handcrafted feature table, and no encoder fine-tuning is performed.

## Sources for implementation details

- [PyTorch variable-length sequences](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html)
- [PyTorch binary loss and positive-class weighting](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- [MNE ICLabel requirements](https://mne.tools/mne-icalabel/stable/generated/api/mne_icalabel.iclabel.iclabel_label_components.html)
- [NEMAR Task 1](https://nemar.org/dataset/on003944) and [Task 2](https://nemar.org/dataset/on003947)
- [Prior Labs TabPFN](https://github.com/PriorLabs/TabPFN)
- [Kymatio scattering library](https://github.com/kymatio/kymatio)
- [Wavelet scattering RF paper](https://arxiv.org/abs/2607.05282)
- [EEGPT original code](https://github.com/BINE022/EEGPT)
- [Braindecode EEGPT checkpoint](https://huggingface.co/braindecode/eegpt-pretrained)
