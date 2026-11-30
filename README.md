# Cross-cohort EEG classification

Reproducible participant-level EEG classification for first-episode psychosis,
using OpenNeuro `ds003944` for development and `ds003947` for independent
external evaluation. The repository contains preprocessing, feature extraction,
classical and neural models, leakage diagnostics, statistical analysis,
explainability, notebooks, tests, and the reported summary results. Raw EEG and
local processing caches are intentionally excluded from Git.

## Submission quick start

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-neural.txt
```

Optional methods have separate pinned requirement files:
`requirements-riemann.txt`, `requirements-tabpfn.txt`,
`requirements-eegpt.txt`, and `requirements-additional-baselines.txt`.
Submission ZIPs omit the development test suite and its configuration.
The Git checkout retains these checks; developers can run them with
`python -m pytest -q -p no:cacheprovider`. Tests requiring an optional package
are skipped when that package is absent.

The final report ROC figures can be reproduced without raw EEG:

```powershell
.\.venv\Scripts\python.exe -u -m src.plot_report_roc
```

The cleaned plotting tables and their data dictionary are in
`reported_results/07_final_visualization_data/`. Full preprocessing and model
commands require the OpenNeuro datasets and are documented below.

### Advanced 30-second experiments

The following development-only commands use four participant-level outer folds
and one repeat by default. Add `--external` only after the corresponding Cohort
1 run completes; add the same `--repeats N` to both commands when changing the
repeat count. All artifacts are stored separately under `advanced_30s`.

```powershell
python -u -m src.train --root outputs advanced-30s deepset
python -u -m src.train --root outputs advanced-30s bagged-gru
python -u -m src.train --root outputs advanced-30s compact-spectral
python -u -m src.train --root outputs advanced-30s riemannian
```

`deepset` treats each participant's 30-second windows as an unordered set.
`bagged-gru` selects one architecture size per training fold, then averages five
fixed-seed GRUs; its threshold comes from five-seed inner OOF averages.
`compact-spectral` extracts 17 replacement features per segment: log-relative
delta/theta/alpha/beta power for three macro-regions, three linear aperiodic
slope proxies, and posterior alpha peak frequency/residual. The slope is an
explicit four-band linear proxy, not a full specparam/FOOOF decomposition.
`riemannian` extracts four Ledoit-Wolf covariance matrices from six regional
signals, aggregates segments by log-Euclidean mean, and learns each tangent
reference inside the training fold. Advanced feature extraction reuses cleaned
artifacts and does not rerun ICA or raw preprocessing.

### Exploratory GRU + GPC ensemble

`python -u -m src.train --root outputs ensemble-30s` evaluates a fixed 50/50
probability average of the original tiny GRU and regional median+IQR GPC.
Both components are tuned within each outer training set; ensemble thresholds
come from their inner out-of-fold predictions. Component and ensemble metrics
are reported on identical held-out participants. Default: four folds, one repeat;
use `--repeats 5` for five repeats. Completed outer folds resume on rerun.
The final full-development components and development OOF thresholds are saved
under `ensemble_30s/gru_gpc_equal_v1_r1` in the versioned results folder.
After training, `python -u -m src.train --root outputs ensemble-30s --external`
evaluates these locks using the existing external 30-second cache. Pass the same
`--repeats` value for training and external evaluation. This is an exploratory
follow-up: the component pairing was proposed after inspecting prior external
results. Existing original-five and refinement results are preserved.

### Nested GRU + GPC stacking

`python -u -m src.train --root outputs stacking-30s` compares GPC, GRU, their
fixed 50/50 average, and a ridge-logistic stack. Within every participant-level
outer training fold, base-model out-of-fold probabilities form the only two
meta-features. A fixed `C=0.1` L2 logistic meta-model is cross-fitted again to
select its threshold; it receives no original EEG features. Base models are
then refit on the full outer training fold before scoring untouched outer-fold
participants. Default: four folds and one repeat; completed folds resume.

After Cohort 1 completes, run
`python -u -m src.train --root outputs stacking-30s --external`. The full
development stack is refit from cross-fitted Cohort 1 probabilities and frozen
before Cohort 2 scoring. Use the same `--repeats` value for both commands.
Artifacts are separate under `stacking_30s/gru_gpc_ridge_v1_r1`. This is an
exploratory follow-up because the components were chosen after the earlier
external comparison.

Run `python -u -m src.train --root outputs top5-30s --statistics` after the
original five-model external evaluation for coverage checks, fixed-score AUC
permutation tests (Holm-adjusted), paired stratified bootstrap differences,
and descriptive GRU/GPC calibration bins. Defaults: 10,000 permutations and
5,000 bootstrap draws, configurable with `--permutations` and `--bootstraps`.
Outputs go to `top5_30s/regional_robust_v1/external/statistics` under the
versioned results directory. No models are refit or thresholds changed.
Attribution-stability bootstrap intervals are not included in this command.

### Bounded Cohort-1 refinement

`python -u -m src.train --root outputs refine-30s` runs the four classical
shortlisted pipelines and tiny GRU, plus logistic and dummy references, using
only the cached development 30-second features. It uses 4 outer folds, 1 repeat
and 2 inner folds; `--repeats 5` provides a longer repeated analysis.
Region count (1/3/6), scaling and hyperparameters are selected inside inner CV.
The three pooled groups are frontocentral, bilateral temporal and posterior;
pooling weights the original regional means equally. Median/IQR are computed
after spatial pooling. Classical grids are exhaustive; GRU uses 12 fixed-seed
candidates from region count, hidden size, learning rate, dropout and weight
decay, capped at 20 epochs with inner-fold early stopping. This bounded search
does not guarantee improvement or completion within one hour.
Results and final development locks are stored separately under
`results/v7_reference/refine_30s/bounded_v1_r1` (beneath the selected root).
Completed classical models and GRU outer folds resume on rerun. Fold metrics
use inner-selected thresholds; aggregate decisions use outer-fold votes.
The second final GRU seed is a sensitivity lock, not a selected model or an
evaluated ensemble. This command does not evaluate Cohort 2 or run explanations.

Leakage-aware EEG preprocessing and participant-level model evaluation for
OpenNeuro cohorts `ds003944` (development) and `ds003947` (external). The code
downloads pinned NEMAR releases, validates BrainVision recordings, extracts
features, and evaluates classical and neural classifiers with nested
participant-level cross-validation.

See [Colab instructions](docs/COLAB.md), [methods and limitations](docs/METHODS.md),
[reference EEG architectures](docs/neural_models.md), and the [report guide](docs/REPORT_GUIDE.md).

## Workflow

Run notebooks in order: data validity, preprocessing, baseline, GRU, static
GNN, GNN+GRU, model comparison, then external validation. The neural ablation
notebook is optional. Existing local datasets may be placed in
`data/on003944` and `data/on003947`; set `project.raw_root` and use
`DOWNLOAD=False`.

Install with `pip install -r requirements.txt -r requirements-neural.txt`.
In Colab, clone the repository and install the same requirements. Raw data, processed artifacts,
and model results are kept outside Git. Output folders are versioned by
`project.feature_version`; the current configuration uses `v7_reference`.
Changing preprocessing or model defaults requires reprocessing and writes to a
new versioned output folder, preserving earlier results for comparison.

## Analysis rules

- Participants are the independent samples; windows never cross folds.
- Development model selection and threshold selection finish before the
  external cohort is evaluated.
- Imputation, scaling, feature selection, and model fitting are fold-local.
- QC rules and model grids are specified in `configs/base.yaml`; QC does not
  use diagnosis or classifier performance.
- The proposal feature set combines relative band power, spectral entropy,
  and time-domain statistics. Separate feature sets cover connectivity and the
  published FEP paper's raw/ciSSA features.
- Reference EEG architectures use the authors' layer settings. Participant
  pooling, binary heads, and nested validation adapt them to this project's
  participant labels; results are not direct replications of paper scores.

## Run models

Run the full classical comparison:

```powershell
.\.venv\Scripts\python.exe -m src.train --root outputs baseline
```

Run an individual feature/model pair:

```powershell
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set paper_cissa --model paper_svm
```

Run a raw waveform architecture:

```powershell
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eegnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural shallow_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural deep_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eeg_conformer
```

Only after choosing and locking a development-cohort model, append `--external`
to evaluate that architecture once on cohort 2.

The automated suite uses synthetic inputs to test preprocessing-independent
logic, participant splitting, fold-local transformations, model interfaces,
file locking, and reporting. It never retrains on the study participants.
Real EEG performance must be obtained by running the pipeline; passing tests
does not imply a performance claim.

## TabPFN and wavelet scattering RF baselines

For the local Mac workspace, use the checked TabPFN entry point:

```bash
python -m pip install -r requirements-tabpfn.txt
python -m src.tabpfn_local --config configs/local.yaml --check
/usr/bin/caffeinate -i python -u -m src.tabpfn_local --config configs/local.yaml 2>&1 | tee ../training-tabpfn.log
```

The local entry point pins package 6.4.1 and the published V2 checkpoint,
with eight ensemble members, balanced class probabilities, CPU inference,
and serial CV. It uses the existing proposal EEG features and verifies that
held-out participant assignments match the saved baseline. Median imputation
(including preservation of empty columns) and any 500-feature selection occur
inside training folds. The first fit downloads weights into the project's
`outputs/cache/tabpfn/` unless a cache location was explicitly set by the user.
No EEG data are submitted to a hosted prediction API. Package telemetry is
disabled by default, respecting an explicit user environment override.

`--check` constructs and clones the estimator and validates the input table;
it neither downloads weights nor fits a model. First-fit checkpoint access is
therefore checked when the user starts the run. Results are saved separately
under `outputs/results/v6/baseline_individual/proposal/tabpfn/` relative to
the local workspace folder. Participant splits and input provenance are saved;
changed inputs/settings cannot silently reuse completed results. Concurrent
local launches are blocked. No external cohort is evaluated or final model
locked. Interrupted training restarts from the beginning, retaining downloaded
weights. This remains exploratory and is not guaranteed to improve AUC.

Setup and leakage checks, without fitting TabPFN:

```bash
python -m unittest discover -s tests -p test_tabpfn_local.py -v
```

Install the additional packages once, then run each model separately after v6
preprocessing finishes:

## Thirty-second participant-level analyses

Reconstruct 30-second samples from six consecutive preprocessed five-second
windows and compare random-window splitting with participant-grouped splitting:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs window-diagnostic --model rbf_svm
```

This diagnostic reuses the existing subject artifacts and does not rerun
preprocessing. It refuses to join across an artifact-rejected window.

Shuffle labels between participants and repeat both splitting protocols:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs window-diagnostic --model rbf_svm --permute-labels
```

This loads the [original EEGPT encoder weights through Braindecode](https://huggingface.co/braindecode/eegpt-pretrained),
which are converted from the [authors' released checkpoint](https://github.com/BINE022/EEGPT).
The encoder stays frozen and in evaluation mode. Each valid five-second
waveform window is resampled from 250 to 256 Hz and split into two four-second
clips. Pretrained channel identities are retained; channels outside EEGPT's
original 19-channel downstream probe montage are excluded. Encoder summary
tokens are averaged over
time, tokens, and clips to form one 512-dimensional vector per participant.
A standardized, class-balanced logistic regression is the linear probe;
regularization is chosen in the inner participant CV. Frozen embeddings are
cached per participant under `outputs/processed/v6/eegpt_frozen/`, and
development results use `outputs/results/v6/baseline_individual/eegpt_frozen/eegpt/`.
No encoder weights are updated, and cohort 2 is not read.

## Exploratory Riemannian covariance baseline (local Mac)

From the repository root, with the project environment activated:

```bash
python -m pip install -r requirements-riemann.txt
python -m src.riemann_baseline --config configs/local.yaml --check-inputs
/usr/bin/caffeinate -i python -u -m src.riemann_baseline --config configs/local.yaml 2>&1 | tee ../training-riemann.log
```

This reuses every accepted development participant's saved `x_clean_eeg`
windows, without downloading or rerunning preprocessing. It estimates a
Ledoit-Wolf covariance matrix for each window and takes their arithmetic mean
per participant. Shrinkage makes the matrix positive definite despite average
reference and channel interpolation. No frequency bands are added or changed.

The classifier pipeline fits an affine-invariant Riemannian tangent-space
reference, feature standardization, and class-balanced logistic regression
inside each training fold. Test-time reference updating is disabled.
Logistic regression C is selected from `[0.001, 0.01, 0.1, 1, 10]` by the existing
inner CV. The existing outer participant folds, repeats, threshold voting,
and subject-level bootstrap summaries are reused. If saved classical baseline
predictions exist, their held-out participant assignments must match exactly.

Results are separate, under
`outputs/results/v6/baseline_individual/riemann_covariance/riemann_lr/` relative
to the local workspace folder. They include covariance summaries, held-out split
assignments, predictions, fold metrics, summary metrics, and bootstrap intervals.
A completed run is reused only if its configuration and source file metadata
match. Concurrent launches are blocked. An interrupted run must restart.
No external artifact is loaded, and no final classifier is locked or externally
evaluated. Treat this as another exploratory comparison, not an independent
confirmation of performance after trying multiple methods.

Synthetic validation (no participant training):

```bash
python -m unittest discover -s tests -p test_riemann_baseline.py -v
```

### Fixed filter-bank extension

An additional exploratory variant separates delta (1–4 Hz), theta (4–8 Hz),
alpha (8–13 Hz), and beta (13–30 Hz) activity before estimating covariance.
The fixed bands are not selected using diagnosis or observed AUC. Each saved
five-second window is filtered independently with a fourth-order Butterworth
SOS forward-backward filter, using two seconds of reflected padding at either
end. Padding and 0.5 seconds at each original edge are discarded to reduce
edge effects; residual boundary effects remain possible with short epochs.
All accepted windows contribute equally, with no new participant exclusions.

Separate tangent references are fitted for the four bands inside each training
fold; their features are concatenated before scaling and logistic regression.
The regularization grid and evaluation splits are identical to the broadband
variant. Original cleaning settings and saved artifacts are unchanged.

```bash
/usr/bin/caffeinate -i python -u -m src.riemann_baseline --config configs/local.yaml --filter-bank 2>&1 | tee ../training-filter-bank-riemann.log
```

Results use `outputs/results/v6/baseline_individual/filter_bank_riemann/filter_bank_riemann_lr/`
relative to the local workspace folder. Neither model is guaranteed to reach
a target AUC. Comparing more variants on the same development participants
increases selection optimism; keep the external cohort reserved for final testing.

## Final exploratory fixed ensemble

The Gaussian process and original broadband Riemannian model can be combined
without refitting, using their saved participant-level out-of-fold predictions:

```bash
python -m src.ensemble_local --config configs/local.yaml --check
python -u -m src.ensemble_local --config configs/local.yaml 2>&1 | tee ../ensemble-final.log
```

For every participant and held-out fold, this takes a fixed 50/50 average of
the two probability scores. It checks matching labels, configuration hashes,
complete participant/repeat/fold coverage, and valid probabilities. It does not
choose weights based on the resulting AUC. Thresholds are the same fixed
average of the two thresholds already derived from each model's training-only
inner folds. Classification metrics use majority votes across repeats; AUC
uses mean held-out probability scores across repeats. No new threshold is
tuned using held-out labels. There is no single final/external threshold yet.

The result is an exploratory comparison because the component models were
chosen after seeing development results; its bootstrap intervals do not
correct for all earlier model-selection attempts. The external cohort remains
untouched. This script does not produce a deployable or locked ensemble.
Results and source-file hashes are saved separately under
`outputs/results/v6/ensemble/gp_riemann_equal_v1/` relative to the local workspace.
`--check` validates inputs without calculating combined performance.

## One external evaluation of the five selected methods

The selected methods are fixed before cohort-2 evaluation: equal GP/Riemannian
ensemble (primary), original Riemannian, Gaussian process, filter-bank
Riemannian, and GNN (four comparison methods).

```bash
python -m src.external_top5 --config configs/local.yaml --check
/usr/bin/caffeinate -i python -u -m src.external_top5 --config configs/local.yaml 2>&1 | tee ../external-top5.log
```

`--check` reads cohort-1 model metadata, development covariance caches and
held-out predictions. It fits nothing and does not access cohort-2 recordings.
The default command then runs these phases in order:

1. Copy the existing final Gaussian-process and GNN locks. Tune each
   Riemannian model's C using cohort-1 CV and refit on all accepted cohort-1
   participants. Riemannian thresholds come from their saved development OOF
   scores. Freeze both pipelines and preserve model hashes, settings and IDs.
2. Freeze the ensemble's equal weights and the equal mean of the two component
   development thresholds. No external threshold selection or calibration is
   performed. Only after all locks and thresholds are saved can prediction begin.
3. Predict all five methods on the same QC-accepted cohort-2 participants.
   Recreate covariance summaries from the existing cleaned cohort-2 windows
   using the frozen feature recipes; reuse each training-fitted tangent
   reference, scaler, and classifier. The GNN uses its training-fitted scaler.
4. Save every model's external scores before reporting metrics. Report ROC-AUC,
   balanced accuracy, sensitivity, specificity, precision, F1, Brier score,
   confusion counts and fixed-threshold subject-bootstrap confidence intervals.

Optional `--prepare-only` stops after freezing the cohort-1 models. No model
is trained on cohort 2. Reports preserve the predefined model order rather than
selecting a new winner. After reviewing external results, changes based on
those results require a fresh independent test set to claim confirmation.

Outputs are under `outputs/results/v6/external_top5_v1/`, relative to the local
workspace folder. The `frozen/` subfolder contains the four component locks and
manifest; `predictions.parquet`, `model_summary.csv`, and per-model bootstrap
and interval files hold the external results. Reruns reuse saved predictions
and refuse changed sources, model locks or recording metadata. A file lock
blocks simultaneous launches. An interrupted preparation reuses completed
final fits with matching inputs; interrupted prediction may recompute scores
until the complete five-model score file is saved. Original development outputs
are preserved. Bootstrap intervals describe uncertainty for these fixed models
and do not correct for the earlier exploratory model comparisons.

Synthetic safety checks (no participant training or external prediction):

```bash
python -m unittest discover -s tests -p test_external_top5.py -v
```

## Local waveform dashboard

Start in the repository root with the project Python environment activated.
Install `requirements-neural.txt` and `requirements-riemann.txt`. For a new
local setup, copy `configs/local.example.yaml` to `configs/local.yaml` and set
the raw-data and output directories before running the pipeline. For an existing
run, use the original configuration that produced your frozen ensemble. The
dashboard checks its fingerprint against the frozen manifest.

The waveform page expects the preprocessing manifest and frozen Gaussian
process and Riemannian logistic regression models. Prepare those files using the
workflow under **One external evaluation of the five selected methods**. The
files stay in your configured local output folder.

```bash
python -m src.waveform_dashboard --config configs/local.yaml
```

The dashboard opens in your browser on the loopback address. Select one
original study BrainVision `.eeg` file that matches the local manifest or a
multichannel EDF with the 50 named study electrodes. The result includes a
cleaned trace, decision threshold, and research model score. The performance
page reports aggregate results for the original study run. The browser can
also display that page directly from `dashboard/index.html`.

Estimate the grouped-CV null distribution with repeated participant-label
permutations (requires the matching real-label diagnostic for the empirical
p-value):

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs window-diagnostic --model gpc --permutation-repeats 100
```

Run tiny participant-level models over regional 30-second PSD sequences:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs tiny-30s gru
.\.venv\Scripts\python.exe -u -m src.train --root outputs tiny-30s gnn
.\.venv\Scripts\python.exe -u -m src.train --root outputs tiny-30s gnn_gru
```

Retest the five shortlisted pipelines head-to-head on identical folds using
regional 30-second median/IQR features and the tiny sequence GRU:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs top5-30s
```

After the development comparison has completed and locked all five pipelines,
evaluate those frozen locks once on Cohort 2:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs top5-30s --external
```

After external evaluation, compute SHAP for the four classical models,
integrated gradients for the tiny GRU, and cross-cohort feature-importance
stability for all five:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --root outputs top5-30s --explain
```

Run `manifest` and `preprocess` before modelling when artifacts are absent or
stale. Use `--external` only after selecting a development model and completing
its development run. See [METHODS.md](docs/METHODS.md) for preprocessing,
metrics, validation, and limitations.
