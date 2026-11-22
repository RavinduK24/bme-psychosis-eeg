# Cross-cohort EEG student prototype

This repository contains a Colab-oriented, leakage-safe baseline pipeline for
OpenNeuro datasets `ds003944` and `ds003947`. It downloads persistent raw data
to Google Drive, validates and preprocesses BrainVision EEG, extracts compact
electrode-by-band spectral features, and evaluates classical models internally
and on a frozen external cohort.

The prototype includes seven classical baselines plus GRU, spatial GNN and
GNN+GRU models. It uses participant-level validation and a frozen external cohort.
See [Colab instructions](docs/COLAB.md), [methods and limitations](docs/METHODS.md)
and the [report guide](docs/REPORT_GUIDE.md).

## Workflow

Run the notebooks in order:

1. `notebooks/BME_data_validity.ipynb`
2. `notebooks/BME_preprocessing.ipynb`
3. `notebooks/BME_baseline.ipynb`
4. `notebooks/BME_gru.ipynb`
5. `notebooks/BME_static_gnn.ipynb`
6. `notebooks/BME_gnn_gru.ipynb`
7. `notebooks/BME_neural_ablations.ipynb` (optional, development only)
8. `notebooks/BME_model_comparison.ipynb`
9. `notebooks/BME_external_validation.ipynb`

Existing local datasets can live in `data/on003944` and `data/on003947`.
Set `project.raw_root` or notebook `RAW_ROOT` to their parent folder and use
`DOWNLOAD=False`. Files must be readable payloads, not broken annex links.

In Colab, mount Google Drive and set `project.drive_root` in
`configs/base.yaml` if the default path is unsuitable. The default layout is:

```text
MyDrive/bme-psychosis-eeg/
  raw/          # immutable NEMAR/OpenNeuro BIDS datasets
  processed/v6/ # current subject artifacts, including cleaned waveforms
  results/v6/   # models, predictions, statistics and figures
  cache/
```

Install all models with `pip install -r requirements-neural.txt` (or only classical
dependencies with `requirements.txt`). The
default downloader reads each pinned NEMAR release manifest over HTTPS,
continues interrupted files from `.part` artifacts, and validates their size
and MD5/Git-object checksum before use. It does not require Bun, DataLad,
git-annex, or the NEMAR CLI. Raw EEG, arrays, models, and outputs are ignored by
Git.

In a fresh Colab runtime, clone the code only; the large datasets remain in
Drive and are reused across sessions:

```bash
git clone https://github.com/RavinduK24/bme-psychosis-eeg.git /content/bme-psychosis-eeg
cd /content/bme-psychosis-eeg
pip install -r requirements-neural.txt
```

If this GitHub repository is private, create a fine-grained GitHub token with
read-only access to this repository and add it in Colab under **Secrets** as
`GITHUB_TOKEN`. The notebooks pass it to Git only for the clone process and do
not write it into the repository URL or Git configuration. Public repositories
do not need this secret.

An optional CLI backend remains available by changing
`project.download_backend` to `nemar` in `configs/base.yaml`, but the HTTPS
backend is recommended for Colab and Google Drive.

## Design rules

- A participant is the independent sample; windows never cross folds.
- `ds003944` is the development cohort and `ds003947` is evaluated only after
  model selection and threshold locking.
- Imputation, scaling, ComBat, and model fitting occur on training folds only.
- All thresholds and model grids are versioned in `configs/base.yaml`.
- QC exclusions never use diagnosis or model performance.

## Why the pipeline is structured this way

- Five-second windows retain a reusable temporal representation, but baseline
  models average them so every participant contributes exactly one independent
  sample. The proposal-aligned feature set combines relative band power,
  normalized spectral entropy, and compact time-domain statistics. A separate
  connectivity family uses debiased squared wPLI in delta, theta, alpha and beta
  with compact global and regional graph summaries.
- Preprocessing applies a 60 Hz notch, 1-40 Hz bandpass, 250 Hz resampling,
  automatic bad-channel interpolation, average reference, and deterministic
  extended-Infomax ICA with ICLabel on a 1–100 Hz copy. The four-subject smoke test is selected
  without diagnosis and covers the available acquisition formats.
- Relative band power is primary because it is less sensitive to recording
  gain; log absolute power remains a prespecified sensitivity analysis.
- `paper_raw` and `paper_cissa` add the FEP paper's six entropy, 17
  statistical, and 15 frequency features per channel. The ciSSA representation
  calculates them across nine frequency-ordered components; both are separate
  exploratory representations, never mixed with proposal or connectivity data.
- Repeated nested CV separates hyperparameter selection from evaluation. The
  final decision threshold is derived from repeated development-cohort
  out-of-fold predictions and is stored with the locked model.
- ComBat uses acquisition batch—not diagnosis—and is fitted after train-only
  imputation in every fold. It is a sensitivity analysis rather than the main
  result.
- `ds003947` is sealed until model selection is complete. A completed external
  run writes a marker and subsequent calls return the saved metrics instead of
  evaluating it again.
- SHAP is calculated only for held-out participants. Spearman correlation
  measures full rank stability, while top-10/top-20 Jaccard uses the true
  intersection-over-union definition.

The reusable implementation lives in `src/`; notebooks only explain and
orchestrate it. Result directories contain predictions, bootstrap draws,
statistics, SHAP arrays/rankings, plots, locked models, and the configuration
hash needed to identify the exact run.

For an exploratory development-only run of one classical model, pass
`--model`, for example `python -m src.train --root outputs baseline
--feature-set proposal --model logistic_regression`. Individual results are
saved under the versioned `results/<version>/baseline_individual/`; only the complete baseline run
performs model selection, creates locked models, and authorizes external
evaluation.

Paper-derived runs require current preprocessing and an individual model:

```powershell
.\.venv\Scripts\python.exe -m src.train --root outputs manifest
.\.venv\Scripts\python.exe -m src.train --root outputs preprocess --force
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set paper_raw --model logistic_regression
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set paper_cissa --model logistic_regression
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set paper_cissa --model paper_svm
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set paper_cissa --model paper_ann
```

For these representations, imputation, standardization, and class-balanced
L1-logistic feature selection are fit inside each training fold. Inner CV tunes
the selector strength. `selected_features.csv` and
`selected_feature_counts.csv` record every outer-fold selection.

`paper_svm` is a standardized, class-balanced RBF SVM; inner CV selects C and
gamma. `paper_ann` is a sigmoid multilayer perceptron with deterministic
training-fold oversampling; inner CV selects hidden-layer size and L2 penalty.
The publication states that Bayesian optimization was used but does not release
code, search spaces, chosen parameters, or the ANN topology. These models are
therefore prespecified leakage-safe adaptations, not exact reproductions.

## Neural models

The GNN uses a fixed nearest-electrode geometry graph, implemented in ordinary
PyTorch. The GRU consumes chronological window features; the hybrid graph-encodes
each window before temporal modelling. All predict once per participant.
Inner folds select hidden size and early-stop epochs; outer folds remain held out.
Completed outer folds resume from Drive. Neural explanations use integrated
gradients; the classical workflow retains SHAP. Both report rank and top-feature
stability. Frozen neural checkpoints and result hashes are stored under the
versioned neural result directory.

Direct cleaned-waveform models are separate from all derived-feature models.
Preprocessing v6 saves artifact-cleaned 5-second windows as `x_clean_eeg`.
EEGNet, a compact 1D CNN, and a temporal convolutional network encode each
window, mean-pool within participant, and optimize one class-weighted loss per
participant. Scaling is fitted on training participants only; folds are always
participant-disjoint. Run them one at a time after preprocessing:

```powershell
cd "D:\PolyU docs\AP\Year 4 Sem 1\BME34145\BME Project"
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eegnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural cnn
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural tcn
```

Only after choosing and locking a development-cohort model, append `--external`
to evaluate that architecture once on cohort 2.

The legacy automated test suite has been removed. Real EEG results must be
obtained by running the pipeline; import and smoke checks do not imply a
performance claim.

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

```powershell
cd "D:\PolyU docs\AP\Year 4 Sem 1\BME34145\BME Project"
.\.venv\Scripts\python.exe -m pip install -r requirements-additional-baselines.txt
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set proposal --model tabpfn
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set wavelet_scattering --model wst_rf
```

TabPFN uses Prior Labs' original `TabPFNClassifier`, pinned to the V2 model
from the [TabPFN publication](https://www.nature.com/articles/s41586-024-08328-6)
via `create_default_for_version(ModelVersion.V2)`. Its first run downloads
weights and may require accepting the Prior Labs license and setting a
`TABPFN_TOKEN`, as described in the [official repository](https://github.com/PriorLabs/TabPFN).
It uses one participant row of existing derived features, median imputation
inside each training fold, and TabPFN's training-class probability balancing.
The `--feature-set` option can select another existing feature family; sets
above TabPFN-2's 500-feature limit use training-fold ANOVA to select 500.

The wavelet model derives new features directly from artifact-cleaned waveform
artifacts, using [Kymatio](https://github.com/kymatio/kymatio)'s `Scattering1D`.
It follows the [2026 wavelet scattering RF paper](https://arxiv.org/abs/2607.05282):
16 electrodes (T3/T4/T5/T6 mapped to T7/T8/P7/P8), 128 Hz, two-second
segments with 50% overlap inside each valid five-second window, Morlet
scattering with `J=7`, `Q=(8,1)`, order 2, and a 200-tree, depth-20,
class-balanced RF. It trains on epochs from training participants only and
averages epoch probabilities for each validation participant. Scattering arrays
are cached per participant under `outputs/processed/v6/wst_rf/` so extraction
can resume. No existing derived features are mixed in.

Both models use the same repeated nested participant CV and
`outputs/results/v6/baseline_individual/<feature-set>/<model>/` layout as the
other individual classical baselines.
The wavelet run is an adaptation: the saved v6 waveforms already underwent
the project's 1–40 Hz, 60 Hz notch, ICA and five-second artifact QC, whereas
the paper used 0.5–45 Hz, 50 Hz notch and different artifact rejection.
The paper's reported accuracy is from a different population and split.
Neither command touches cohort 2 or locks a model for external validation.

## Frozen EEGPT baseline

Additional trainable raw-waveform models (ShallowConvNet, DeepConvNet, and EEG
Conformer) are documented with paper links, adaptations, and separate commands
in [Literature-derived neural models](docs/neural_models.md).

EEGPT is another individual baseline. Install its optional dependency and run
it after the development-cohort feature table has been finalized:

```powershell
cd "D:\PolyU docs\AP\Year 4 Sem 1\BME34145\BME Project"
.\.venv\Scripts\python.exe -m pip install -r requirements-eegpt.txt
.\.venv\Scripts\python.exe -m src.train --root outputs baseline --feature-set eegpt_frozen --model eegpt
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
