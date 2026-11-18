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
