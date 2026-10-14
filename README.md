# Cross-cohort EEG baselines for first-episode psychosis

This repository contains a Colab-oriented, leakage-safe baseline pipeline for
OpenNeuro datasets `ds003944` and `ds003947`. It downloads persistent raw data
to Google Drive, validates and preprocesses BrainVision EEG, extracts compact
electrode-by-band spectral features, and evaluates classical models internally
and on a frozen external cohort.

The current milestone intentionally excludes GRU, GNN, and GNN+GRU models.

## Workflow

Run the notebooks in order:

1. `notebooks/BME_data_validity.ipynb`
2. `notebooks/BME_preprocessing.ipynb`
3. `notebooks/BME_baseline.ipynb`
4. `notebooks/BME_external_validation.ipynb`

The two GNN notebooks are placeholders for a later milestone.

In Colab, mount Google Drive and set `project.drive_root` in
`configs/base.yaml` if the default path is unsuitable. The default layout is:

```text
MyDrive/bme-psychosis-eeg/
  raw/          # immutable NEMAR/OpenNeuro BIDS datasets
  processed/v2/ # proposal-aligned subject artifacts and manifests
  results/v2/   # models, predictions, statistics and figures
  cache/
```

Install the Python requirements with `pip install -r requirements.txt`. The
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
pip install -r requirements.txt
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
  normalized spectral entropy, and compact time-domain statistics.
- Preprocessing applies a 60 Hz notch, 1-40 Hz bandpass, 250 Hz resampling,
  automatic bad-channel interpolation, average reference, and deterministic
  extended-Infomax ICA with ICLabel. The four-subject smoke test is selected
  without diagnosis and covers the available acquisition formats.
- Relative band power is primary because it is less sensitive to recording
  gain; log absolute power remains a prespecified sensitivity analysis.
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

## Local verification

The unit tests use synthetic arrays and do not require the EEG downloads:

```bash
pytest -q
```
