# Running the project

1. Put usable `on003944/` and `on003947/` folders under
   `MyDrive/bme-psychosis-eeg/raw/`. Keep actual binary files; broken annex links
   cannot be used. Set `RAW_ROOT` in each notebook if your parent folder differs.
2. Open notebooks from the GitHub repository in Colab. For the private repo,
   store a repository-read token in Colab Secrets as `GITHUB_TOKEN`. Never paste
   the token into notebook code, output or a Git remote URL.
3. Run the setup cell and wait for installation. It mounts Drive and pulls code.
   If you pulled updated Python after importing `src`, restart the runtime.
4. Run `BME_data_validity.ipynb` with `DOWNLOAD=False` for existing data.
   Only use `True` if you deliberately want the HTTPS downloader to repair or
   obtain files. It is not necessary to re-upload data each session.
5. Run the four-subject preprocessing smoke step. Review exclusion reasons and
   shapes. Then set `RUN_FULL=True` in `BME_preprocessing.ipynb`. Modelling needs
   a QC decision for every participant, with operational failures repaired.
6. Run `BME_baseline.ipynb`, then `BME_gru.ipynb`, `BME_static_gnn.ipynb` and
   `BME_gnn_gru.ipynb`. Use a GPU runtime for neural training where available.
   Neural explanations use CPU. Full nested CV can take hours; durations depend
   on recording length, hardware and SHAP. Watch per-fold progress.
7. Optionally run the development-only `BME_neural_ablations.ipynb`.
8. Run `BME_model_comparison.ipynb` to freeze development selection.
9. Set `RUN_EXTERNAL=True` in `BME_external_validation.ipynb` once all locks
   exist. Read CSV tables and figures under `results/v4/comparison/prototype_v1`.

No four-participant classifier smoke result should be presented as validation.
The four-person smoke is for preprocessing only; neural training requires enough
subjects of each class for outer and inner folds. To debug training, use a
separate config with fewer repeats/epochs and a distinct `neural.run_name`;
do not mix those results with the main study.

## Local execution

Install `requirements-neural.txt` in a virtual environment. Local notebooks
automatically resolve raw data from this repository's `data/` and write to
`outputs/`. They enable `project.materialize_local_annex`: a separate regular-file
view is created under `outputs/cache/materialized_raw` from payloads already in
the local Git annex store. Originals are unchanged. On the same disk this uses
hard links; otherwise it copies files and needs additional storage. If you have
ordinary downloaded folders without Git metadata, set that flag to `False`.
The expected local folders are:

```text
data/on003944/participants.tsv
data/on003944/sub-*/eeg/*.vhdr
data/on003944/sub-*/eeg/*.eeg
data/on003947/participants.tsv
data/on003947/sub-*/eeg/*.vhdr
data/on003947/sub-*/eeg/*.eeg
```

CLI equivalents (set `project.raw_root` in your config for the local `data/`):

```bash
python -m src.train --root outputs manifest
python -m src.train --root outputs preprocess --limit 4
python -m src.train --root outputs preprocess
python -m src.train --root outputs baseline
python -m src.train --root outputs baseline --feature-set proposal --model logistic_regression
python -m src.train --root outputs neural gru
python -m src.train --root outputs neural gnn
python -m src.train --root outputs neural gnn_gru
```

Use the comparison and external notebooks for the complete final report.
Changing preprocessing creates new artifact hashes; changing model settings
requires a distinct neural run name. A neural model-setting change alone does
not alter existing input tensors, but do not rerun preprocessing with a changed
whole-project configuration unless you intend its artifact hash to change.

## Troubleshooting

- **Incomplete BrainVision recordings:** verify that `.vhdr` opens as text and
  that its `DataFile=` target is a readable binary file. Directory entries or
  successful Git clones do not prove payloads exist. Preserve data while
  replacing broken links with a complete downloaded copy.
- **All participants fail QC:** inspect `qc_summary.csv`; do not loosen rules
  based on model performance. A label-blinded preprocessing pilot may justify
  a documented new preprocessing version.
- **Unknown ComBat batch:** do not fit the harmonizer on external subjects.
  Report that sensitivity as unsupported for an unseen batch.
- **Configuration mismatch:** use the saved config for that run or start a new
  run name before external evaluation. Do not overwrite frozen model artifacts.
- **Out of memory:** decrease batch size in a new run. A `max_windows` cap changes
  the experiment and must be reported; CPU training is slower but supported.
- **Interrupted neural training:** rerun the same notebook/config. Completed
  outer folds resume; the in-progress fold and final refit restart.

Raw data, processed arrays, model weights and results are ignored by Git.
Only source code, configuration, documentation and unexecuted notebooks belong
in the repository. Existing tests are retained; no new permanent tests are
required for this student prototype.
