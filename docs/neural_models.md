# Literature-derived raw EEG classifiers

These models use cleaned EEG waveforms, not the participant feature table as
predictors. The table supplies participant labels and QC eligibility only.

## Sources

- `shallow_convnet` and `deep_convnet`: Schirrmeister et al. (2017),
  *Deep learning with convolutional neural networks for EEG decoding and visualization*.
  [Original paper](https://doi.org/10.1002/hbm.23730),
  [open text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5655781/).
- `eeg_conformer`: Song et al. (2023), *EEG Conformer: Convolutional Transformer
  for EEG Decoding and Visualization*.
  [Original paper](https://doi.org/10.1109/TNSRE.2022.3230250),
  [authors' implementation](https://github.com/eeyhsong/EEG-Conformer).

These are established EEG decoding architectures, not evidence of performance
on first-episode psychosis or claims of current state-of-the-art accuracy.
The implementations in `src/literature_eeg.py` are project adaptations written
in PyTorch; they are not imported author checkpoints or exact reproductions.

## Architecture and adaptations

| CLI architecture | Window encoder |
|---|---|
| `shallow_convnet` | 25-sample temporal filter, full-montage spatial filter, batch normalization, square, 75-sample average pool/stride 15, safe logarithm, dropout, temporal mean |
| `deep_convnet` | Temporal/spatial first block; four convolution/pooling blocks overall; 10-sample temporal kernels; filter widths w, 2w, 4w, 8w; batch normalization, ELU, max pooling by 3 |
| `eeg_conformer` | 25-sample temporal/full-montage spatial convolutions; 75-sample pool/stride 15; projection; six pre-norm attention blocks, four heads, GELU feed-forward expansion 4; mean and layer normalization |

Widths use the existing inner-CV grid `[8,16]`; Conformer embedding sizes are
32/64. DeepConvNet adds temporal padding of five samples to support the shorter
project inputs. Conformer uses PyTorch attention, four rather than the authors'
ten heads, and temporal mean pooling rather than their flattened classifier.
All three use a participant mean of window embeddings followed by a binary
linear head. This replaces the original trial classification heads. Training
uses the project's AdamW and class-weighted binary cross-entropy, not each
paper's training recipe. No segmentation/reconstruction augmentation is used.

## Shared evaluation

Current configuration uses up to 30 chronologically spaced valid five-second
windows per participant, 50 common channels, and subsampling from the already
1–40 Hz filtered 250 Hz artifacts to 125 Hz (625 samples). The existing loader
uses every second sample; it does not add another anti-alias filter.
Channel scaling is fitted only on training participants. Participant IDs are
split before training: four outer folds repeated five times, with three inner
folds for width selection and early stopping. The positive loss weight is
negative/positive participant count in the current training fold. Padded
windows are excluded before encoding; window count does not multiply a
participant's loss contribution.

Defaults: batch size 2 participants, AdamW learning rate 0.001, weight decay
0.01, dropout 0.3, maximum 30 epochs, patience 5, gradient norm clipped at 1.
Inner CV determines thresholds and training duration. Outer validation data
do not train weights or scaling. Existing fold checkpoint/resume and final
development model saving apply. Cohort 2 is read only with explicit `--external`;
choose and freeze the model/protocol before external evaluation.

## Run separately

No new preprocessing or dependency beyond `requirements-neural.txt` is needed.
GPU is supported through the existing `device: auto` setting.

```powershell
cd "D:\PolyU docs\AP\Year 4 Sem 1\BME34145\BME Project"
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural shallow_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural deep_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eeg_conformer
```

Results are saved under
`outputs/results/v6/raw_neural/raw_v1/<architecture>/` with current defaults.
Changing training settings requires a new `raw_neural.run_name`.
