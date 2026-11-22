# Reference EEG architectures

The raw EEG branch now uses the published default architectural settings for
EEGNet, ShallowFBCSPNet, Deep4Net, and EEG Conformer, based on the cited author
implementations. These are PyTorch implementations of the reference layers;
they do not load author checkpoints. Participant-level loss and scoring require
pooling each participant's valid five-second windows before one binary output.
That pooling and the final binary head are project adaptations to this dataset
and evaluation protocol.

| CLI name | Reference architecture used |
|---|---|
| `eegnet` | EEGNet-8,2: 128-sample temporal convolution, depthwise full-montage spatial convolution, separable 32-sample convolution, average pools 8 and 16, reference max-norm constraints (kernel and pooling spans scaled from the authors' 128 Hz defaults for 250 Hz input) |
| `shallow_convnet` | ShallowFBCSPNet: 40 temporal/spatial filters, 25-sample temporal kernel, square, 75-sample mean pool with stride 15, safe log, dropout 0.5 |
| `deep_convnet` | Deep4Net: 25/25/50/100/200 filters, 10-sample temporal kernels, full-montage spatial convolution, four max-pooling blocks, dropout 0.5 |
| `eeg_conformer` | Song et al.: 40-dimensional tokens, ten attention heads, six transformer blocks, 25-sample temporal kernel, 75/15 pooling, dropout 0.5 |

Sources: [EEGNet authors' repository](https://github.com/vlawhern/arl-eegmodels),
[Braindecode ShallowFBCSPNet and Deep4Net](https://github.com/braindecode/braindecode),
[EEG Conformer authors' repository](https://github.com/eeyhsong/EEG-Conformer),
and the [Schirrmeister et al. paper](https://doi.org/10.1002/hbm.23730).
The ciSSA feature branch likewise uses the authors' trajectory projection,
conjugate grouping, and diagonal averaging algorithm; its embedding length and
frequency grouping are set by this project because the paper leaves those
parameters unspecified.

The current feature version requires preprocessing again; older artifacts keep
their old preprocessing and model meaning. These architectures use all valid
five-second windows at the configured 250 Hz. Participant splits, fold-local
channel scaling, class-weighted participant loss, and nested CV remain the
project evaluation protocol. The published papers use different datasets,
segment labels, heads, and training protocols, so this is an architecture
transfer rather than a reproduction of their reported results.

Run individual architectures separately:

```powershell
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eegnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural shallow_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural deep_convnet
.\.venv\Scripts\python.exe -m src.train --root outputs raw-neural eeg_conformer
```

Results go under `results/<feature_version>/raw_neural/<run_name>/`. Complete
development training before using `--external` for cohort 2.
