"""EEG architecture adaptations; sources and deviations: docs/neural_models.md.

Each encoder takes (windows, channels, samples) and returns window embeddings.
Participant aggregation and training remain in raw_neural.py.
"""
from torch import nn


LITERATURE_ARCHITECTURES = ("shallow_convnet", "deep_convnet", "eeg_conformer")


class ShallowEncoder(nn.Module):
    """Schirrmeister et al.: temporal/spatial filters and log mean-square power."""

    def __init__(self, channels, width, dropout):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv2d(1, width, (1, 25)),
            nn.Conv2d(width, width, (channels, 1), bias=False),
            nn.BatchNorm2d(width),
        )
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        power = self.pool(self.filters(x.unsqueeze(1)).square())
        return self.dropout(power.clamp_min(1e-6).log()).mean(dim=(2, 3))


class DeepEncoder(nn.Module):
    """Four temporal blocks with a spatial filter in the first block."""

    def __init__(self, channels, width, dropout):
        super().__init__()
        layers = [
            nn.Conv2d(1, width, (1, 10), padding=(0, 5)),
            nn.Conv2d(width, width, (channels, 1), bias=False),
            nn.BatchNorm2d(width), nn.ELU(), nn.MaxPool2d((1, 3)),
        ]
        for multiplier in (2, 4, 8):
            layers.extend([
                nn.Dropout(dropout),
                nn.Conv2d(width * multiplier // 2, width * multiplier,
                          (1, 10), padding=(0, 5), bias=False),
                nn.BatchNorm2d(width * multiplier), nn.ELU(),
                nn.MaxPool2d((1, 3)),
            ])
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x.unsqueeze(1)).mean(dim=(2, 3))


class ConformerEncoder(nn.Module):
    """Song et al. convolutional tokenization followed by self-attention."""

    def __init__(self, channels, width, dropout):
        super().__init__()
        features = width * 4
        self.tokens = nn.Sequential(
            nn.Conv2d(1, features, (1, 25)),
            nn.Conv2d(features, features, (channels, 1)),
            nn.BatchNorm2d(features), nn.ELU(),
            nn.AvgPool2d((1, 75), stride=(1, 15)), nn.Dropout(dropout),
            nn.Conv2d(features, features, 1),
        )
        # Construct independent layers (rather than cloning identical weights).
        self.attention = nn.ModuleList([
            nn.TransformerEncoderLayer(
                features, nhead=4, dim_feedforward=features * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(6)
        ])
        self.norm = nn.LayerNorm(features)

    def forward(self, x):
        tokens = self.tokens(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
        for layer in self.attention:
            tokens = layer(tokens)
        return self.norm(tokens.mean(dim=1))


def build_literature_encoder(architecture, channels, samples, width, dropout):
    if samples < 99:
        raise ValueError("Literature EEG encoders require at least 99 samples per window")
    if architecture == "shallow_convnet":
        return ShallowEncoder(channels, width, dropout), width
    if architecture == "deep_convnet":
        return DeepEncoder(channels, width, dropout), width * 8
    if architecture == "eeg_conformer":
        return ConformerEncoder(channels, width, dropout), width * 4
    raise ValueError(f"Unknown literature architecture: {architecture}")
