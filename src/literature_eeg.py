"""Reference EEG decoders adapted to participant-level evaluation.

The convolutional and attention blocks follow the published author code. A
participant contains variable numbers of windows, so the reference window
representation is pooled within participant before the project-level head.
"""
from __future__ import annotations

import torch
from torch import nn


LITERATURE_ARCHITECTURES = ("shallow_convnet", "deep_convnet", "eeg_conformer")


class ShallowEncoder(nn.Module):
    """Schirrmeister ShallowFBCSPNet feature extractor."""

    def __init__(self, channels, width=40, dropout=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, width, (1, 25), bias=True)
        self.spatial = nn.Conv2d(width, width, (channels, 1), bias=False)
        self.batch_norm = nn.BatchNorm2d(width, eps=1e-5, momentum=0.1)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.batch_norm(self.spatial(self.temporal(x.unsqueeze(1))))
        x = self.pool(x.square()).clamp_min(1e-6).log()
        return self.dropout(x).flatten(1)


class DeepEncoder(nn.Module):
    """Schirrmeister Deep4Net convolutional feature extractor."""

    def __init__(self, channels, width=25, dropout=0.5):
        super().__init__()
        blocks = [
            nn.Conv2d(1, width, (1, 10)),
            nn.Conv2d(width, width, (channels, 1), bias=False),
            nn.BatchNorm2d(width, eps=1e-5, momentum=0.1), nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        ]
        incoming = width
        for outgoing in (width * 2, width * 4, width * 8):
            blocks.extend([
                nn.Dropout(dropout), nn.Conv2d(incoming, outgoing, (1, 10), bias=False),
                nn.BatchNorm2d(outgoing, eps=1e-5, momentum=0.1), nn.ELU(),
                nn.MaxPool2d((1, 3), stride=(1, 3)),
            ])
            incoming = outgoing
        blocks.append(nn.Dropout(dropout))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x.unsqueeze(1)).flatten(1)


class PatchEmbedding(nn.Module):
    """EEG Conformer convolutional tokenizer (Song et al. reference code)."""

    def __init__(self, channels, emb_size=40, dropout=0.5):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25)),
            nn.Conv2d(40, 40, (channels, 1)),
            nn.BatchNorm2d(40), nn.ELU(),
            nn.AvgPool2d((1, 75), stride=(1, 15)), nn.Dropout(dropout),
            nn.Conv2d(40, emb_size, (1, 1)),
        )

    def forward(self, x):
        return self.projection(x.unsqueeze(1)).squeeze(2).transpose(1, 2)


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.projection = nn.Linear(emb_size, emb_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, tokens, features = x.shape
        def split(layer):
            return layer(x).reshape(batch, tokens, self.num_heads, features // self.num_heads).transpose(1, 2)
        queries, keys, values = split(self.queries), split(self.keys), split(self.values)
        attention = torch.softmax(queries @ keys.transpose(-2, -1) / features**0.5, dim=-1)
        output = (self.dropout(attention) @ values).transpose(1, 2).reshape(batch, tokens, features)
        return self.projection(output)


class TransformerBlock(nn.Module):
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5, expansion=4):
        super().__init__()
        self.attention = nn.Sequential(nn.LayerNorm(emb_size), MultiHeadAttention(emb_size, num_heads, dropout), nn.Dropout(dropout))
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(emb_size), nn.Linear(emb_size, emb_size * expansion), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(emb_size * expansion, emb_size), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.feed_forward(x)


class ConformerEncoder(nn.Module):
    """Song et al. six-block, 40-dimensional, ten-head encoder."""

    def __init__(self, channels, width=40, dropout=0.5):
        super().__init__()
        if width != 40:
            raise ValueError("Reference EEG Conformer embedding size is 40")
        self.patch = PatchEmbedding(channels, emb_size=40, dropout=dropout)
        self.blocks = nn.Sequential(*(TransformerBlock(40, 10, dropout) for _ in range(6)))
        self.norm = nn.LayerNorm(40)

    def forward(self, x):
        # Match the reference global token mean and normalization; the
        # participant-level linear head replaces its trial classifier.
        return self.norm(self.blocks(self.patch(x)).mean(dim=1))


def build_literature_encoder(architecture, channels, samples, width, dropout):
    if architecture == "shallow_convnet":
        encoder = ShallowEncoder(channels, 40, 0.5)
        temporal = (samples - 25 + 1 - 75) // 15 + 1
        return encoder, 40 * temporal
    if architecture == "deep_convnet":
        encoder = DeepEncoder(channels, 25, 0.5)
        temporal = samples
        for _ in range(4):
            temporal = (temporal - 9 - 3) // 3 + 1
        return encoder, 200 * temporal
    if architecture == "eeg_conformer":
        encoder = ConformerEncoder(channels, 40, 0.5)
        return encoder, 40
    raise ValueError(f"Unknown literature architecture: {architecture}")
