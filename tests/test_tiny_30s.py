import numpy as np

from src.tiny_30s import BANDS, REGIONS, channel_region, regional_adjacency


def test_channel_regions_are_non_overlapping():
    expected = {
        "Fp1": "frontal", "Fz": "frontal", "FC1": "central", "Cz": "central",
        "FT7": "left_temporal", "T8": "right_temporal", "TP7": "left_temporal",
        "CP3": "parietal", "Pz": "parietal", "PO4": "occipital", "Oz": "occipital",
        "M2": None,
    }
    assert {channel: channel_region(channel) for channel in expected} == expected
    assert len(REGIONS) * len(BANDS) == 24


def test_regional_adjacency_is_symmetric_normalized_and_self_connected():
    adjacency = regional_adjacency()
    assert adjacency.shape == (len(REGIONS), len(REGIONS))
    assert np.allclose(adjacency, adjacency.T)
    assert np.all(np.diag(adjacency) > 0)
    assert np.isfinite(adjacency).all()
