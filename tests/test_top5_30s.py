import numpy as np
import pandas as pd

from src.tiny_30s import BANDS, REGIONS
from src.top5_30s import robust_subject_features


def test_robust_subject_features_use_median_and_iqr():
    sequence = np.stack([
        np.zeros((len(REGIONS), len(BANDS))),
        np.ones((len(REGIONS), len(BANDS))),
        np.full((len(REGIONS), len(BANDS)), 2.0),
    ]).astype(np.float32)
    table = robust_subject_features([sequence], pd.DataFrame({"participant_id": ["sub-1"]}))
    assert table.shape == (1, 49)
    assert table.filter(like="__median").to_numpy().tolist() == [[1.0] * 24]
    assert table.filter(like="__iqr").to_numpy().tolist() == [[1.0] * 24]
