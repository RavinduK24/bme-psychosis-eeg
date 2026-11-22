import numpy as np
import pandas as pd

from src.window_diagnostic import consecutive_blocks, permute_participant_labels


def test_consecutive_blocks_never_cross_rejected_window():
    indices = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13])
    blocks = consecutive_blocks(indices, size=6)
    assert [indices[block].tolist() for block in blocks] == [
        [0, 1, 2, 3, 4, 5],
        [7, 8, 9, 10, 11, 12],
    ]


def test_consecutive_blocks_are_non_overlapping():
    indices = np.arange(13)
    blocks = consecutive_blocks(indices, size=6)
    assert [block.tolist() for block in blocks] == [list(range(6)), list(range(6, 12))]


def test_permutation_is_participant_level_and_preserves_counts():
    table = pd.DataFrame({
        "participant_id": np.repeat(["a", "b", "c", "d"], [2, 3, 2, 4]),
        "label": np.repeat([0, 0, 1, 1], [2, 3, 2, 4]),
    })
    permuted, mapping = permute_participant_labels(table, seed=2026)
    assert permuted.groupby("participant_id")["label"].nunique().eq(1).all()
    assert mapping["original_label"].value_counts().to_dict() == mapping["permuted_label"].value_counts().to_dict()
