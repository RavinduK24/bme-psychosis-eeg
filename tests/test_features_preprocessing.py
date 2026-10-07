import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features import aggregate_subject_artifacts, extract_bandpower, feature_names
from src.preprocessing import detect_bad_channels, valid_window_mask


def test_bandpower_shapes_and_alpha_dominance():
    sfreq = 250
    time = np.arange(0, 5, 1 / sfreq)
    alpha = np.sin(2 * np.pi * 10 * time)
    windows = np.stack([np.stack([alpha, 0.5 * alpha]) for _ in range(3)])
    bands = load_config()["preprocessing"]["bands"]
    absolute, relative, names = extract_bandpower(windows, sfreq, bands)
    assert absolute.shape == (3, 2, 4)
    assert relative.shape == (3, 2, 4)
    assert names == ["delta", "theta", "alpha", "beta"]
    assert np.all(relative[..., names.index("alpha")] > 0.95)
    assert len(feature_names(["Fz", "Cz"], names, "rel")) == 8


def test_bad_channel_and_window_detection():
    settings = load_config()["preprocessing"]
    sfreq = 250
    rng = np.random.default_rng(7)
    data = rng.normal(scale=10e-6, size=(4, sfreq * 20))
    data[0] = 0
    report = detect_bad_channels(data, sfreq, settings)
    assert report["flat"][0]
    windows = rng.normal(scale=10e-6, size=(4, 3, sfreq * 5))
    windows[1, 0, 10] = 1e-3
    windows[2, 1] = 0
    mask, _ = valid_window_mask(windows, settings)
    assert mask.tolist() == [True, False, False, True]


def test_artifact_aggregation_enforces_channel_order_and_finite_tensors(tmp_path):
    root = tmp_path / "subjects"
    cohort = root / "ds003944"
    cohort.mkdir(parents=True)
    manifest = pd.DataFrame(
        [
            {
                "participant_id": "sub-1",
                "cohort": "ds003944",
                "role": "development",
                "label": 0,
                "diagnosis": "Control",
                "acquisition": "a",
                "age": 20,
                "sex": "F",
                "artifact_path": str(cohort / "sub-1.npz"),
            },
            {
                "participant_id": "sub-2",
                "cohort": "ds003944",
                "role": "development",
                "label": 1,
                "diagnosis": "Psychosis",
                "acquisition": "b",
                "age": 21,
                "sex": "M",
                "artifact_path": str(cohort / "sub-2.npz"),
            },
        ]
    )

    def write(path, channels, value=1.0):
        tensor = np.full((3, 2, 4), value, dtype=np.float32)
        np.savez_compressed(
            path,
            x_relative=tensor,
            x_log_absolute=tensor,
            channels=np.asarray(channels),
            bands=np.asarray(["delta", "theta", "alpha", "beta"]),
            qc_pass=np.asarray(True),
            exclusion_reason=np.asarray(""),
            n_valid_windows=np.asarray(3),
        )

    write(cohort / "sub-1.npz", ["Fz", "Cz"])
    write(cohort / "sub-2.npz", ["Fz", "Cz"])
    table = aggregate_subject_artifacts(manifest, root, tmp_path / "features.parquet")
    assert len(table.filter(like="__rel").columns) == 8
    assert np.isfinite(table.filter(regex="__(rel|logabs)$").to_numpy()).all()
    write(cohort / "sub-2.npz", ["Cz", "Fz"])
    with pytest.raises(ValueError, match="schema mismatch"):
        aggregate_subject_artifacts(manifest, root, tmp_path / "bad.parquet")
