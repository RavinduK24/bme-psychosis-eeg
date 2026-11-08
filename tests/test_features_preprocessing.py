import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features import (
    aggregate_subject_artifacts,
    connectivity_graph_features,
    extract_bandpower,
    extract_debiased_wpli,
    extract_entropy_and_statistics,
    feature_names,
)
from src.preprocessing import detect_bad_channels, representative_smoke_indices, valid_window_mask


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


def test_entropy_and_statistical_feature_contract():
    sfreq = 250
    time = np.arange(0, 5, 1 / sfreq)
    windows = np.stack([np.stack([np.sin(2 * np.pi * 10 * time), np.cos(2 * np.pi * 6 * time)])])
    entropy, statistics, entropy_names, statistical_names = extract_entropy_and_statistics(windows, sfreq)
    assert entropy.shape == (1, 2, 1)
    assert statistics.shape == (1, 2, 5)
    assert entropy_names == ["spectral_entropy"]
    assert statistical_names == ["variance_uv2", "rms_uv", "peak_to_peak_uv", "skewness", "kurtosis"]
    assert np.isfinite(entropy).all() and np.isfinite(statistics).all()
    assert np.all((entropy >= 0) & (entropy <= 1))


def test_debiased_wpli_and_connectivity_feature_contract():
    sfreq = 250
    time = np.arange(0, 5, 1 / sfreq)
    rng = np.random.default_rng(11)
    windows = []
    for _ in range(12):
        phase = rng.uniform(0, 2 * np.pi)
        source = np.sin(2 * np.pi * 10 * time + phase)
        lagged = np.sin(2 * np.pi * 10 * time + phase - np.pi / 3)
        noise = rng.normal(size=len(time))
        windows.append(np.stack([source, lagged, noise]))
    bands = load_config()["preprocessing"]["bands"]
    matrices, names = extract_debiased_wpli(np.asarray(windows), sfreq, bands)
    assert matrices.shape == (4, 3, 3)
    assert names == ["delta", "theta", "alpha", "beta"]
    assert np.isfinite(matrices).all()
    assert np.all((matrices >= 0) & (matrices <= 1))
    assert np.allclose(matrices, matrices.transpose(0, 2, 1))
    assert np.allclose(np.diagonal(matrices, axis1=1, axis2=2), 0)
    assert matrices[names.index("alpha"), 0, 1] > 0.95
    features, feature_names = connectivity_graph_features(
        matrices,
        names,
        ["F3", "F4", "Cz"],
    )
    assert features.shape == (44,)
    assert len(feature_names) == 44
    assert all(name.endswith("__connectivity") for name in feature_names)
    assert np.isfinite(features).all()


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
            x_entropy=np.full((3, 2, 1), value, dtype=np.float32),
            x_statistical=np.full((3, 2, 5), value, dtype=np.float32),
            x_connectivity=np.stack([
                np.asarray([[0.0, value / 2], [value / 2, 0.0]], dtype=np.float32)
                for _ in range(4)
            ]),
            channels=np.asarray(channels),
            bands=np.asarray(["delta", "theta", "alpha", "beta"]),
            entropy_names=np.asarray(["spectral_entropy"]),
            statistical_names=np.asarray(["variance_uv2", "rms_uv", "peak_to_peak_uv", "skewness", "kurtosis"]),
            qc_pass=np.asarray(True),
            exclusion_reason=np.asarray(""),
            n_valid_windows=np.asarray(3),
        )

    write(cohort / "sub-1.npz", ["Fz", "Cz"])
    write(cohort / "sub-2.npz", ["Fz", "Cz"])
    table = aggregate_subject_artifacts(manifest, root, tmp_path / "features.parquet")
    assert len(table.filter(like="__rel").columns) == 8
    assert len(table.filter(like="__entropy").columns) == 2
    assert len(table.filter(like="__stat").columns) == 10
    assert len(table.filter(like="__connectivity").columns) == 44
    assert np.isfinite(table.filter(regex="__(rel|logabs)$").to_numpy()).all()
    write(cohort / "sub-2.npz", ["Cz", "Fz"])
    with pytest.raises(ValueError, match="schema mismatch"):
        aggregate_subject_artifacts(manifest, root, tmp_path / "bad.parquet")


def test_representative_smoke_indices_are_label_blinded_and_cover_formats():
    manifest = pd.DataFrame(
        {
            "role": ["development", "development", "development", "external", "external"],
            "acquisition": ["a1", "a1", "a2", "a2", "a2"],
            "sampling_frequency": [1000, 1000, 1000, 1000, 3000],
            "label": [0, 1, 1, 0, 1],
        }
    )
    selected = representative_smoke_indices(manifest, 4)
    observed = manifest.loc[selected, ["role", "acquisition", "sampling_frequency"]]
    assert len(selected) == 4
    assert len(observed.drop_duplicates()) == 4
