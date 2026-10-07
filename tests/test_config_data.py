import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.data as data_module
from src.config import ProjectPaths, config_hash, load_config
from src.data import build_manifest, common_eeg_channels, run_nemar_download, validate_manifest
from src.features import artifact_is_current


def _write_subject(root: Path, subject: str, task: str = "rest") -> None:
    eeg = root / subject / "eeg"
    eeg.mkdir(parents=True)
    stem = f"{subject}_task-{task}_eeg"
    (eeg / f"{stem}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"DataFile={stem}.eeg\nMarkerFile={stem}.vmrk\n",
        encoding="utf-8",
    )
    (eeg / f"{stem}.eeg").write_bytes(b"synthetic")
    (eeg / f"{stem}.vmrk").write_text("Brain Vision Data Exchange Marker File", encoding="utf-8")
    (eeg / f"{stem}.json").write_text(
        json.dumps({"SamplingFrequency": 1000, "RecordingDuration": 300, "EEGReference": "TP9"}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {"name": ["FP1", "Fz", "Cz", "VEOG"], "type": ["EEG", "EEG", "EEG", "EOG"], "units": ["microV"] * 4}
    ).to_csv(eeg / f"{stem.replace('_eeg', '_channels')}.tsv", sep="\t", index=False)


def test_config_hash_and_paths_are_stable(tmp_path):
    config = load_config()
    assert config_hash(config) == config_hash(config)
    paths = ProjectPaths.from_config(config, tmp_path).create()
    assert paths.processed.name == config["project"]["feature_version"]
    assert all(path.exists() for path in (paths.raw, paths.processed, paths.results, paths.cache))


def test_manifest_validation_and_common_channels(tmp_path):
    config = load_config()
    config["datasets"]["development"]["expected_subjects"] = 2
    config["datasets"]["development"]["expected_labels"] = {"Psychosis": 1, "Control": 1}
    config["datasets"]["external"]["expected_subjects"] = 2
    config["datasets"]["external"]["expected_labels"] = {"Psychosis": 1, "Control": 1}
    config["datasets"]["acquisition_2_in_development"] = ["sub-a2"]
    for role, subjects in {
        "development": [("sub-a1", "Control"), ("sub-a2", "Psychosis")],
        "external": [("sub-b1", "Control"), ("sub-b2", "Psychosis")],
    }.items():
        spec = config["datasets"][role]
        dataset = tmp_path / spec["nemar_id"]
        dataset.mkdir()
        pd.DataFrame(subjects, columns=["participant_id", "type"]).assign(age=20, gender="F").to_csv(
            dataset / "participants.tsv", sep="\t", index=False
        )
        for subject, _ in subjects:
            _write_subject(dataset, subject)
    manifest = build_manifest(tmp_path, config)
    report = validate_manifest(manifest, config)
    assert report["ok"]
    assert report["exact_subject_overlap"] == []
    assert common_eeg_channels(manifest) == ["Fp1", "Fz", "Cz"]


def test_artifact_version_check(tmp_path):
    artifact = tmp_path / "subject.npz"
    np.savez_compressed(artifact, config_hash=np.asarray("abc"))
    assert artifact_is_current(artifact, "abc")
    assert not artifact_is_current(artifact, "other")


def test_nemar_download_is_resumable(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(data_module.shutil, "which", lambda _: "nemar")
    monkeypatch.setattr(
        data_module.subprocess,
        "run",
        lambda command, cwd, check: calls.append((command, Path(cwd), check)),
    )
    target = run_nemar_download("on003944", tmp_path, "1.0.0")
    assert calls[0][0] == ["nemar", "dataset", "download", "on003944"]
    assert calls[1][0] == ["git", "checkout", "--detach", "v1.0.0"]
    assert calls[2][0] == ["nemar", "dataset", "get", "."]
    target.mkdir()
    run_nemar_download("on003944", tmp_path, "1.0.0")
    assert calls[-2][0] == ["git", "checkout", "--detach", "v1.0.0"]
    assert calls[-1][0] == ["nemar", "dataset", "get", "."]
    assert calls[-1][1] == target
