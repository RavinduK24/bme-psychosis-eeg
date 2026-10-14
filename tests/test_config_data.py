import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.data as data_module
from src.config import ProjectPaths, config_hash, load_config
from src.data import (
    _brainvision_companions,
    _file_checksum,
    build_manifest,
    common_eeg_channels,
    run_nemar_download,
    run_nemar_http_download,
    validate_manifest,
)
from src.features import artifact_is_current


def _write_subject(root: Path, subject: str, task: str = "rest", include_marker: bool = True) -> None:
    eeg = root / subject / "eeg"
    eeg.mkdir(parents=True)
    stem = f"{subject}_task-{task}_eeg"
    marker_line = f"MarkerFile={stem}.vmrk\n" if include_marker else ""
    (eeg / f"{stem}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"DataFile={stem}.eeg\n{marker_line}",
        encoding="utf-8",
    )
    (eeg / f"{stem}.eeg").write_bytes(b"synthetic")
    if include_marker:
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
        for index, (subject, _) in enumerate(subjects):
            _write_subject(dataset, subject, include_marker=index != 0)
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
    (tmp_path / "on003944").mkdir()
    target = run_nemar_download("on003944", tmp_path, "1.0.0", backend="nemar")
    assert calls[0][0] == ["nemar", "dataset", "download", "on003944", "--resume"]
    assert calls[0][1] == tmp_path
    run_nemar_download("on003944", tmp_path, "1.0.0", backend="nemar")
    assert calls[-1][0] == ["nemar", "dataset", "download", "on003944", "--resume"]
    assert calls[-1][1] == tmp_path
    assert target == tmp_path / "on003944"


def test_nemar_manifest_checksum_algorithms(tmp_path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"hello world\n")
    assert _file_checksum(payload, "md5") == "6f5902ac237024bdd0c176cb93063dc4"
    assert _file_checksum(payload, "git") == "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"


def test_brainvision_marker_is_optional_but_declared_marker_is_required(tmp_path):
    header = tmp_path / "sub-001_task-rest_eeg.vhdr"
    data_file = tmp_path / "sub-001_task-rest_eeg.eeg"
    data_file.write_bytes(b"synthetic")
    header.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"DataFile={data_file.name}\n",
        encoding="utf-8",
    )
    resolved_data, resolved_marker = _brainvision_companions(header)
    assert resolved_data == data_file
    assert resolved_marker is None

    header.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"DataFile={data_file.name}\nMarkerFile=missing.vmrk\n",
        encoding="utf-8",
    )
    _, resolved_marker = _brainvision_companions(header)
    assert resolved_marker == tmp_path / "missing.vmrk"
    assert not resolved_marker.exists()


def test_http_manifest_download_is_verified_and_resumable(tmp_path, monkeypatch):
    content = b"synthetic brainvision data"
    manifest = [
        {
            "path": "sub-001/eeg/sub-001_task-Rest_eeg.eeg",
            "size": len(content),
            "checksum_algorithm": "md5",
            "checksum": "e5a5d4ec2edcd545603c590a7a55c88b",
            "bytes_url": "https://example.test/file",
        }
    ]
    calls = []

    class FakeResponse:
        def __init__(self, payload=None, json_payload=None, status_code=200):
            self.content = payload or b""
            self._json = json_payload
            self.status_code = status_code

        def json(self):
            return self._json

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield self.content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("manifest.json"):
            payload = json.dumps(manifest).encode()
            return FakeResponse(payload=payload, json_payload=manifest)
        return FakeResponse(payload=content)

    monkeypatch.setattr(data_module.requests, "get", fake_get)
    target = run_nemar_http_download("on-test", tmp_path, "1.0.0")
    downloaded = target / manifest[0]["path"]
    assert downloaded.read_bytes() == content
    assert (target / ".bme_http_download.json").exists()
    first_call_count = len(calls)
    run_nemar_http_download("on-test", tmp_path, "1.0.0")
    assert len(calls) == first_call_count + 1

    # A marker written before the regular-file validation schema must not
    # authorize size-only reuse. This models legacy Google Drive git-annex
    # placeholders that can report the expected target size but cannot be read.
    downloaded.write_bytes(b"x" * len(content))
    marker_path = target / ".bme_http_download.json"
    legacy_marker = json.loads(marker_path.read_text(encoding="utf-8"))
    legacy_marker.pop("schema")
    marker_path.write_text(json.dumps(legacy_marker), encoding="utf-8")
    calls_before_repair = len(calls)
    run_nemar_http_download("on-test", tmp_path, "1.0.0")
    assert downloaded.read_bytes() == content
    assert len(calls) == calls_before_repair + 2
