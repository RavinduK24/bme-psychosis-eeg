"""Dataset download, BIDS inventory, and processed-feature loading."""

from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
import time
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import requests


LABEL_MAP = {"Control": 0, "Psychosis": 1}
HTTP_DOWNLOAD_MARKER_SCHEMA = 2


def materialize_local_dataset(source: str | Path, destination: str | Path, subjects=None) -> Path:
    """Create a regular-file view of a local annex checkout without changing it.

    Windows cannot always open Linux-created annex links. The payloads can
    nevertheless exist under .git/annex/objects. Hard-link those bytes into a
    separate cache folder (copy if linking is unsupported). No network is used.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("Materialized view must be outside the source dataset")
    listing = subprocess.run(["git", "-C", str(source), "ls-tree", "-r", "-z", "HEAD"], check=True, capture_output=True).stdout
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        info, relative_bytes = entry.split(b"\t", 1)
        mode, kind, blob = info.decode().split()
        relative = Path(relative_bytes.decode("utf-8"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe dataset entry")
        if subjects and relative.parts[0].startswith("sub-") and relative.parts[0] not in subjects:
            continue
        origin = source / relative
        if mode == "120000":
            link = subprocess.run(["git", "-C", str(source), "cat-file", "blob", blob], check=True, capture_output=True, text=True).stdout.strip()
            origin = (origin.parent / link).resolve()
            annex = source / ".git" / "annex" / "objects"
            if annex not in origin.parents:
                raise ValueError(f"Link outside local annex store: {relative}")
        if not origin.is_file():
            raise FileNotFoundError(f"Local payload is missing: {origin}")
        with origin.open("rb") as handle:
            handle.read(1)
        size = origin.stat().st_size
        match = re.match(r"MD5E-s(\d+)--", origin.name)
        if match and size != int(match.group(1)):
            raise ValueError(f"Truncated local annex payload: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and not target.is_symlink() and target.stat().st_size == size:
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Unexpected existing cache file: {target}")
        try:
            os.link(origin, target)
        except OSError:
            shutil.copyfile(origin, target)
    return destination


def canonical_channel_name(name: str) -> str:
    """Normalize common 10-10 capitalization without changing custom names."""
    value = str(name).strip()
    upper = value.upper()
    if upper.startswith("FP"):
        value = "Fp" + value[2:]
    if value.upper().endswith("Z"):
        value = value[:-1] + "z"
    aliases = {"VEOG": "VEOG", "HEOG": "HEOG", "ECG": "ECG", "EKG": "ECG"}
    return aliases.get(upper, value)


def _file_checksum(path: Path, algorithm: str) -> str:
    """Calculate checksums used by the NEMAR version manifest."""
    normalized = algorithm.lower()
    if normalized == "md5":
        digest = hashlib.md5()
    elif normalized == "git":
        digest = hashlib.sha1()
        digest.update(f"blob {path.stat().st_size}\0".encode())
    else:
        raise ValueError(f"Unsupported NEMAR checksum algorithm: {algorithm}")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_entry_is_valid(path: Path, entry: Mapping[str, Any], verify_checksum: bool) -> bool:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size != int(entry["size"]):
            return False
        return not verify_checksum or _file_checksum(path, str(entry["checksum_algorithm"])) == str(entry["checksum"])
    except OSError:
        # Broken git-annex links on Google Drive can report the target size via
        # stat/lstat even though opening the target fails. They are never valid
        # reusable dataset files.
        return False


def run_nemar_http_download(
    nemar_id: str,
    raw_root: str | Path,
    version: str,
    subjects: Sequence[str] | None = None,
    *,
    retries: int = 3,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Resume a version-pinned NEMAR download using its public HTTP manifest."""
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / nemar_id
    target.mkdir(parents=True, exist_ok=True)
    release = version if str(version).startswith("v") else f"v{version}"
    manifest_url = f"https://data.nemar.org/{nemar_id}/{release}/manifest.json"
    manifest_response = requests.get(manifest_url, timeout=(15, 120))
    manifest_response.raise_for_status()
    manifest_bytes = manifest_response.content
    entries = manifest_response.json()
    if not isinstance(entries, list):
        raise RuntimeError(f"Unexpected NEMAR manifest format at {manifest_url}")
    if subjects:
        requested = {str(subject) for subject in subjects}
        entries = [
            entry
            for entry in entries
            if not str(entry["path"]).startswith("sub-")
            or str(entry["path"]).split("/", 1)[0] in requested
        ]
    marker_path = target / ".bme_http_download.json"
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    marker = {}
    if marker_path.exists():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            marker = {}
    trust_sizes = (
        marker.get("schema") == HTTP_DOWNLOAD_MARKER_SCHEMA
        and marker.get("manifest_sha256") == manifest_hash
        and marker.get("complete") is True
    )

    total = len(entries)
    for position, entry in enumerate(entries, start=1):
        relative = Path(str(entry["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe path in NEMAR manifest: {relative}")
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if _manifest_entry_is_valid(destination, entry, verify_checksum=not trust_sizes):
            continue
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        partial = destination.with_name(destination.name + ".part")
        expected_size = int(entry["size"])
        url = str(entry.get("bytes_url") or entry["url"])
        for attempt in range(retries):
            if partial.is_symlink():
                partial.unlink()
            current_size = partial.stat().st_size if partial.exists() else 0
            if current_size == expected_size:
                if _manifest_entry_is_valid(partial, entry, verify_checksum=True):
                    partial.replace(destination)
                    if _manifest_entry_is_valid(destination, entry, verify_checksum=True):
                        break
                    destination.unlink(missing_ok=True)
                    if attempt + 1 >= retries:
                        raise RuntimeError(f"Google Drive did not finalize {relative} as a regular file")
                    time.sleep(2**attempt)
                    continue
                partial.unlink(missing_ok=True)
                current_size = 0
            if current_size > expected_size:
                partial.unlink()
                current_size = 0
            headers = {"Range": f"bytes={current_size}-"} if current_size else {}
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(15, 300)) as response:
                    response.raise_for_status()
                    append = current_size > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    with partial.open(mode) as handle:
                        for chunk in response.iter_content(chunk_size=chunk_size):
                            if chunk:
                                handle.write(chunk)
                if _manifest_entry_is_valid(partial, entry, verify_checksum=True):
                    partial.replace(destination)
                    if _manifest_entry_is_valid(destination, entry, verify_checksum=True):
                        break
                    destination.unlink(missing_ok=True)
                    raise IOError(f"Finalized file is not a valid regular file: {relative}")
                partial.unlink(missing_ok=True)
                raise IOError(f"Size or checksum mismatch for {relative}")
            except (OSError, requests.RequestException) as error:
                if attempt + 1 >= retries:
                    raise RuntimeError(f"Failed to download {relative} after {retries} attempts") from error
                time.sleep(2**attempt)
        if position == 1 or position % 10 == 0 or position == total:
            print(f"{nemar_id} {release}: verified {position}/{total} files")
    marker_path.write_text(
        json.dumps(
            {
                "schema": HTTP_DOWNLOAD_MARKER_SCHEMA,
                "dataset": nemar_id,
                "version": release,
                "manifest_sha256": manifest_hash,
                "files": total,
                "complete": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def _run_nemar_cli_download(
    nemar_id: str,
    raw_root: str | Path,
    subjects: Sequence[str] | None = None,
    executable: str = "nemar",
) -> Path:
    """Download or resume using the optional NEMAR CLI backend."""
    if shutil.which(executable) is None:
        raise RuntimeError("nemar-cli is missing; run `npm install -g nemar-cli` first")
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / nemar_id
    command = [executable, "dataset", "download", nemar_id]
    if target.exists():
        # A failed first download can leave Git metadata before git-annex is
        # initialized. `dataset get` cannot recover that state; the CLI's
        # supported recovery path is `dataset download <id> --resume` from the
        # parent directory.
        command.append("--resume")
    if subjects:
        command.extend(["--subjects", ",".join(subjects)])
    try:
        subprocess.run(command, cwd=root, check=True)
    except subprocess.CalledProcessError:
        if "--resume" in command or not target.exists():
            raise
        subprocess.run(
            [executable, "dataset", "download", nemar_id, "--resume"],
            cwd=root,
            check=True,
        )
    return target


def run_nemar_download(
    nemar_id: str,
    raw_root: str | Path,
    version: str,
    subjects: Sequence[str] | None = None,
    executable: str = "nemar",
    backend: str = "http",
) -> Path:
    """Download a NEMAR release with HTTP as the Drive-safe default."""
    if backend == "http":
        return run_nemar_http_download(nemar_id, raw_root, version, subjects)
    if backend == "nemar":
        return _run_nemar_cli_download(nemar_id, raw_root, subjects, executable)
    if backend == "auto":
        try:
            return _run_nemar_cli_download(nemar_id, raw_root, subjects, executable)
        except (RuntimeError, subprocess.CalledProcessError) as error:
            print(f"NEMAR CLI failed ({error}); switching to the HTTPS manifest downloader.")
            return run_nemar_http_download(nemar_id, raw_root, version, subjects)
    raise ValueError("download backend must be 'http', 'nemar', or 'auto'")


def _find_one(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.glob(pattern))
    return matches[0] if matches else None


def _read_sidecar(vhdr_path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    stem = vhdr_path.name.removesuffix(".vhdr")
    eeg_dir = vhdr_path.parent
    json_path = eeg_dir / f"{stem}.json"
    channels_path = eeg_dir / f"{stem.replace('_eeg', '_channels')}.tsv"
    sidecar: dict[str, Any] = {}
    channels = pd.DataFrame(columns=["name", "type", "units"])
    if json_path.exists():
        sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    if channels_path.exists():
        channels = pd.read_csv(channels_path, sep="\t")
    return sidecar, channels


def _brainvision_companions(vhdr_path: Path | None) -> tuple[Path | None, Path | None]:
    """Resolve required data and optional marker files without loading samples."""
    if vhdr_path is None:
        return None, None
    entries: dict[str, str] = {}
    try:
        for line in vhdr_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                if key.strip() in {"DataFile", "MarkerFile"}:
                    entries[key.strip()] = value.strip()
    except OSError:
        return None, None
    data_path = vhdr_path.parent / entries.get("DataFile", vhdr_path.with_suffix(".eeg").name)
    marker_name = entries.get("MarkerFile")
    if marker_name:
        # A marker explicitly declared by the header is part of the recording
        # contract and must exist for the download to be considered complete.
        marker_path = vhdr_path.parent / marker_name
    else:
        # MarkerFile is optional in BrainVision. MNE reads these NEMAR releases
        # without annotations because their headers omit it and no .vmrk files
        # are present in either pinned dataset manifest.
        sibling = vhdr_path.with_suffix(".vmrk")
        marker_path = sibling if sibling.exists() else None
    return data_path, marker_path


def _readable_file(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as handle:
            return bool(handle.read(1))
    except OSError:
        return False


def _medication_values(dataset_root: Path) -> dict[str, float]:
    """Best-effort extraction of chlorpromazine-equivalent medication values."""
    phenotype = dataset_root / "phenotype"
    if not phenotype.exists():
        return {}
    values: dict[str, float] = {}
    for path in sorted(list(phenotype.glob("*.tsv")) + list(phenotype.glob("*.csv"))):
        try:
            table = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", na_values=["n/a", "NA"])
        except (OSError, pd.errors.ParserError):
            continue
        id_column = next((column for column in table if column.lower() in {"participant_id", "subject_id", "subject"}), None)
        medication_columns = [
            column
            for column in table
            if any(token in column.lower() for token in ("chlor", "cpz", "medication_equiv", "medication"))
        ]
        if id_column is None or not medication_columns:
            continue
        numeric = table[medication_columns].apply(pd.to_numeric, errors="coerce")
        for subject, value in zip(table[id_column].astype(str), numeric.bfill(axis=1).iloc[:, 0]):
            if pd.notna(value):
                values[subject] = float(value)
    return values


def build_manifest(raw_root: str | Path, config: Mapping[str, Any]) -> pd.DataFrame:
    """Build one row per participant without loading the EEG samples."""
    root = Path(raw_root)
    rows: list[dict[str, Any]] = []
    acquisition_2 = set(config["datasets"].get("acquisition_2_in_development", []))
    for role in ("development", "external"):
        spec = config["datasets"][role]
        dataset_id = spec["openneuro_id"]
        candidates = [root / spec["nemar_id"], root / dataset_id]
        dataset_root = next((p for p in candidates if p.exists()), candidates[0])
        participant_path = dataset_root / "participants.tsv"
        if not participant_path.exists():
            raise FileNotFoundError(f"Missing participants.tsv under {dataset_root}")
        participants = pd.read_csv(participant_path, sep="\t", na_values=["n/a", "NA"])
        medication = _medication_values(dataset_root)
        required = {"participant_id", "type"}
        if not required.issubset(participants.columns):
            raise ValueError(f"{participant_path} lacks columns {sorted(required)}")
        for record in participants.to_dict("records"):
            subject_id = str(record["participant_id"])
            eeg_dir = dataset_root / subject_id / "eeg"
            vhdr = _find_one(eeg_dir, "*_eeg.vhdr")
            eeg_file, vmrk_file = _brainvision_companions(vhdr)
            sidecar, channels = _read_sidecar(vhdr) if vhdr else ({}, pd.DataFrame())
            eeg_channels: list[str] = []
            channel_types: dict[str, str] = {}
            if not channels.empty:
                for channel in channels.to_dict("records"):
                    name = canonical_channel_name(channel["name"])
                    channel_types[name] = str(channel.get("type", "")).upper()
                    if channel_types[name] == "EEG":
                        eeg_channels.append(name)
            diagnosis = str(record["type"])
            batch = "acquisition_2" if role == "external" or subject_id in acquisition_2 else "acquisition_1"
            header_available = _readable_file(vhdr)
            data_available = _readable_file(eeg_file)
            marker_available = vmrk_file is None or _readable_file(vmrk_file)
            recording_complete = header_available and data_available and marker_available
            rows.append(
                {
                    "participant_id": subject_id,
                    "cohort": dataset_id,
                    "role": role,
                    "openneuro_version": str(spec["openneuro_version"]),
                    "nemar_id": str(spec["nemar_id"]),
                    "nemar_version": str(spec["nemar_version"]),
                    "diagnosis": diagnosis,
                    "label": LABEL_MAP.get(diagnosis, np.nan),
                    "acquisition": batch,
                    "age": pd.to_numeric(record.get("age"), errors="coerce"),
                    "sex": record.get("gender", record.get("sex", np.nan)),
                    "race": record.get("race", np.nan),
                    "ethnicity": record.get("ethnicity", np.nan),
                    "medication_cpz": medication.get(subject_id, np.nan),
                    "vhdr_path": str(vhdr) if vhdr else "",
                    "eeg_path": str(eeg_file) if eeg_file else "",
                    "vmrk_path": str(vmrk_file) if vmrk_file else "",
                    "download_complete": recording_complete,
                    "download_status": "complete" if recording_complete else "incomplete",
                    "sampling_frequency": sidecar.get("SamplingFrequency", np.nan),
                    "duration_seconds": sidecar.get("RecordingDuration", np.nan),
                    "reference": sidecar.get("EEGReference", ""),
                    "eeg_channels": json.dumps(eeg_channels),
                    "channel_types": json.dumps(channel_types),
                    "n_eeg_channels": len(eeg_channels),
                    "qc_pass": pd.NA,
                    "exclusion_reason": "",
                    "artifact_path": "",
                }
            )
    return pd.DataFrame(rows)


def validate_manifest(manifest: pd.DataFrame, config: Mapping[str, Any], require_downloads: bool = True) -> dict[str, Any]:
    """Validate counts, labels, IDs, acquisition mapping, and raw availability."""
    problems: list[str] = []
    summary: dict[str, Any] = {"cohorts": {}, "problems": problems}
    if manifest["participant_id"].isna().any():
        problems.append("Missing participant IDs")
    if manifest["label"].isna().any():
        problems.append("Unknown diagnosis labels")
    for role in ("development", "external"):
        part = manifest.loc[manifest["role"] == role]
        expected = config["datasets"][role]
        counts = part["diagnosis"].value_counts().to_dict()
        summary["cohorts"][role] = {"subjects": len(part), "labels": counts}
        if len(part) != int(expected["expected_subjects"]):
            problems.append(f"{role}: expected {expected['expected_subjects']} subjects, found {len(part)}")
        for label, count in expected["expected_labels"].items():
            if int(counts.get(label, 0)) != int(count):
                problems.append(f"{role}: expected {count} {label}, found {counts.get(label, 0)}")
        incomplete = part.loc[~part["download_complete"].astype(bool), "participant_id"].astype(str).tolist()
        summary["cohorts"][role]["incomplete_subjects"] = incomplete
        if require_downloads and incomplete:
            problems.append(
                f"{role}: {len(incomplete)} incomplete BrainVision recording(s): "
                + ", ".join(incomplete)
            )
    dev = set(manifest.loc[manifest["role"] == "development", "participant_id"])
    ext = set(manifest.loc[manifest["role"] == "external", "participant_id"])
    overlap = sorted(dev & ext)
    summary["exact_subject_overlap"] = overlap
    if overlap:
        problems.append(f"Exact participant overlap detected: {overlap}")
    expected_acq2 = set(config["datasets"].get("acquisition_2_in_development", []))
    observed_acq2 = set(
        manifest.loc[
            (manifest["role"] == "development") & (manifest["acquisition"] == "acquisition_2"),
            "participant_id",
        ]
    )
    summary["development_acquisition_2"] = sorted(observed_acq2)
    if observed_acq2 != expected_acq2:
        problems.append("Development acquisition-2 mapping does not match the documented ten subjects")
    summary["ok"] = not problems
    return summary


def common_eeg_channels(manifest: pd.DataFrame) -> list[str]:
    """Return a deterministic intersection from downloaded channel metadata."""
    channel_sets = []
    for payload in manifest.loc[manifest["download_complete"], "eeg_channels"]:
        values = json.loads(payload) if isinstance(payload, str) else list(payload)
        if values:
            channel_sets.append(set(values))
    if not channel_sets:
        raise ValueError("No EEG channel metadata is available")
    common = set.intersection(*channel_sets)
    first = json.loads(manifest.loc[manifest["download_complete"], "eeg_channels"].iloc[0])
    return [channel for channel in first if channel in common]


def save_manifest(manifest: pd.DataFrame, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(destination, index=False)
    return destination


def load_feature_table(
    path: str | Path,
    *,
    cohort: str | None = None,
    require_qc: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load model features, labels, and non-feature metadata."""
    table = pd.read_parquet(path)
    if cohort is not None:
        table = table.loc[table["cohort"] == cohort].copy()
    if require_qc and "qc_pass" in table:
        table = table.loc[table["qc_pass"].astype(bool)].copy()
    feature_columns = [column for column in table if "__" in column]
    if not feature_columns:
        raise ValueError("No electrode-band feature columns found")
    metadata_columns = [column for column in table if column not in feature_columns and column != "label"]
    return table[feature_columns], table["label"].astype(int), table[metadata_columns]


def assert_subject_disjoint(train_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"Subject leakage detected: {sorted(overlap)}")
