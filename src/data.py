"""Dataset download, BIDS inventory, and processed-feature loading."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


LABEL_MAP = {"Control": 0, "Psychosis": 1}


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


def run_nemar_download(
    nemar_id: str,
    raw_root: str | Path,
    version: str | None = None,
    subjects: Sequence[str] | None = None,
    executable: str = "nemar",
) -> Path:
    """Download/resume a NEMAR dataset and pin its Git checkout to a release."""
    if shutil.which(executable) is None:
        raise RuntimeError("nemar-cli is missing; run `npm install -g nemar-cli` first")
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / nemar_id
    if target.exists() and not (target / ".git").exists():
        raise RuntimeError(
            f"{target} exists but is not a resumable Git checkout; rename it before retrying"
        )
    if not target.exists():
        command = [executable, "dataset", "download", nemar_id]
        if subjects:
            command.extend(["--subjects", ",".join(subjects)])
        try:
            subprocess.run(command, cwd=root, check=True)
        except subprocess.CalledProcessError:
            # NEMAR can leave a valid DataLad checkout after an interrupted
            # first download. Continue below so git-annex resumes its content.
            if not (target / ".git").exists():
                raise
    # `nemar dataset download` creates the published-version checkout. Avoid a
    # second `git checkout` here: Google Drive's mounted filesystem can reject
    # git-annex worktree rewrites even though the existing checkout is valid.
    subprocess.run([executable, "dataset", "get", "."], cwd=target, check=True)
    return target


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
    """Resolve DataFile and MarkerFile entries without loading EEG samples."""
    if vhdr_path is None or not vhdr_path.exists():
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
    marker_path = vhdr_path.parent / entries.get("MarkerFile", vhdr_path.with_suffix(".vmrk").name)
    return data_path, marker_path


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
                    "download_complete": bool(
                        vhdr and vhdr.exists() and eeg_file and eeg_file.exists() and vmrk_file and vmrk_file.exists()
                    ),
                    "download_status": "complete"
                    if vhdr and vhdr.exists() and eeg_file and eeg_file.exists() and vmrk_file and vmrk_file.exists()
                    else "incomplete",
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
        if require_downloads and not bool(part["download_complete"].all()):
            problems.append(f"{role}: one or more BrainVision headers are missing")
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
