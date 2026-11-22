"""Configuration, path, and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


@dataclass(frozen=True)
class ProjectPaths:
    """Versioned project directories shared by local runs and Colab."""

    root: Path
    raw: Path
    processed: Path
    results: Path
    cache: Path

    @classmethod
    def from_config(cls, config: Mapping[str, Any], root: str | Path | None = None) -> "ProjectPaths":
        project = config["project"]
        base = Path(root or project["drive_root"]).expanduser()
        version = str(project["feature_version"])
        return cls(
            root=base,
            raw=Path(project["raw_root"]).expanduser() if project.get("raw_root") else base / "raw",
            processed=base / "processed" / version,
            results=base / "results" / version,
            cache=base / "cache",
        )

    def create(self) -> "ProjectPaths":
        for path in (self.root, self.raw, self.processed, self.results, self.cache):
            path.mkdir(parents=True, exist_ok=True)
        return self


def load_config(path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")
    parent = config.pop("extends", None)
    if parent is not None:
        base = load_config(Path(path).parent / parent)
        def merge(target, updates):
            for key, value in updates.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = value
        merge(base, config)
        config = base
    return config


def config_hash(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
