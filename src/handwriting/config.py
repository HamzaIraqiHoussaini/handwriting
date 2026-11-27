from __future__ import annotations

import os
from pathlib import Path

import yaml

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_PATH_KEYS = (
    "data_root",
    "lines_txt",
    "forms_txt",
    "manifest",
    "summary",
    "floor_report",
    "style_checkpoint",
    "style_report",
    "generator_checkpoint",
    "generator_report",
    "enroll_dir",
    "enroll_report",
    "stroke_root",
    "stroke_manifest",
    "stroke_checkpoint",
    "stroke_report",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    root = repo_root()
    cfg_path = Path(path) if path else root / "configs" / "line.yaml"
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    with cfg_path.open() as handle:
        cfg = yaml.safe_load(handle)
    cfg["repo_root"] = str(root)
    cfg["config_path"] = str(cfg_path)
    for key in _PATH_KEYS:
        value = cfg.get(key)
        if not value:
            continue
        resolved = Path(value)
        if not resolved.is_absolute():
            resolved = root / resolved
        cfg[key] = str(resolved)
    return cfg
