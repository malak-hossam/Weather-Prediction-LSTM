from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import PROJECT_ROOT, resolve_path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = resolve_path(path)
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_merged_config(config_path: str | Path) -> dict[str, Any]:
    default_path = PROJECT_ROOT / "src" / "config" / "default.yaml"
    base_cfg = load_yaml(default_path)
    cfg_path = resolve_path(config_path)
    if cfg_path.resolve() == default_path.resolve():
        return base_cfg
    override_cfg = load_yaml(cfg_path)
    return _deep_merge(base_cfg, override_cfg)


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    file_path = resolve_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

