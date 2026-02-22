from __future__ import annotations

from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    dir_path = resolve_path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def make_run_id(experiment_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{experiment_name}_{timestamp}"


def ensure_output_roots(outputs_root: str | Path) -> dict[str, Path]:
    root = ensure_dir(outputs_root)
    paths = {
        "models": ensure_dir(root / "models"),
        "metrics": ensure_dir(root / "metrics"),
        "plots": ensure_dir(root / "plots"),
        "predictions": ensure_dir(root / "predictions"),
    }
    return paths


def ensure_run_dirs(outputs_root: str | Path, run_id: str) -> dict[str, Path]:
    roots = ensure_output_roots(outputs_root)
    return {name: ensure_dir(path / run_id) for name, path in roots.items()}

