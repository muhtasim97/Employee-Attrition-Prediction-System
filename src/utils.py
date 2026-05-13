from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return project_root() / path


def ensure_parent_dir(path_like: str | Path) -> Path:
    path = resolve_path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path_like: str | Path) -> Path:
    path = ensure_parent_dir(path_like)
    joblib.dump(obj, path)
    return path


def load_pickle(path_like: str | Path) -> Any:
    path = resolve_path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)
