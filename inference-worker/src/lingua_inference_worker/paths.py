from __future__ import annotations

import os
from pathlib import Path


def repository_root() -> Path:
    source_candidate = Path(__file__).resolve().parents[3]
    if (source_candidate / "inference-worker" / "pyproject.toml").is_file():
        return source_candidate

    current = Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "inference-worker" / "pyproject.toml").is_file():
            return candidate

    # Why not fail here: an installed wheel can still use an explicit model/cache path.
    return current


def _configured_directory(variable: str, default_name: str) -> Path:
    root = repository_root()
    configured = os.environ.get(variable)
    path = Path(configured).expanduser() if configured else root / default_name
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def model_directory() -> Path:
    return _configured_directory("LINGUA_MODEL_DIR", "model")


def cache_directory() -> Path:
    return _configured_directory("LINGUA_CACHE_DIR", ".cache")


def resolve_user_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repository_root() / path
    return path.resolve()
