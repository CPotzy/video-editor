"""File and directory helpers."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(model: BaseModel, path: Path) -> None:
    """Serialize a Pydantic model to a JSON file."""
    ensure_dir(path.parent)
    path.write_text(model.model_dump_json(indent=2))


def load_json(path: Path, model_class: type[BaseModel]) -> Any:
    """Deserialize a JSON file into a Pydantic model."""
    return model_class.model_validate_json(path.read_text())


def temp_dir(prefix: str = "reels-") -> Path:
    """Create a temporary directory that the caller must clean up."""
    return Path(tempfile.mkdtemp(prefix=prefix))


def clean_dir(path: Path) -> None:
    """Remove a directory and all its contents."""
    if path.exists():
        shutil.rmtree(path)
