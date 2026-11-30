"""Atomic file I/O helpers for JSON, CSV, and directory management."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def save_json_atomic(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Write JSON atomically via a temporary file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=indent, ensure_ascii=False, default=_json_default)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_json(path: str | Path) -> Any:
    """Load JSON file with UTF-8 encoding."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv_rows(
    rows: Sequence[dict[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a sequence of dictionaries to a CSV file atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_fields = list(fieldnames) if fieldnames is not None else (
        list(rows[0].keys()) if rows else []
    )
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=resolved_fields)
            if resolved_fields:
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
