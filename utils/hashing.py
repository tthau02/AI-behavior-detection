"""Streaming file hashing utilities for duplicate video detection."""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    hasher = hashlib.sha256()
    path = Path(file_path)
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()
