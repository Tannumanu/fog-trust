"""Reproducibility helpers: checksums, environment snapshot, deterministic seeds."""

from __future__ import annotations

import hashlib
import platform
import random
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Set Python and NumPy random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_runtime_metadata(packages: list[str] | None = None) -> dict[str, Any]:
    """Return environment details and installed package versions."""
    pkg_names = packages or [
        "streamlit",
        "pandas",
        "numpy",
        "scipy",
        "scikit-learn",
        "plotly",
        "joblib",
        "pyyaml",
    ]
    versions: dict[str, str] = {}
    for name in pkg_names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "packages": versions,
    }
