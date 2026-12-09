"""Dataset loading utilities for FoG-STAR sensor and clinical CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd

from fogtrust.data.schema import (
    SchemaValidationResult,
    validate_clinical_schema,
    validate_sensor_schema,
)


def load_sensor_data(source: str | Path | BinaryIO) -> tuple[pd.DataFrame, SchemaValidationResult]:
    """Load FoG-STAR sensor_data.csv and validate its schema without modifying data."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Sensor CSV not found: {path}")
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(source)

    validation = validate_sensor_schema(df)
    return df, validation


def load_clinical_data(
    source: str | Path | BinaryIO,
) -> tuple[pd.DataFrame, SchemaValidationResult]:
    """Load optional FoG-STAR clinical_data.csv and validate its schema."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Clinical CSV not found: {path}")
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(source)

    validation = validate_clinical_schema(df)
    return df, validation
