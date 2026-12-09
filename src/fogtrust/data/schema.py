"""FoG-STAR schema definitions and validation routines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

IMU_POSITIONS: tuple[str, ...] = ("ankleL", "ankleR", "back", "wrist")
IMU_SENSORS: tuple[str, ...] = ("acc", "gyro")
IMU_AXES: tuple[str, ...] = ("x", "y", "z")

EXPECTED_SENSOR_COLUMNS: list[str] = [
    f"{pos}_{sensor}_{axis}"
    for pos in IMU_POSITIONS
    for sensor in IMU_SENSORS
    for axis in IMU_AXES
]

EXPECTED_METADATA_COLUMNS: list[str] = [
    "timestamp",
    "activity",
    "fog",
    "fog_severity",
    "subjectID",
    "sessionID",
    "taskID",
]

EXPECTED_ALL_SENSOR_CSV_COLUMNS: list[str] = [
    "timestamp",
    *EXPECTED_SENSOR_COLUMNS,
    "activity",
    "fog",
    "fog_severity",
    "subjectID",
    "sessionID",
    "taskID",
]

ACTIVITY_LABELS: dict[int, str] = {
    1: "Walking",
    2: "Sit",
    3: "Stand",
    4: "Sit-to-Stand",
    5: "Stand-to-Sit",
    6: "Turn Right",
    7: "Turn Left",
}

SEVERITY_LABELS: dict[int, str] = {
    0: "None",
    1: "Shuffling",
    2: "Trembling",
    3: "Akinesia",
}

TASK_LABELS: dict[int, str] = {
    1: "Timed Up-and-Go",
    2: "Stand 1 min",
    3: "Walk back/forth",
    4: "Walk + Doorway",
    5: "Walk + Water",
    6: "Walk + Count",
    7: "360° Turn",
}

EXPECTED_CLINICAL_COLUMNS: list[str] = [
    "subjectID",
    "age",
    "gender",
    "disease_duration",
    "h_y",
    "updrs_iii",
    "fog_q",
    "moca",
    "fes-i",
    "pdq8",
]


@dataclass
class SchemaValidationResult:
    """Structured result of CSV schema validation."""

    is_valid: bool
    detected_columns: list[str]
    missing_required_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    detected_sensor_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def get_sensor_columns_for_positions(
    available_columns: Iterable[str],
    positions: Iterable[str] = IMU_POSITIONS,
    sensors: Iterable[str] = IMU_SENSORS,
) -> list[str]:
    """Return ordered IMU sensor column names matching given positions and modalities."""
    col_set = set(available_columns)
    selected: list[str] = []
    for pos in positions:
        for sensor in sensors:
            for axis in IMU_AXES:
                name = f"{pos}_{sensor}_{axis}"
                if name in col_set:
                    selected.append(name)
    return selected


def validate_sensor_schema(df: pd.DataFrame) -> SchemaValidationResult:
    """Validate that a DataFrame conforms to the FoG-STAR sensor_data.csv schema."""
    cols = list(df.columns)
    col_set = set(cols)

    required_meta = set(EXPECTED_METADATA_COLUMNS)
    missing_meta = [c for c in EXPECTED_METADATA_COLUMNS if c not in col_set]
    missing_sensors = [c for c in EXPECTED_SENSOR_COLUMNS if c not in col_set]
    detected_sensors = [c for c in EXPECTED_SENSOR_COLUMNS if c in col_set]
    unexpected = [c for c in cols if c not in set(EXPECTED_ALL_SENSOR_CSV_COLUMNS)]

    errors: list[str] = []
    warnings: list[str] = []

    if missing_meta:
        errors.append(f"Missing required metadata/label columns: {missing_meta}")
    if len(detected_sensors) == 0:
        errors.append("No recognized IMU sensor columns ([pos]_[acc|gyro]_[x|y|z]) found.")
    elif missing_sensors:
        warnings.append(f"Some expected sensor columns are missing: {missing_sensors}")

    if unexpected:
        warnings.append(f"Unexpected extra columns present: {unexpected}")

    if not errors:
        # Check binary fog labels
        fog_vals = set(df["fog"].dropna().unique().tolist())
        invalid_fog = [v for v in fog_vals if v not in (0, 1, 0.0, 1.0)]
        if invalid_fog:
            errors.append(f"Invalid values in 'fog' column (expected 0/1): {invalid_fog}")

        # Check non-empty DataFrame
        if len(df) == 0:
            errors.append("sensor_data.csv contains 0 rows.")

        # Ensure metadata columns are non-null
        for req_col in required_meta - {"fog_severity"}:
            null_cnt = int(df[req_col].isna().sum())
            if null_cnt > 0:
                warnings.append(f"Metadata column '{req_col}' contains {null_cnt} missing values.")

    missing_all = missing_meta + missing_sensors
    return SchemaValidationResult(
        is_valid=len(errors) == 0,
        detected_columns=cols,
        missing_required_columns=missing_all,
        unexpected_columns=unexpected,
        detected_sensor_columns=detected_sensors,
        warnings=warnings,
        errors=errors,
    )


def validate_clinical_schema(df: pd.DataFrame) -> SchemaValidationResult:
    """Validate optional FoG-STAR clinical_data.csv schema."""
    cols = list(df.columns)
    col_set = set(cols)
    missing = [c for c in EXPECTED_CLINICAL_COLUMNS if c not in col_set]
    unexpected = [c for c in cols if c not in set(EXPECTED_CLINICAL_COLUMNS)]
    errors: list[str] = []
    warnings: list[str] = []

    if "subjectID" not in col_set:
        errors.append("Clinical CSV is missing required 'subjectID' column.")
    elif missing:
        warnings.append(f"Clinical CSV missing optional columns: {missing}")

    if unexpected:
        warnings.append(f"Clinical CSV has extra columns: {unexpected}")

    return SchemaValidationResult(
        is_valid=len(errors) == 0,
        detected_columns=cols,
        missing_required_columns=missing,
        unexpected_columns=unexpected,
        warnings=warnings,
        errors=errors,
    )
