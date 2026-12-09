"""Tests for FoG-STAR schema validation and column utilities."""

from __future__ import annotations

import pandas as pd

from fogtrust.data.schema import (
    EXPECTED_ALL_SENSOR_CSV_COLUMNS,
    get_sensor_columns_for_positions,
    validate_sensor_schema,
)


def _make_valid_df(n_rows: int = 10) -> pd.DataFrame:
    data = {col: [0.0] * n_rows for col in EXPECTED_ALL_SENSOR_CSV_COLUMNS}
    data["timestamp"] = [i * (1000.0 / 60.0) for i in range(n_rows)]
    data["activity"] = [1] * n_rows
    data["fog"] = [0] * (n_rows - 2) + [1, 1]
    data["fog_severity"] = [0] * (n_rows - 2) + [1, 2]
    data["subjectID"] = [1] * n_rows
    data["sessionID"] = [1] * n_rows
    data["taskID"] = [1] * n_rows
    return pd.DataFrame(data)


def test_valid_fogstar_schema_passes() -> None:
    df = _make_valid_df()
    res = validate_sensor_schema(df)
    assert res.is_valid
    assert len(res.detected_sensor_columns) == 24
    assert res.errors == []


def test_missing_required_column_fails() -> None:
    df = _make_valid_df().drop(columns=["subjectID"])
    res = validate_sensor_schema(df)
    assert not res.is_valid
    assert any("subjectID" in err for err in res.errors)


def test_invalid_fog_label_fails() -> None:
    df = _make_valid_df()
    df.loc[0, "fog"] = 99
    res = validate_sensor_schema(df)
    assert not res.is_valid
    assert any("Invalid values" in err for err in res.errors)


def test_get_sensor_columns_for_positions() -> None:
    cols = get_sensor_columns_for_positions(
        EXPECTED_ALL_SENSOR_CSV_COLUMNS,
        positions=("ankleL",),
        sensors=("gyro",),
    )
    assert cols == ["ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z"]
