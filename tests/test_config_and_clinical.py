"""Tests for YAML config loading and clinical_data.csv schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fogtrust.data.loader import load_clinical_data
from fogtrust.data.schema import EXPECTED_CLINICAL_COLUMNS, validate_clinical_schema
from fogtrust.utils.config import load_config


def test_default_config_loads() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg["dataset"]["name"] == "fog_star"
    assert cfg["dataset"]["expected_sampling_hz"] == 60.0
    assert cfg["validation"]["method"] == "leave_one_subject_out"


def test_clinical_schema_matches_actual_columns() -> None:
    df = pd.DataFrame([{col: 1 for col in EXPECTED_CLINICAL_COLUMNS}])
    res = validate_clinical_schema(df)
    assert res.is_valid
    assert res.missing_required_columns == []
    assert res.unexpected_columns == []


def test_real_clinical_csv_if_present() -> None:
    clin_path = Path("data/raw/FoG-STAR/clinical_data.csv")
    if clin_path.exists():
        df, res = load_clinical_data(clin_path)
        assert res.is_valid
        assert len(df) == 22
        assert res.missing_required_columns == []
        assert res.unexpected_columns == []
