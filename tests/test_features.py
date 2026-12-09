"""Tests for interpretable feature extraction, finiteness, and metadata isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.features.extract import FORBIDDEN_METADATA_COLUMNS, extract_window_features
from fogtrust.preprocessing.windowing import WindowSpec, build_windows


def _make_sample_df(n: int = 240) -> pd.DataFrame:
    cols = [
        "ankleL_acc_x",
        "ankleL_acc_y",
        "ankleL_acc_z",
        "ankleL_gyro_x",
        "ankleL_gyro_y",
        "ankleL_gyro_z",
    ]
    t = np.arange(n, dtype=float) / 60.0
    df = pd.DataFrame(
        {
            "timestamp": t,
            "subjectID": 1,
            "sessionID": 1,
            "taskID": 1,
            "activity": 1,
            "fog": 0,
            "fog_severity": 0,
            **{c: np.sin(2.0 * np.pi * 4.5 * t) for c in cols},
        }
    )
    return df


def test_feature_matrix_excludes_metadata_and_is_finite_on_clean_data() -> None:
    df = _make_sample_df()
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    wdata = build_windows(df, sensor_columns=cols, spec=WindowSpec())
    X_df, q_df = extract_window_features(wdata, fill_unavailable=0.0)

    assert len(X_df) == len(wdata.metadata)
    assert len(q_df) == len(wdata.metadata)
    assert set(X_df.columns).isdisjoint(FORBIDDEN_METADATA_COLUMNS)
    assert np.all(np.isfinite(X_df.to_numpy(dtype=np.float64)))
    # 4.5 Hz synthetic sine wave falls inside 3–8 Hz freeze band -> freeze_index > 1
    assert (X_df["ankleL_gyro_freeze_index"] > 1.0).all()


def test_unavailable_channel_emits_nan_when_requested_and_sets_flag() -> None:
    df = _make_sample_df()
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    df["ankleL_gyro_x"] = np.nan
    wdata = build_windows(df, sensor_columns=cols, spec=WindowSpec())
    X_raw, _ = extract_window_features(wdata, fill_unavailable=None)
    assert (X_raw["ankleL_gyro_x_is_unavailable"] == 1.0).all()
    assert X_raw["ankleL_gyro_x_mean"].isna().all()
    assert np.all(np.isfinite(X_raw["win_missing_fraction"].to_numpy()))


def test_partial_window_freeze_index_emits_nan_when_below_75pct_valid() -> None:
    df = _make_sample_df(120)
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    # Leave only 20 valid samples for gyro (< 75% of 120 = 90) so mean is valid (>=5) but FFT is not
    df.loc[20:, ["ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z"]] = np.nan
    wdata = build_windows(df, sensor_columns=cols, spec=WindowSpec())

    X_raw, _ = extract_window_features(wdata, fill_unavailable=None)
    assert np.isfinite(X_raw.loc[0, "ankleL_gyro_x_mean"])
    assert np.isnan(X_raw.loc[0, "ankleL_gyro_freeze_index"])
    assert np.isnan(X_raw.loc[0, "ankleL_gyro_freeze_power"])
    assert np.isnan(X_raw.loc[0, "ankleL_gyro_loco_power"])

    X_filled, _ = extract_window_features(wdata, fill_unavailable=0.0)
    assert X_filled.loc[0, "ankleL_gyro_freeze_index"] == 0.0
