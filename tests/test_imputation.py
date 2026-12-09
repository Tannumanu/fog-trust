"""Tests for bounded short-gap interpolation and reconstruction masking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.preprocessing.imputation import bounded_short_gap_interpolate


def _make_df(n: int = 40, task_id: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": np.arange(n, dtype=float) / 60.0,
            "subjectID": 1,
            "sessionID": 1,
            "taskID": task_id,
            "ankleL_acc_x": np.arange(n, dtype=float),
        }
    )


def test_short_gap_interpolated_and_long_gap_preserved_as_nan() -> None:
    df = _make_df(50)
    # 6-sample interior gap (100 ms at 60 Hz) -> should be interpolated
    df.loc[5:10, "ankleL_acc_x"] = np.nan
    # 7-sample interior gap (>100 ms) -> MUST stay completely NaN (no partial fill!)
    df.loc[20:26, "ankleL_acc_x"] = np.nan
    # Leading 2-sample gap -> MUST stay NaN (no edge extrapolation)
    df.loc[0:1, "ankleL_acc_x"] = np.nan

    interp_df, mask_df = bounded_short_gap_interpolate(
        df, sensor_columns=["ankleL_acc_x"], short_gap_limit_ms=100.0, expected_hz=60.0
    )

    # Leading edge stays NaN
    assert interp_df.loc[0:1, "ankleL_acc_x"].isna().all()
    assert not mask_df.loc[0:1, "ankleL_acc_x"].any()

    # 6-sample gap filled linearly (between 4.0 and 11.0) and masked
    assert interp_df.loc[5:10, "ankleL_acc_x"].notna().all()
    assert mask_df.loc[5:10, "ankleL_acc_x"].all()
    assert np.isclose(interp_df.loc[5, "ankleL_acc_x"], 5.0)
    assert np.isclose(interp_df.loc[10, "ankleL_acc_x"], 10.0)

    # 7-sample gap stays 100% NaN and unmasked
    assert interp_df.loc[20:26, "ankleL_acc_x"].isna().all()
    assert not mask_df.loc[20:26, "ankleL_acc_x"].any()


def test_interpolation_never_crosses_trial_boundaries() -> None:
    t1 = _make_df(20, task_id=1)
    t2 = _make_df(20, task_id=2)
    # Trailing NaNs in task 1 and leading NaNs in task 2 (total 4 NaNs across boundary)
    t1.loc[18:19, "ankleL_acc_x"] = np.nan
    t2.loc[0:1, "ankleL_acc_x"] = np.nan
    combined = pd.concat([t1, t2], ignore_index=True)

    interp_df, mask_df = bounded_short_gap_interpolate(
        combined, sensor_columns=["ankleL_acc_x"], short_gap_limit_ms=100.0, expected_hz=60.0
    )
    assert interp_df.loc[18:21, "ankleL_acc_x"].isna().all()
    assert not mask_df.loc[18:21, "ankleL_acc_x"].any()
