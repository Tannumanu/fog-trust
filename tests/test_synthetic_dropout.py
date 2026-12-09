"""Tests for empirical BLE dropout replay and Markov burst simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.data.schema import EXPECTED_SENSOR_COLUMNS
from fogtrust.robustness.synthetic_dropout import (
    SyntheticDropoutSpec,
    apply_empirical_dropout_replay,
    apply_markov_burst_dropout,
)


def _make_clean_df(n: int = 600, subject_id: int = 1) -> pd.DataFrame:
    data = {col: np.ones(n, dtype=float) for col in EXPECTED_SENSOR_COLUMNS}
    data["timestamp"] = np.arange(n, dtype=float) / 60.0
    data["subjectID"] = subject_id
    data["sessionID"] = 1
    data["taskID"] = 1
    data["fog"] = 0
    return pd.DataFrame(data)


def test_markov_burst_dropout_generates_labeled_synthetic_gaps() -> None:
    df = _make_clean_df(1200)
    spec = SyntheticDropoutSpec(
        method="markov_burst",
        mean_burst_ms=250.0,
        target_dropout_rate=0.20,
        correlate_ankleL_back=True,
        ankleL_back_co_drop_prob=1.0,
        seed=42,
    )
    corrupted, meta = apply_markov_burst_dropout(df, spec=spec)
    assert meta["is_synthetic"] is True
    assert meta["method"] == "markov_burst"
    assert corrupted["ankleL_acc_x"].isna().sum() > 0
    # When co_drop_prob=1.0, every ankleL drop also drops back
    ankle_na = corrupted["ankleL_acc_x"].isna().to_numpy()
    back_na = corrupted["back_acc_x"].isna().to_numpy()
    assert np.all(back_na[ankle_na])


def test_empirical_dropout_replay_uses_pool_patterns() -> None:
    pool = _make_clean_df(600, subject_id=1)
    for ax in ("x", "y", "z"):
        pool.loc[100:199, f"wrist_acc_{ax}"] = np.nan
        pool.loc[100:199, f"wrist_gyro_{ax}"] = np.nan

    target = _make_clean_df(600, subject_id=2)
    corrupted, meta = apply_empirical_dropout_replay(target, pool, seed=7)
    assert meta["is_synthetic"] is True
    assert meta["method"] == "empirical_replay"
    assert corrupted["wrist_acc_x"].isna().sum() == 100


def test_empirical_dropout_replay_preserves_partial_axis_masks() -> None:
    pool = _make_clean_df(600, subject_id=1)
    # Single-axis gyro/acc dropout on ankleR_acc_y only (mirroring real FoG-STAR partial-axis loss)
    pool.loc[100:199, "ankleR_acc_y"] = np.nan

    target = _make_clean_df(600, subject_id=2)
    corrupted, meta = apply_empirical_dropout_replay(target, pool, seed=11)
    assert meta["applied_channel_trial_masks"] == 1
    assert corrupted["ankleR_acc_y"].isna().sum() == 100
    assert corrupted["ankleR_acc_x"].isna().sum() == 0
    assert corrupted["ankleR_gyro_y"].isna().sum() == 0
