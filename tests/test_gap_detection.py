"""Tests for timestamp auditing, NaN burst detection, and cross-node co-missingness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.quality.gap_detection import (
    audit_timestamps,
    compute_stream_missingness_matrices,
    detect_missing_runs,
    summarize_gap_distribution,
)


def _make_trial_df(n: int = 120, dt_ms: float = 1000.0 / 60.0) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "timestamp": [i * dt_ms for i in range(n)],
            "subjectID": 1,
            "sessionID": 1,
            "taskID": 1,
            "fog": 0,
            "ankleL_acc_x": np.ones(n),
            "ankleL_acc_y": np.ones(n),
            "ankleL_acc_z": np.ones(n),
            "ankleL_gyro_x": np.zeros(n),
            "ankleL_gyro_y": np.zeros(n),
            "ankleL_gyro_z": np.zeros(n),
            "back_acc_x": np.ones(n),
            "back_acc_y": np.ones(n),
            "back_acc_z": np.ones(n),
            "back_gyro_x": np.zeros(n),
            "back_gyro_y": np.zeros(n),
            "back_gyro_z": np.zeros(n),
        }
    )
    return df


def test_audit_timestamps_detects_jump_and_non_monotonic() -> None:
    df = _make_trial_df(20)
    df.loc[10:, "timestamp"] += 200.0  # single 200 ms forward jump at index 10
    df.loc[15, "timestamp"] = df.loc[14, "timestamp"] - 10.0  # single non-monotonic step
    res = audit_timestamps(df, expected_hz=60.0)
    assert res.large_jump_count >= 1
    assert res.non_monotonic_count == 1
    assert res.duplicate_count == 0


def test_audit_timestamps_auto_detects_seconds_unit() -> None:
    df = _make_trial_df(30, dt_ms=1.0 / 60.0)  # timestamps in seconds like real FoG-STAR
    res = audit_timestamps(df, expected_hz=60.0)
    assert res.detected_timestamp_unit == "seconds"
    assert res.unit_scale_to_ms == 1000.0
    assert abs(float(res.median_dt_ms) - 16.6667) < 0.01
    assert abs(float(res.estimated_hz_from_median) - 60.0) < 0.1


def test_detect_missing_runs_captures_exact_nan_burst() -> None:
    df = _make_trial_df(60)
    df.loc[10:15, "ankleL_acc_x"] = np.nan  # 6 samples = 100 ms at 60 Hz
    df.loc[12:14, "fog"] = 1
    runs = detect_missing_runs(df, columns=["ankleL_acc_x", "back_acc_x"], expected_hz=60.0)
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["channel"] == "ankleL_acc_x"
    assert row["length_samples"] == 6
    assert abs(float(row["duration_ms"]) - 100.0) < 0.01
    assert bool(row["overlaps_fog"]) is True
    assert int(row["fog_overlap_samples"]) == 3

    summary = summarize_gap_distribution(runs)
    assert summary["total_gap_runs"] == 1
    assert summary["pct_gaps_le_100ms"] == 100.0


def test_cross_node_missingness_correlation() -> None:
    df = _make_trial_df(100)
    # Simultaneous drop on ankleL and back for 20 samples
    for col in ["ankleL_acc_x", "ankleL_gyro_x", "back_acc_x", "back_gyro_x"]:
        df.loc[20:39, col] = np.nan
    matrices = compute_stream_missingness_matrices(df, positions=("ankleL", "back"))
    phi = matrices["cross_node_phi_correlation"]
    assert phi["ankleL"]["back"] == 1.0
    assert matrices["within_node_stats"]["ankleL"]["any_channel_missing_pct"] == 20.0
