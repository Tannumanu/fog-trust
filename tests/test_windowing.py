"""Tests for trial-safe windowing and quality scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.preprocessing.windowing import WindowSpec, build_windows
from fogtrust.quality.availability import compute_window_availability
from fogtrust.quality.quality_score import (
    QUALITY_GOOD,
    QUALITY_INSUFFICIENT,
    QualityConfig,
    score_windows,
)


def _make_two_subject_df(n_per_subj: int = 180) -> pd.DataFrame:
    rows = []
    cols = [
        "ankleL_acc_x",
        "ankleL_acc_y",
        "ankleL_acc_z",
        "ankleL_gyro_x",
        "ankleL_gyro_y",
        "ankleL_gyro_z",
    ]
    for subj in (1, 2):
        df = pd.DataFrame(
            {
                "timestamp": np.arange(n_per_subj, dtype=float) / 60.0,
                "subjectID": subj,
                "sessionID": 1,
                "taskID": 1,
                "activity": 1,
                "fog": 0,
                "fog_severity": 0,
                **{c: np.sin(np.linspace(0, 10, n_per_subj)) for c in cols},
            }
        )
        if subj == 1:
            df.loc[60:119, "fog"] = 1
            df.loc[60:119, "fog_severity"] = 2
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def test_build_windows_preserves_trial_boundaries_and_labels() -> None:
    df = _make_two_subject_df(180)  # 3s per subject -> 120-sample window, 30-sample stride -> 3 windows/subj
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    spec = WindowSpec(
        window_seconds=2.0,
        stride_seconds=0.5,
        expected_hz=60.0,
        fog_fraction_threshold=0.25,
        unit_scale_to_ms=1000.0,
    )
    wdata = build_windows(df, sensor_columns=cols, spec=spec)
    assert len(wdata.metadata) == 6
    assert (wdata.metadata["subjectID"] == 1).sum() == 3
    assert (wdata.metadata["subjectID"] == 2).sum() == 3
    # Subject 1 windows: [0:120] has 60/120=0.5 FoG, [30:150] has 60/120=0.5, [60:180] has 60/120=0.5
    assert (wdata.y[:3] == 1).all()
    assert (wdata.y[3:] == 0).all()


def test_build_windows_never_bridges_timestamp_jump() -> None:
    df = _make_two_subject_df(240)
    df = df[df["subjectID"] == 1].copy()
    # Jump at sample 130 so seg1 has 130 samples (1 window), seg2 has 110 samples (<120 -> 0 windows)
    df.loc[130:, "timestamp"] += 5.0
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    wdata = build_windows(df, sensor_columns=cols, spec=WindowSpec())
    assert len(wdata.metadata) == 1


def test_score_windows_flags_good_and_insufficient() -> None:
    df = _make_two_subject_df(120)
    df = df[df["subjectID"] == 1].copy()
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    # Duplicate subject 1 as subject 2 and wipe out all channels on subject 2
    df2 = df.copy()
    df2["subjectID"] = 2
    df2[cols] = np.nan
    both = pd.concat([df, df2], ignore_index=True)

    wdata = build_windows(both, sensor_columns=cols, spec=WindowSpec())
    qdf = score_windows(wdata, qcfg=QualityConfig(minimum_usable_channels=4))
    assert qdf.loc[0, "sensor_quality_state"] == QUALITY_GOOD
    assert qdf.loc[0, "sensor_quality_score"] == 100.0
    assert qdf.loc[1, "sensor_quality_state"] == QUALITY_INSUFFICIENT
    assert qdf.loc[1, "sensor_quality_score"] < 55.0


def test_compute_window_availability_requires_all_axes_and_modalities() -> None:
    df = _make_two_subject_df(120)
    df = df[df["subjectID"] == 1].copy()
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    df_partial = df.copy()
    df_partial["subjectID"] = 2
    df_partial["ankleL_gyro_y"] = np.nan
    both = pd.concat([df, df_partial], ignore_index=True)

    wdata = build_windows(both, sensor_columns=cols, spec=WindowSpec())
    avail = compute_window_availability(
        wdata.signal_tensor,
        wdata.sensor_columns,
        channel_min_valid_fraction=0.75,
    )

    assert bool(avail.loc[0, "node_ankleL_acc_available"]) is True
    assert bool(avail.loc[0, "node_ankleL_gyro_available"]) is True
    assert bool(avail.loc[0, "node_ankleL_available"]) is True

    assert bool(avail.loc[1, "node_ankleL_acc_available"]) is True
    assert bool(avail.loc[1, "node_ankleL_gyro_available"]) is False
    assert bool(avail.loc[1, "node_ankleL_available"]) is False
