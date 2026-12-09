"""Tests for Stage 2 Hierarchical Sensor-Subset Routing (Strategy C)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.data.schema import EXPECTED_SENSOR_COLUMNS
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.robustness.hierarchical_routing import (
    SensorTier,
    run_hierarchical_routing_loso,
)


def _make_4imu_cohort(n_subjects: int = 4, n_per_subj: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    t = np.arange(n_per_subj, dtype=float) / 60.0
    frames = []
    for s in range(1, n_subjects + 1):
        data = {
            "timestamp": t,
            "subjectID": s,
            "sessionID": 1,
            "taskID": 1,
            "activity": 1,
            "fog": 0,
            "fog_severity": 0,
            **{c: np.sin(2.0 * np.pi * 1.5 * t) + 0.05 * rng.normal(size=n_per_subj) for c in EXPECTED_SENSOR_COLUMNS},
        }
        df_s = pd.DataFrame(data)
        if s != n_subjects:
            df_s.loc[60:179, "fog"] = 1
            df_s.loc[60:179, "fog_severity"] = 2
            for c in EXPECTED_SENSOR_COLUMNS:
                df_s.loc[60:179, c] = 1.8 * np.sin(2.0 * np.pi * 4.5 * t[60:180])
        frames.append(df_s)
    df = pd.concat(frames, ignore_index=True)

    # On held-out subject 1, drop ankleL and back completely (mirroring Subject 17 in FoG-STAR!)
    s1_mask = df["subjectID"] == 1
    for pos in ("ankleL", "back"):
        cols = [c for c in EXPECTED_SENSOR_COLUMNS if c.startswith(f"{pos}_")]
        df.loc[s1_mask, cols] = np.nan
    return df


def test_hierarchical_routing_falls_back_when_ankleL_and_back_drop() -> None:
    df = _make_4imu_cohort()
    tiers = (
        SensorTier("all_4_imus", ("ankleL", "ankleR", "back", "wrist"), 1),
        SensorTier("ankleR_only", ("ankleR",), 2),
        SensorTier("wrist_only", ("wrist",), 3),
    )
    out = run_hierarchical_routing_loso(
        df_raw=df,
        model_cfg=ModelConfig(name="random_forest", n_estimators=15, max_depth=5, random_state=42, n_jobs=1),
        window_spec=WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0),
        tiers=tiers,
    )
    preds = out.predictions_by_strategy["strategy_c_hierarchical_fallback"]
    s1_tiers = set(preds.loc[preds["subjectID"] == 1, "fallback_tier_used"].unique())
    s2_tiers = set(preds.loc[preds["subjectID"] == 2, "fallback_tier_used"].unique())

    assert s1_tiers == {"ankleR_only"}
    assert s2_tiers == {"all_4_imus"}
    assert out.pooled_metrics_by_strategy["strategy_c_hierarchical_fallback"]["coverage_percent"] == 100.0
