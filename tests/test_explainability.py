"""Tests for leakage-free fold-averaged permutation feature importance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.features.explainability import compute_loso_permutation_importance
from fogtrust.features.extract import extract_window_features
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec, build_windows


def test_loso_permutation_importance_ranks_informative_signal() -> None:
    rng = np.random.default_rng(11)
    n_per = 360
    t = np.arange(n_per, dtype=float) / 60.0
    frames = []
    cols = ["ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z"]
    for s in (1, 2, 3, 4):
        df_s = pd.DataFrame(
            {
                "timestamp": t,
                "subjectID": s,
                "sessionID": 1,
                "taskID": 1,
                "activity": 1,
                "fog": 0,
                "fog_severity": 0,
                **{c: 0.2 * np.sin(2 * np.pi * 1.2 * t) + 0.02 * rng.normal(size=n_per) for c in cols},
            }
        )
        if s != 4:  # Subject 4 has single class -> must be skipped gracefully
            df_s.loc[150:269, "fog"] = 1
            df_s.loc[150:269, "fog_severity"] = 2
            for c in cols:
                df_s.loc[150:269, c] = 2.0 * np.sin(2 * np.pi * 5.0 * t[150:270])
        frames.append(df_s)

    df = pd.concat(frames, ignore_index=True)
    wdata = build_windows(df, sensor_columns=cols, spec=WindowSpec())
    X_df, _ = extract_window_features(wdata, fill_unavailable=None)
    imp = compute_loso_permutation_importance(
        wdata=wdata,
        X_df=X_df,
        model_cfg=ModelConfig(name="random_forest", n_estimators=20, max_depth=5, random_state=42, n_jobs=1),
        n_repeats=2,
        top_k=10,
    )
    assert not imp.empty
    assert imp["evaluable_folds"].iloc[0] == 3
    assert imp["importance_mean"].iloc[0] >= 0.0
