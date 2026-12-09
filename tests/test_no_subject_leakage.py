"""Tests proving strict participant-independent splitting and zero test-to-train leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.models.baseline import ModelConfig
from fogtrust.models.train import fit_fold_model
from fogtrust.preprocessing.windowing import WindowSpec


def _make_multi_subject_synthetic_df(n_subjects: int = 5, n_per_subj: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    cols = [
        "ankleL_acc_x",
        "ankleL_acc_y",
        "ankleL_acc_z",
        "ankleL_gyro_x",
        "ankleL_gyro_y",
        "ankleL_gyro_z",
        "back_acc_x",
        "back_acc_y",
        "back_acc_z",
        "back_gyro_x",
        "back_gyro_y",
        "back_gyro_z",
    ]
    frames = []
    t = np.arange(n_per_subj, dtype=float) / 60.0
    for s in range(1, n_subjects + 1):
        data = {
            "timestamp": t,
            "subjectID": s,
            "sessionID": 1,
            "taskID": 1,
            "activity": 1,
            "fog": 0,
            "fog_severity": 0,
        }
        # Walk signal (~1.5 Hz)
        for c in cols:
            data[c] = np.sin(2.0 * np.pi * 1.5 * t) + 0.05 * rng.normal(size=n_per_subj)

        df_s = pd.DataFrame(data)
        if s != n_subjects:  # Leave last subject with 0 FoG to test single-class fold too!
            df_s.loc[120:239, "fog"] = 1
            df_s.loc[120:239, "fog_severity"] = 2
            # 4.5 Hz trembling signature during FoG
            for c in cols:
                df_s.loc[120:239, c] = 1.5 * np.sin(2.0 * np.pi * 4.5 * t[120:240])
        frames.append(df_s)
    return pd.concat(frames, ignore_index=True)


def test_loso_disjoint_subjects_and_no_test_contamination() -> None:
    df = _make_multi_subject_synthetic_df(n_subjects=5)
    cols = [c for c in df.columns if c.startswith(("ankleL_", "back_"))]

    mcfg = ModelConfig(name="random_forest", n_estimators=20, max_depth=6, random_state=42, n_jobs=1)
    wspec = WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0)

    out_clean = run_loso_experiment(
        df_raw=df,
        sensor_columns=cols,
        model_cfg=mcfg,
        window_spec=wspec,
    )

    # Modify held-out subject 1 drastically in test copy -> subjects 2..5 predictions MUST be identical?
    # Wait: modifying subject 1 changes training for 2..5, whereas modifying subject 5 MUST NOT change
    # fold thresholds or predictions for subject 5's model (the model trained on 1..4)!
    df_corrupted_s5 = df.copy()
    df_corrupted_s5.loc[df_corrupted_s5["subjectID"] == 5, cols] = np.nan
    out_corrupted = run_loso_experiment(
        df_raw=df_corrupted_s5,
        sensor_columns=cols,
        model_cfg=mcfg,
        window_spec=wspec,
    )

    t_clean_s5 = out_clean.fold_thresholds[out_clean.fold_thresholds["held_out_subject"] == 5].iloc[0]
    t_corr_s5 = out_corrupted.fold_thresholds[out_corrupted.fold_thresholds["held_out_subject"] == 5].iloc[0]
    assert t_clean_s5["decision_threshold"] == t_corr_s5["decision_threshold"]
    assert t_clean_s5["confidence_margin"] == t_corr_s5["confidence_margin"]
    assert t_clean_s5["quality_abstention_threshold"] == t_corr_s5["quality_abstention_threshold"]


def test_imputer_fits_only_on_training_fold() -> None:
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 1000.0, np.nan], "f2": [0.0, 1.0, 0.0, 1.0, 999.0, 999.0]})
    y = np.array([0, 1, 0, 1, 0, 1])
    groups = np.array([1, 1, 2, 2, 3, 3])

    train_mask = groups != 3
    fitted = fit_fold_model(
        X.iloc[train_mask],
        y[train_mask],
        groups[train_mask],
        model_cfg=ModelConfig(name="logistic_regression", random_state=42),
        enable_calibration=False,
        tune_thresholds=False,
    )
    imputer = fitted.estimator.named_steps["imputer"]
    # Median of training subjects 1 & 2 for f1 is 2.5 (1000.0 from held-out subject 3 must NOT leak!)
    assert np.isclose(imputer.statistics_[0], 2.5)
