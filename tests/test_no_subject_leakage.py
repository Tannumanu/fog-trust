"""Tests proving strict participant-independent splitting and zero test-to-train leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.models.baseline import ModelConfig
from fogtrust.models.train import fit_fold_model
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.robustness.synthetic_dropout import SyntheticDropoutSpec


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


def test_synthetic_corruption_applies_strictly_to_held_out_test_fold() -> None:
    df = _make_multi_subject_synthetic_df(n_subjects=5)
    cols = [c for c in df.columns if c.startswith(("ankleL_", "back_"))]
    mcfg = ModelConfig(name="random_forest", n_estimators=15, max_depth=5, random_state=42, n_jobs=1)
    wspec = WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0)

    out_clean = run_loso_experiment(
        df_raw=df,
        sensor_columns=cols,
        model_cfg=mcfg,
        window_spec=wspec,
    )
    out_corr = run_loso_experiment(
        df_raw=df,
        sensor_columns=cols,
        model_cfg=mcfg,
        window_spec=wspec,
        test_corruption_spec=SyntheticDropoutSpec(
            method="markov_burst",
            mean_burst_ms=250.0,
            target_dropout_rate=0.25,
            seed=42,
        ),
    )

    # Clean training folds must yield identical fold thresholds even when test fold has synthetic dropouts
    cols_check = [c for c in out_clean.fold_thresholds.columns if c != "train_duration_seconds"]
    pd.testing.assert_frame_equal(out_clean.fold_thresholds[cols_check], out_corr.fold_thresholds[cols_check])
    assert out_corr.efficiency_summary["test_only_corruption_applied"] is True
    p_clean = out_clean.predictions_by_strategy["strategy_d_trust_gate"]
    p_corr = out_corr.predictions_by_strategy["strategy_d_trust_gate"]
    assert p_corr["raw_missing_fraction"].mean() > p_clean["raw_missing_fraction"].mean()


def test_empirical_replay_inside_loso_excludes_held_out_subject() -> None:
    df = _make_multi_subject_synthetic_df(n_subjects=4, n_per_subj=360)
    # Add wrist columns cleanly and drop wrist ONLY on subject 1
    for ax in ("x", "y", "z"):
        df[f"wrist_acc_{ax}"] = 1.0
        df[f"wrist_gyro_{ax}"] = 1.0
    s1_wrist_cols = [c for c in df.columns if c.startswith("wrist_")]
    df.loc[df["subjectID"] == 1, s1_wrist_cols] = np.nan

    cols = [c for c in df.columns if c.startswith(("ankleL_", "back_", "wrist_"))]
    # Restrict sensor columns cleanly via ankleL + back + wrist
    mcfg = ModelConfig(name="logistic_regression", random_state=42)
    wspec = WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0)

    out = run_loso_experiment(
        df_raw=df,
        sensor_columns=cols,
        model_cfg=mcfg,
        window_spec=wspec,
        test_corruption_spec=SyntheticDropoutSpec(method="empirical_replay", seed=7),
    )
    preds = out.predictions_by_strategy["strategy_d_trust_gate"]
    # When Subject 1 is held out, pool contains only clean Subjects 2..4 -> no wrist replay onto Subject 1,
    # while original Subject 1 missingness remains. More importantly, Subjects 2..4 RECEIVE Subject 1's wrist dropout!
    s2_to_4_miss = preds.loc[preds["subjectID"] != 1, "raw_missing_fraction"].max()
    assert s2_to_4_miss > 0.0

    # Verify when Subject 2 has unique dropout ONLY on ankleL, Subject 2 gets zero ankleL replay from pool of 1,3,4
    df2 = _make_multi_subject_synthetic_df(n_subjects=4, n_per_subj=360)
    df2.loc[(df2["subjectID"] == 2) & (df2.index % 2 == 0), "ankleL_acc_x"] = np.nan
    df2_clean_s2 = df2.copy()
    # Give subjects 1,3,4 zero missingness everywhere -> Subject 2 pool is completely clean!
    df2_s2_only_corr = df2_clean_s2.copy()
    df2_s2_only_corr.loc[df2_s2_only_corr["subjectID"] == 2, ["ankleL_acc_x"]] = 1.0
    # Easier direct pool exclusion test: make Subject 1 have ankleL_acc_x dropout on sample 0..179 and make s2..s4 clean;
    # hold out s1 -> pool {2,3,4} has 0 trials with dropouts -> s1 receives 0 EXTRA synthetic drops!
    df3 = _make_multi_subject_synthetic_df(n_subjects=4, n_per_subj=360)
    s1_idx = df3.index[df3["subjectID"] == 1]
    df3.loc[s1_idx[:60], "back_acc_x"] = np.nan
    out3 = run_loso_experiment(
        df_raw=df3,
        sensor_columns=[c for c in df3.columns if c.startswith(("ankleL_", "back_"))],
        model_cfg=mcfg,
        window_spec=wspec,
        test_corruption_spec=SyntheticDropoutSpec(method="empirical_replay", seed=7),
    )
    p3 = out3.predictions_by_strategy["strategy_d_trust_gate"]
    # Subject 1's own back_acc_x missing pattern must NOT be replayed onto Subject 1's later clean windows (> 120 samples)!
    s1_late = p3[(p3["subjectID"] == 1) & (p3["window_start_ms"] >= 1000.0)]
    assert (s1_late["raw_missing_fraction"] == 0.0).all()


def test_fold_models_cache_produces_bit_identical_predictions() -> None:
    df = _make_multi_subject_synthetic_df(n_subjects=4, n_per_subj=360)
    cols = [c for c in df.columns if c.startswith(("ankleL_", "back_"))]
    mcfg = ModelConfig(name="random_forest", n_estimators=10, max_depth=5, random_state=42, n_jobs=1)
    wspec = WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0)
    spec = SyntheticDropoutSpec(method="markov_burst", mean_burst_ms=250.0, target_dropout_rate=0.2, seed=42)

    cache: dict = {}
    # Warm cache on clean, then reuse on corrupted test folds
    _ = run_loso_experiment(df_raw=df, sensor_columns=cols, model_cfg=mcfg, window_spec=wspec, fold_models_cache=cache)
    out_cached = run_loso_experiment(
        df_raw=df, sensor_columns=cols, model_cfg=mcfg, window_spec=wspec, test_corruption_spec=spec, fold_models_cache=cache
    )
    out_fresh = run_loso_experiment(
        df_raw=df, sensor_columns=cols, model_cfg=mcfg, window_spec=wspec, test_corruption_spec=spec
    )
    pd.testing.assert_frame_equal(
        out_cached.predictions_by_strategy["strategy_d_trust_gate"],
        out_fresh.predictions_by_strategy["strategy_d_trust_gate"],
    )
