"""Tests for CSV, JSON, and HTML experiment export bundles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.reporting.export import export_experiment_bundle


def _make_synthetic_cohort(n_subjects: int = 4, n_per_subj: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    cols = ["ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z", "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z"]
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
            **{c: np.sin(2.0 * np.pi * 1.5 * t) + 0.05 * rng.normal(size=n_per_subj) for c in cols},
        }
        df_s = pd.DataFrame(data)
        if s != n_subjects:
            df_s.loc[60:179, "fog"] = 1
            df_s.loc[60:179, "fog_severity"] = 2
            for c in cols:
                df_s.loc[60:179, c] = 1.5 * np.sin(2.0 * np.pi * 4.5 * t[60:180])
        frames.append(df_s)
    return pd.concat(frames, ignore_index=True)


def test_export_experiment_bundle_creates_all_artifacts(tmp_path: Path) -> None:
    df = _make_synthetic_cohort()
    cols = [c for c in df.columns if c.startswith("ankleL_")]
    exp = run_loso_experiment(
        df_raw=df,
        sensor_columns=cols,
        model_cfg=ModelConfig(name="random_forest", n_estimators=15, max_depth=5, random_state=42, n_jobs=1),
        window_spec=WindowSpec(window_seconds=2.0, stride_seconds=0.5, expected_hz=60.0),
    )

    run_dir = export_experiment_bundle(
        exp=exp,
        output_dir=tmp_path,
        experiment_config={"seed": 42},
        dataset_sha256="dummy_sha",
        seed=42,
        run_id="test_run",
    )

    for fname in (
        "metrics_summary.csv",
        "fold_metrics.csv",
        "window_predictions.csv",
        "event_predictions.csv",
        "gt_event_attribution.csv",
        "fold_thresholds.csv",
        "run_metadata.json",
        "research_report.html",
    ):
        assert (run_dir / fname).exists(), f"Missing exported file: {fname}"
