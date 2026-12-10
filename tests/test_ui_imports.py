"""UI syntax, configuration parity, and Streamlit AppTest checks.

Distinction:
- `test_streamlit_pages_compile_without_syntax_errors` checks syntax/compilation only.
- Parity & `AppTest` checks exercise widget wiring, `configs/default.yaml` parity, and
  Track 2 rendering logic deterministically, and do NOT substitute for manual browser acceptance.
"""

from __future__ import annotations

import ast
import base64
import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from fogtrust.data.schema import EXPECTED_ALL_SENSOR_CSV_COLUMNS
from fogtrust.reporting.ui_helpers import get_config, load_cached_sensor_data
from fogtrust.utils.config import load_config


def _decode_plotly_values(arr_obj: object) -> list[float]:
    if isinstance(arr_obj, list):
        return [float(v) for v in arr_obj]
    if isinstance(arr_obj, dict) and "bdata" in arr_obj and "dtype" in arr_obj:
        raw = base64.b64decode(str(arr_obj["bdata"]))
        return [float(v) for v in np.frombuffer(raw, dtype=np.dtype(str(arr_obj["dtype"])))]
    raise TypeError(f"Unsupported Plotly array payload: {type(arr_obj)}")


def test_streamlit_pages_compile_without_syntax_errors() -> None:
    app_files = [Path("app/streamlit_app.py"), *sorted(Path("app/pages").glob("*.py"))]
    assert len(app_files) == 7
    for fpath in app_files:
        py_compile.compile(str(fpath), doraise=True)


def test_model_lab_config_parity_with_default_yaml(tmp_path: Path, monkeypatch) -> None:
    src_text = Path("app/pages/3_Model_Lab.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    dumped = ast.dump(tree)

    assert "hist_gb" in src_text
    assert 'minimum_usable_channels=int(cfg["quality"]["minimum_usable_channels"])' in src_text
    assert "calibration_method" in dumped
    assert "inner_cv_splits" in dumped
    assert "min_consecutive_fog_windows" in dumped

    # Hermetic AppTest check ensuring UI widgets render cleanly with hist_gb selectable
    n = 180
    df = pd.DataFrame({col: np.zeros(n, dtype=float) for col in EXPECTED_ALL_SENSOR_CSV_COLUMNS})
    df["timestamp"] = np.arange(n, dtype=float) / 60.0
    df["activity"] = 1
    df["fog"] = 0
    df["fog_severity"] = 0
    df["subjectID"] = 1
    df["sessionID"] = 1
    df["taskID"] = 1
    sensor_csv = tmp_path / "sensor_data.csv"
    df.to_csv(sensor_csv, index=False)

    base_cfg = load_config("configs/default.yaml")
    test_cfg = {
        **base_cfg,
        "dataset": {**base_cfg["dataset"], "sensor_csv": str(sensor_csv)},
        "reporting": {**base_cfg["reporting"], "results_dir": str(tmp_path / "results")},
    }
    monkeypatch.setattr("fogtrust.reporting.ui_helpers.load_config", lambda _: test_cfg)
    get_config.clear()
    load_cached_sensor_data.clear()
    try:
        at = AppTest.from_file(Path("app/pages/3_Model_Lab.py").resolve(), default_timeout=20).run()
        assert len(at.exception) == 0
        model_box = next(s for s in at.selectbox if s.label == "Baseline Model")
        assert "hist_gb" in model_box.options
        assert "random_forest" in model_box.options
        assert base_cfg["quality"]["minimum_usable_channels"] == 6
    finally:
        get_config.clear()
        load_cached_sensor_data.clear()


def test_reliability_results_track2_uses_tier_quality_and_fold_threshold(tmp_path: Path, monkeypatch) -> None:
    n = 180
    df = pd.DataFrame({col: np.sin(np.linspace(0, 4.0, n)) for col in EXPECTED_ALL_SENSOR_CSV_COLUMNS})
    df["timestamp"] = np.arange(n, dtype=float) / 60.0
    df["activity"] = 1
    df["fog"] = 0
    df.loc[60:119, "fog"] = 1
    df["fog_severity"] = 0
    df.loc[60:119, "fog_severity"] = 2
    df["subjectID"] = 1
    df["sessionID"] = 1
    df["taskID"] = 1
    sensor_csv = tmp_path / "sensor_data.csv"
    df.to_csv(sensor_csv, index=False)

    run_dir = tmp_path / "results" / "runs" / "synthetic_hier_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "run_id": "synthetic_hier_test",
                "model_name": "random_forest",
                "sensor_config": "hierarchical_4_imu_tiers",
                "strategy_name": "strategy_cd_fallback_plus_trust_gate",
                "coverage_percent": 100.0,
                "abstained_sensor_dropout": 0,
                "abstained_ambiguous_motion": 0,
                "window_precision": 1.0,
                "window_recall": 1.0,
                "window_specificity": 1.0,
                "window_f1": 1.0,
                "window_pr_auc": 1.0,
                "aurc": 0.0,
                "detected_event_count": 1,
                "missed_model_error_count": 0,
                "uncertain_sensor_loss_count": 0,
                "false_alerts_per_total_hour": 0.0,
            }
        ]
    ).to_csv(run_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "run_id": "synthetic_hier_test",
                "subjectID": 1,
                "strategy_name": "strategy_cd_fallback_plus_trust_gate",
                "f1": 1.0,
                "pr_auc": 1.0,
                "balanced_accuracy": 1.0,
                "specificity": 1.0,
                "coverage_percent": 100.0,
                "event_recall": 1.0,
            }
        ]
    ).to_csv(run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "fold_id": 0,
                "held_out_subject": 1,
                "train_windows": 10,
                "test_windows": 2,
                "decision_threshold": 0.4,
                "quality_abstention_threshold": 75.0,
                "confidence_margin": 0.05,
                "train_duration_seconds": 0.1,
            }
        ]
    ).to_csv(run_dir / "fold_thresholds.csv", index=False)
    pd.DataFrame(
        [
            {
                "subjectID": 1,
                "sessionID": 1,
                "taskID": 1,
                "window_start_ms": 0.0,
                "window_end_ms": 2000.0,
                "y_fog": 0,
                "y_pred": 0,
                "predicted_label": "NO_FOG",
                "predicted_probability": 0.1,
                "unmasked_probability": 0.1,
                "decision_threshold": 0.4,
                "quality_threshold": 75.0,
                "sensor_quality_score": 42.0,
                "tier_quality_score": 96.5,
                "sensor_quality_state": "DEGRADED",
                "raw_missing_fraction": 0.0,
                "available_imu_count": 3,
                "dropout_abstained": False,
                "abstention_reason": "NONE",
                "is_abstained": False,
                "handling_strategy": "strategy_cd_fallback_plus_trust_gate",
                "fallback_tier_used": "ankles_and_back",
            },
            {
                "subjectID": 1,
                "sessionID": 1,
                "taskID": 1,
                "window_start_ms": 500.0,
                "window_end_ms": 2500.0,
                "y_fog": 1,
                "y_pred": 1,
                "predicted_label": "FOG",
                "predicted_probability": 0.9,
                "unmasked_probability": 0.9,
                "decision_threshold": 0.4,
                "quality_threshold": 75.0,
                "sensor_quality_score": 40.0,
                "tier_quality_score": 91.0,
                "sensor_quality_state": "GOOD",
                "raw_missing_fraction": 0.0,
                "available_imu_count": 3,
                "dropout_abstained": False,
                "abstention_reason": "NONE",
                "is_abstained": False,
                "handling_strategy": "strategy_cd_fallback_plus_trust_gate",
                "fallback_tier_used": "ankles_and_back",
            },
        ]
    ).to_csv(run_dir / "window_predictions.csv", index=False)
    pd.DataFrame(
        [{"strategy_name": "strategy_cd_fallback_plus_trust_gate", "severity_name": "Trembling", "outcome": "DETECTED"}]
    ).to_csv(run_dir / "gt_event_attribution.csv", index=False)

    base_cfg = load_config("configs/default.yaml")
    test_cfg = {
        **base_cfg,
        "dataset": {**base_cfg["dataset"], "sensor_csv": str(sensor_csv)},
        "reporting": {**base_cfg["reporting"], "results_dir": str(tmp_path / "results")},
    }
    monkeypatch.setattr("fogtrust.reporting.ui_helpers.load_config", lambda _: test_cfg)
    get_config.clear()
    load_cached_sensor_data.clear()
    try:
        at = AppTest.from_file(Path("app/pages/5_Reliability_Results.py").resolve(), default_timeout=20).run()
        assert len(at.exception) == 0
        spec = _get_replay_spec(at)
        tier_trace = next(t for t in spec["data"] if t.get("name") == "Tier Quality Score")
        assert _decode_plotly_values(tier_trace["y"]) == [96.5, 91.0]
        ann_texts = [a.get("text", "") for a in spec["layout"].get("annotations", [])]
        assert "Track 2: Active Tier Quality Score (0–100) & Available IMUs" in ann_texts
        assert "Fold Quality Gate (75)" in ann_texts
    finally:
        get_config.clear()
        load_cached_sensor_data.clear()


def _get_replay_spec(at: AppTest) -> dict:
    for chart in at.get("plotly_chart"):
        spec = json.loads(chart.proto.spec)
        title_txt = spec.get("layout", {}).get("title", {}).get("text", "")
        if str(title_txt).startswith("Episode Replay"):
            return spec
    raise AssertionError("Episode Replay Plotly chart not found on page")


def test_real_reliability_results_replay_parity_if_present() -> None:
    rf_dir = Path("results/runs/stage1_random_forest_all_4_imus")
    hier_dir = Path("results/runs/stage2_hierarchical_synthetic_markov_500ms")
    sensor_csv = Path("data/raw/FoG-STAR/sensor_data.csv")
    if not (rf_dir.exists() and hier_dir.exists() and sensor_csv.exists()):
        return

    at = AppTest.from_file(Path("app/pages/5_Reliability_Results.py").resolve(), default_timeout=30).run()
    assert len(at.exception) == 0

    run_box = next(s for s in at.selectbox if s.label == "Select Saved Experiment Run")
    run_box.select("stage1_random_forest_all_4_imus").run()
    strat_box = next(s for s in at.selectbox if s.label == "Confusion Matrix Strategy")
    strat_box.select("strategy_d_trust_gate").run()
    assert len(at.exception) == 0
    spec_rf = _get_replay_spec(at)
    ann_rf = [a.get("text", "") for a in spec_rf["layout"].get("annotations", [])]
    assert "Fold Quality Gate (45)" in ann_rf

    run_box = next(s for s in at.selectbox if s.label == "Select Saved Experiment Run")
    run_box.select("stage2_hierarchical_synthetic_markov_500ms").run()
    strat_box = next(s for s in at.selectbox if s.label == "Confusion Matrix Strategy")
    strat_box.select("strategy_cd_fallback_plus_trust_gate").run()
    assert len(at.exception) == 0
    spec_h = _get_replay_spec(at)
    assert any(t.get("name") == "Tier Quality Score" for t in spec_h["data"])
    ann_h = [a.get("text", "") for a in spec_h["layout"].get("annotations", [])]
    assert "Track 2: Active Tier Quality Score (0–100) & Available IMUs" in ann_h
    assert "Fold Quality Gate (55)" in ann_h


def test_reliability_results_handles_missing_window_predictions_gracefully(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "results" / "runs" / "lightweight_clone_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "run_id": "lightweight_clone_run",
                "model_name": "random_forest",
                "sensor_config": "all_4_imus",
                "strategy_name": "strategy_d_trust_gate",
                "coverage_percent": 80.68,
                "abstained_sensor_dropout": 100,
                "abstained_ambiguous_motion": 50,
                "window_precision": 0.70,
                "window_recall": 0.71,
                "window_specificity": 0.92,
                "window_f1": 0.7074,
                "window_pr_auc": 0.6531,
                "aurc": 0.0903,
                "detected_event_count": 78,
                "missed_model_error_count": 20,
                "uncertain_sensor_loss_count": 3,
                "false_alerts_per_total_hour": 63.68,
            }
        ]
    ).to_csv(run_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "run_id": "lightweight_clone_run",
                "subjectID": 1,
                "strategy_name": "strategy_d_trust_gate",
                "f1": 0.7,
                "pr_auc": 0.65,
                "balanced_accuracy": 0.8,
                "specificity": 0.9,
                "coverage_percent": 80.0,
                "event_recall": 0.8,
            }
        ]
    ).to_csv(run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(
        [{"strategy_name": "strategy_d_trust_gate", "severity_name": "Trembling", "outcome": "DETECTED"}]
    ).to_csv(run_dir / "gt_event_attribution.csv", index=False)

    base_cfg = load_config("configs/default.yaml")
    test_cfg = {
        **base_cfg,
        "dataset": {**base_cfg["dataset"], "sensor_csv": str(tmp_path / "missing_sensor_data.csv")},
        "reporting": {**base_cfg["reporting"], "results_dir": str(tmp_path / "results")},
    }
    monkeypatch.setattr("fogtrust.reporting.ui_helpers.load_config", lambda _: test_cfg)
    get_config.clear()
    load_cached_sensor_data.clear()
    try:
        at = AppTest.from_file(Path("app/pages/5_Reliability_Results.py").resolve(), default_timeout=20).run()
        assert len(at.exception) == 0
        assert any("window_predictions.csv" in elem.value for elem in at.info)
        assert any(s.label == "Inspect Strategy (Summary / Per-Subject View)" for s in at.selectbox)
    finally:
        get_config.clear()
        load_cached_sensor_data.clear()

