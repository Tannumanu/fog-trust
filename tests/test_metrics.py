"""Tests for window metrics, single-class folds, 3-state event engine, and Risk-Coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fogtrust.evaluation.classification import compute_window_metrics
from fogtrust.evaluation.coverage_risk import compute_risk_coverage_curve
from fogtrust.evaluation.event_metrics import (
    EventEvalConfig,
    evaluate_events,
    reconstruct_three_state_events,
)
from fogtrust.robustness.strategies import (
    PRED_ABSTAIN_AMBIGUOUS,
    PRED_ABSTAIN_DROPOUT,
    PRED_FOG,
    PRED_NO_FOG,
    REASON_AMBIGUOUS_MOTION,
    REASON_NONE,
    REASON_SENSOR_DROPOUT,
    STRATEGY_D_TRUST_GATE,
    apply_strategy_predictions,
)


def test_single_class_fold_metrics_return_none_safely() -> None:
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 1, 0, 0])
    y_prob = np.array([0.1, 0.7, 0.2, 0.1])
    m = compute_window_metrics(y_true, y_pred, y_prob)
    assert m["precision"] is None
    assert m["recall"] is None
    assert m["f1"] is None
    assert m["pr_auc"] is None
    assert m["specificity"] == 0.75
    assert m["coverage_percent"] == 100.0


def test_insufficient_data_is_distinct_from_no_fog() -> None:
    probs = np.array([0.9, 0.1, 0.51, 0.85])
    qdf = pd.DataFrame(
        {
            "sensor_quality_score": [95.0, 95.0, 95.0, 20.0],
            "sensor_quality_state": ["GOOD", "GOOD", "GOOD", "INSUFFICIENT"],
            "raw_missing_fraction": [0.0, 0.0, 0.0, 0.9],
            "usable_channel_count": [12, 12, 12, 0],
        }
    )
    out = apply_strategy_predictions(
        probs=probs,
        quality_df=qdf,
        strategy=STRATEGY_D_TRUST_GATE,
        decision_threshold=0.50,
        quality_threshold=55.0,
        confidence_margin=0.05,
    )
    assert out.loc[0, "predicted_label"] == PRED_FOG
    assert out.loc[1, "predicted_label"] == PRED_NO_FOG
    assert out.loc[2, "predicted_label"] == PRED_ABSTAIN_AMBIGUOUS
    assert out.loc[3, "predicted_label"] == PRED_ABSTAIN_DROPOUT
    assert out.loc[3, "y_pred"] == -1
    assert np.isnan(out.loc[3, "predicted_probability"])


def test_three_state_event_bridges_uncertain_gap_without_double_counting() -> None:
    # Single GT episode from 2000ms to 8000ms
    gt_df = pd.DataFrame(
        [
            {
                "gt_episode_id": 0,
                "subjectID": 1,
                "sessionID": 1,
                "taskID": 1,
                "start_ms": 2000.0,
                "end_ms": 8000.0,
                "duration_ms": 6000.0,
                "dominant_severity": 2,
                "severity_name": "Trembling",
                "dominant_activity": 6,
            }
        ]
    )
    # Windows: NO_FOG, FOG, UNCERTAIN_GAP (1000ms), FOG, NO_FOG
    preds_df = pd.DataFrame(
        [
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 0.0, "window_end_ms": 2000.0,
                "predicted_label": PRED_NO_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 2000.0, "window_end_ms": 4000.0,
                "predicted_label": PRED_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 4000.0, "window_end_ms": 5000.0,
                "predicted_label": PRED_ABSTAIN_DROPOUT, "is_abstained": True, "abstention_reason": REASON_SENSOR_DROPOUT,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 5000.0, "window_end_ms": 7500.0,
                "predicted_label": PRED_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 7500.0, "window_end_ms": 9500.0,
                "predicted_label": PRED_NO_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
            },
        ]
    )

    pred_eps, unc_gaps = reconstruct_three_state_events(
        preds_df,
        cfg=EventEvalConfig(merge_gap_seconds=1.0, min_episode_seconds=1.0, max_uncertain_bridge_ms=2000.0),
    )
    # Must merge into ONE logical episode while preserving UNCERTAIN_GAP explicitly
    assert len(pred_eps) == 1
    assert pred_eps.loc[0, "bridged_uncertain_gap_count"] == 1
    assert len(unc_gaps) == 1

    ev_sum, gt_eval, _ = evaluate_events(gt_df, preds_df, total_recording_hours=0.1)
    assert ev_sum["detected_event_count"] == 1
    assert ev_sum["false_event_count"] == 0
    assert gt_eval.loc[0, "outcome"] == "DETECTED"


def test_missed_event_attribution_separates_model_error_from_sensor_loss() -> None:
    gt_df = pd.DataFrame(
        [
            {
                "gt_episode_id": 0, "subjectID": 1, "sessionID": 1, "taskID": 1,
                "start_ms": 1000.0, "end_ms": 4000.0, "duration_ms": 3000.0,
                "dominant_severity": 3, "severity_name": "Akinesia", "dominant_activity": 6,
            },
            {
                "gt_episode_id": 1, "subjectID": 1, "sessionID": 1, "taskID": 2,
                "start_ms": 1000.0, "end_ms": 4000.0, "duration_ms": 3000.0,
                "dominant_severity": 1, "severity_name": "Shuffling", "dominant_activity": 1,
            },
        ]
    )
    # Episode 0: clean signal, model failed (NO_FOG) -> MISSED_MODEL_ERROR
    # Episode 1: sensor dropout -> UNCERTAIN_SENSOR_LOSS
    preds_df = pd.DataFrame(
        [
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 1000.0, "window_end_ms": 4000.0,
                "predicted_label": PRED_NO_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 2,
                "window_start_ms": 1000.0, "window_end_ms": 4000.0,
                "predicted_label": PRED_ABSTAIN_DROPOUT, "is_abstained": True, "abstention_reason": REASON_SENSOR_DROPOUT,
            },
        ]
    )
    ev_sum, gt_eval, _ = evaluate_events(gt_df, preds_df, total_recording_hours=0.1)
    assert ev_sum["missed_model_error_count"] == 1
    assert ev_sum["uncertain_sensor_loss_count"] == 1
    assert gt_eval.loc[0, "outcome"] == "MISSED_MODEL_ERROR"
    assert gt_eval.loc[1, "outcome"] == "UNCERTAIN_SENSOR_LOSS"


def test_risk_coverage_curve_bounds() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0])
    p = np.array([0.05, 0.1, 0.95, 0.9, 0.48, 0.52, 0.2, 0.85, 0.15, 0.6])
    q = np.array([95, 95, 95, 95, 40, 95, 95, 95, 95, 30], dtype=float)
    rc_df, aurc = compute_risk_coverage_curve(y, p, q)
    assert not rc_df.empty
    assert 0.0 <= aurc <= 1.0


def test_quality_gate_respects_tuned_threshold_below_55_and_structural_min() -> None:
    probs = np.array([0.85, 0.85, 0.85])
    qdf = pd.DataFrame(
        {
            "sensor_quality_score": [48.0, 40.0, 90.0],
            "sensor_quality_state": ["INSUFFICIENT", "INSUFFICIENT", "GOOD"],
            "raw_missing_fraction": [0.25, 0.35, 0.0],
            "usable_channel_count": [10, 10, 4],
            "enough_usable_channels": [True, True, False],
        }
    )
    out_45 = apply_strategy_predictions(
        probs=probs,
        quality_df=qdf,
        strategy=STRATEGY_D_TRUST_GATE,
        decision_threshold=0.50,
        quality_threshold=45.0,
        confidence_margin=0.05,
    )
    assert out_45.loc[0, "predicted_label"] == PRED_FOG
    assert out_45.loc[1, "predicted_label"] == PRED_ABSTAIN_DROPOUT
    assert out_45.loc[2, "predicted_label"] == PRED_ABSTAIN_DROPOUT

    out_55 = apply_strategy_predictions(
        probs=probs,
        quality_df=qdf,
        strategy=STRATEGY_D_TRUST_GATE,
        decision_threshold=0.50,
        quality_threshold=55.0,
        confidence_margin=0.05,
    )
    assert out_55.loc[0, "predicted_label"] == PRED_ABSTAIN_DROPOUT
    assert out_55.loc[1, "predicted_label"] == PRED_ABSTAIN_DROPOUT


def test_risk_coverage_strategy_ranking_and_per_window_thresholds() -> None:
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    # Index 0 is an overconfident low-quality false positive (p=0.98, q=25, y=0)
    probs = np.array([0.98, 0.80, 0.20, 0.82, 0.18, 0.78, 0.22, 0.85, 0.15, 0.76])
    q = np.array([25.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0])
    thrs = np.array([0.50] * 10)

    _, aurc_conf = compute_risk_coverage_curve(
        y, probs, q, decision_threshold=thrs, ranking_mode="confidence_only"
    )
    _, aurc_2d = compute_risk_coverage_curve(
        y,
        probs,
        q,
        decision_threshold=thrs,
        ranking_mode="trust_2d",
        quality_gate_reject_mask=(q < 55.0),
    )
    assert aurc_2d < aurc_conf

    # Per-window threshold array shifts prediction outcome relative to 0.50
    high_thr = np.array([0.99] + [0.50] * 9)
    _, aurc_high_thr = compute_risk_coverage_curve(
        y, probs, q, decision_threshold=high_thr, ranking_mode="confidence_only"
    )
    assert aurc_high_thr == 0.0


def test_window_metrics_include_brier_and_ece_raw_vs_calibrated() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1])
    cal_p = np.array([0.05, 0.10, 0.90, 0.95, 0.15, 0.85])
    raw_p = np.array([0.40, 0.45, 0.55, 0.60, 0.42, 0.58])
    m = compute_window_metrics(y_true, y_pred, y_prob=cal_p, y_raw_prob=raw_p)
    assert m["brier_score"] is not None
    assert m["ece"] is not None
    assert m["raw_brier_score"] is not None
    assert m["raw_ece"] is not None
    assert m["brier_score"] < m["raw_brier_score"]
    assert m["ece"] < m["raw_ece"]


def test_causal_detection_delay_persistence_and_partial_dropout_overlap() -> None:
    gt_df = pd.DataFrame(
        [
            {
                "gt_episode_id": 0,
                "subjectID": 1,
                "sessionID": 1,
                "taskID": 1,
                "start_ms": 2000.0,
                "end_ms": 8000.0,
                "duration_ms": 6000.0,
                "dominant_severity": 2,
                "severity_name": "Trembling",
                "dominant_activity": 6,
            }
        ]
    )
    # Overlapping window starts BEFORE gt_start (1000..3000), plus isolated false positive at 9500..11500
    preds_df = pd.DataFrame(
        [
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 1000.0, "window_end_ms": 3000.0,
                "predicted_label": PRED_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
                "dominant_activity": 6,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 3000.0, "window_end_ms": 5000.0,
                "predicted_label": PRED_ABSTAIN_DROPOUT, "is_abstained": True, "abstention_reason": REASON_SENSOR_DROPOUT,
                "dominant_activity": 6,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 5000.0, "window_end_ms": 7000.0,
                "predicted_label": PRED_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
                "dominant_activity": 6,
            },
            {
                "subjectID": 1, "sessionID": 1, "taskID": 1,
                "window_start_ms": 9500.0, "window_end_ms": 11500.0,
                "predicted_label": PRED_FOG, "is_abstained": False, "abstention_reason": REASON_NONE,
                "dominant_activity": 2,
            },
        ]
    )

    # With min_consecutive_fog_windows=1: causal delay = 3000 - 2000 = +1000ms (never negative -1000ms),
    # true episode has dropout_overlap_fraction = 2000/6000 = 0.333 (not hardcoded 0.0), and 1 false event at activity 2
    ev1, gt1, _ = evaluate_events(
        gt_df, preds_df, total_recording_hours=0.1, cfg=EventEvalConfig(min_consecutive_fog_windows=1)
    )
    assert ev1["detected_event_count"] == 1
    assert gt1.loc[0, "detection_delay_ms"] == 1000.0
    assert abs(float(gt1.loc[0, "dropout_overlap_fraction"]) - 0.333) < 0.01
    assert ev1["false_event_count"] == 1
    assert ev1["false_events_by_activity"] == {"2": 1}

    # With min_consecutive_fog_windows=2: isolated 1-window FOG runs are filtered cleanly
    ev2, _, _ = evaluate_events(
        gt_df, preds_df, total_recording_hours=0.1, cfg=EventEvalConfig(min_consecutive_fog_windows=2)
    )
    assert ev2["false_event_count"] == 0
    assert ev2["detected_event_count"] == 0


def test_hist_gb_estimator_and_complete_profiling() -> None:
    from fogtrust.models.baseline import ModelConfig, build_estimator
    from fogtrust.models.predict import profile_model_efficiency
    from fogtrust.models.train import FittedFoldModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"f1": rng.normal(size=40), "f2": rng.normal(size=40)})
    X.iloc[0, 0] = np.nan  # hist_gb handles native NaN
    y = np.array([0, 1] * 20)
    est = build_estimator(ModelConfig(name="hist_gb", n_estimators=10, max_depth=3, random_state=42))
    est.fit(X, y)
    fitted = FittedFoldModel(
        estimator=est,
        calibrator=None,
        decision_threshold=0.5,
        confidence_margin=0.05,
        quality_abstention_threshold=55.0,
        train_duration_seconds=0.1,
        feature_names=["f1", "f2"],
    )
    eff = profile_model_efficiency(fitted, X, n_warmup=2, n_repeats=10)
    assert eff["mean_numpy_inference_latency_ms"] is not None
    assert eff["mean_inference_latency_ms"] is not None
    assert eff["model_size_bytes"] > 0
    assert eff["peak_rss_mb"] is not None and eff["peak_rss_mb"] > 0
