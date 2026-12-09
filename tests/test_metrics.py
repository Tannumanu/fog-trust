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
