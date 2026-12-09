"""Stage 2 Upgrade 3: Hierarchical Sensor-Subset Routing (Strategy C).

Trains independent specialist classifiers for audit-justified IMU configurations
strictly inside each LOSO training fold, and dynamically routes each test window
to the richest tier whose required IMU positions satisfy signal availability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from fogtrust.data.schema import get_sensor_columns_for_positions
from fogtrust.evaluation.classification import compute_window_metrics
from fogtrust.evaluation.coverage_risk import (
    compute_risk_coverage_curve,
    participant_bootstrap_ci,
)
from fogtrust.evaluation.cross_validation import (
    LOSOExperimentOutput,
    prepare_windows_and_features,
)
from fogtrust.evaluation.event_metrics import (
    EventEvalConfig,
    evaluate_events,
    extract_ground_truth_episodes,
)
from fogtrust.models.baseline import ModelConfig
from fogtrust.models.predict import predict_calibrated_probabilities, profile_model_efficiency
from fogtrust.models.train import FittedFoldModel, fit_fold_model
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.robustness.strategies import (
    PRED_ABSTAIN_AMBIGUOUS,
    PRED_ABSTAIN_DROPOUT,
    PRED_FOG,
    PRED_NO_FOG,
    REASON_AMBIGUOUS_MOTION,
    REASON_NONE,
    REASON_SENSOR_DROPOUT,
)


@dataclass(frozen=True)
class SensorTier:
    """Definition of one sensor-subset fallback tier ordered by richness."""

    name: str
    positions: tuple[str, ...]
    priority: int


DEFAULT_AUDIT_TIERS: tuple[SensorTier, ...] = (
    SensorTier("all_4_imus", ("ankleL", "ankleR", "back", "wrist"), 1),
    SensorTier("ankles_and_back", ("ankleL", "ankleR", "back"), 2),
    SensorTier("dual_ankle", ("ankleL", "ankleR"), 3),
    SensorTier("ankleL_only", ("ankleL",), 4),
    SensorTier("ankleR_only", ("ankleR",), 5),
    SensorTier("back_only", ("back",), 6),
    SensorTier("wrist_only", ("wrist",), 7),
)


def _tier_feature_columns(all_feature_cols: Sequence[str], positions: Sequence[str]) -> list[str]:
    """Select deterministic feature columns belonging strictly to `positions` + global counts."""
    pos_prefixes = tuple(f"{p}_" for p in positions)
    win_prefixes = tuple(f"win_node_{p}_available" for p in positions)
    selected = []
    for col in all_feature_cols:
        if col.startswith(pos_prefixes) or col in win_prefixes:
            selected.append(col)
    # Include missingness summary scalars relevant to selected channels
    return selected


def run_hierarchical_routing_loso(
    df_raw: pd.DataFrame,
    model_cfg: ModelConfig | None = None,
    window_spec: WindowSpec | None = None,
    quality_cfg: QualityConfig | None = None,
    event_cfg: EventEvalConfig | None = None,
    tiers: Sequence[SensorTier] = DEFAULT_AUDIT_TIERS,
    enable_confidence_gate_combo: bool = True,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> LOSOExperimentOutput:
    """Evaluate Strategy C (Hierarchical Fallback) and Strategy C+D (Fallback + Trust Gate)."""
    mcfg = model_cfg or ModelConfig()
    wspec = window_spec or WindowSpec()
    all_cols = get_sensor_columns_for_positions(df_raw.columns)
    qcfg = quality_cfg or QualityConfig(minimum_usable_channels=min(6, len(all_cols)))
    ecfg = event_cfg or EventEvalConfig()

    gt_episodes = extract_ground_truth_episodes(
        df_raw,
        expected_hz=wspec.expected_hz,
        unit_scale_to_ms=wspec.unit_scale_to_ms,
    )
    total_hours = len(df_raw) / (wspec.expected_hz * 3600.0)

    wdata, X_full, quality_df = prepare_windows_and_features(
        df_raw,
        sensor_columns=all_cols,
        window_spec=wspec,
        quality_cfg=qcfg,
        use_short_gap_interp=True,
    )

    # Precompute feature slices & node availability masks per tier
    tier_cols_map: dict[str, list[str]] = {
        t.name: _tier_feature_columns(X_full.columns, t.positions) for t in tiers
    }
    tier_avail_masks: dict[str, np.ndarray] = {}
    for t in tiers:
        req_cols = [f"node_{p}_available" for p in t.positions if f"node_{p}_available" in quality_df.columns]
        if len(req_cols) == len(t.positions):
            tier_avail_masks[t.name] = quality_df[req_cols].all(axis=1).to_numpy(dtype=bool)
        else:
            tier_avail_masks[t.name] = np.zeros(len(X_full), dtype=bool)

    groups = wdata.metadata["subjectID"].to_numpy(dtype=np.int64)
    y = wdata.y
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(groups)
    n_folds = len(unique_subjects)

    n_win = len(y)
    routed_probs = np.full(n_win, np.nan, dtype=np.float64)
    routed_tier = np.full(n_win, "NONE_AVAILABLE", dtype=object)
    routed_dec_thr = np.full(n_win, 0.5, dtype=np.float64)
    routed_conf_margin = np.full(n_win, 0.05, dtype=np.float64)
    fold_ids = np.full(n_win, -1, dtype=np.int64)

    fold_thresh_rows: list[dict[str, Any]] = []
    train_durations: list[float] = []
    rep_model: FittedFoldModel | None = None
    rep_X_test: pd.DataFrame | None = None

    sorted_tiers = sorted(tiers, key=lambda t: t.priority)

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_full, y, groups=groups)):
        held_out_subject = int(groups[test_idx[0]])
        if progress_callback is not None:
            progress_callback(fold_idx + 1, n_folds, held_out_subject)

        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), "Subject leakage!"
        fold_ids[test_idx] = held_out_subject

        # Train one specialist per tier strictly on training subjects
        tier_models: dict[str, FittedFoldModel] = {}
        fold_train_sec = 0.0
        for tier in sorted_tiers:
            t_cols = tier_cols_map[tier.name]
            if not t_cols:
                continue
            fitted_t = fit_fold_model(
                X_train=X_full.iloc[train_idx][t_cols],
                y_train=y[train_idx],
                groups_train=groups[train_idx],
                model_cfg=mcfg,
                enable_calibration=True,
                tune_thresholds=True,
            )
            tier_models[tier.name] = fitted_t
            fold_train_sec += fitted_t.train_duration_seconds
            if rep_model is None and tier.name == sorted_tiers[0].name and not fitted_t.is_single_class_train:
                rep_model = fitted_t
                rep_X_test = X_full.iloc[test_idx][t_cols]

        train_durations.append(fold_train_sec)

        # Dynamically route each held-out window to the richest satisfied tier
        assigned = np.zeros(len(test_idx), dtype=bool)
        for tier in sorted_tiers:
            if tier.name not in tier_models:
                continue
            eligible_local = (~assigned) & tier_avail_masks[tier.name][test_idx]
            if not np.any(eligible_local):
                continue
            global_indices = test_idx[eligible_local]
            fm = tier_models[tier.name]
            probs_t = predict_calibrated_probabilities(fm, X_full.iloc[global_indices][tier_cols_map[tier.name]])
            routed_probs[global_indices] = probs_t
            routed_tier[global_indices] = tier.name
            routed_dec_thr[global_indices] = fm.decision_threshold
            routed_conf_margin[global_indices] = fm.confidence_margin
            assigned[eligible_local] = True

        fold_thresh_rows.append(
            {
                "fold_id": fold_idx,
                "held_out_subject": held_out_subject,
                "train_windows": int(len(train_idx)),
                "test_windows": int(len(test_idx)),
                "train_duration_seconds": round(fold_train_sec, 3),
                "routed_tiers_counts": pd.Series(routed_tier[test_idx]).value_counts().to_dict(),
            }
        )

    eff = (
        profile_model_efficiency(rep_model, rep_X_test)
        if (rep_model is not None and rep_X_test is not None)
        else {"model_size_bytes": 0, "model_size_mb": 0.0, "mean_inference_latency_ms": None, "p95_inference_latency_ms": None}
    )
    eff["mean_fold_train_seconds"] = round(float(np.mean(train_durations)), 3) if train_durations else 0.0

    # Build Strategy C (Fallback only) and Strategy C+D (Fallback + Confidence Gate)
    strategy_configs = [("strategy_c_hierarchical_fallback", False)]
    if enable_confidence_gate_combo:
        strategy_configs.append(("strategy_cd_fallback_plus_trust_gate", True))

    predictions_by_strategy: dict[str, pd.DataFrame] = {}
    pooled_metrics_by_strategy: dict[str, dict[str, Any]] = {}
    fold_metrics_by_strategy: dict[str, pd.DataFrame] = {}
    event_metrics_by_strategy: dict[str, dict[str, Any]] = {}
    gt_event_eval_by_strategy: dict[str, pd.DataFrame] = {}
    pred_events_by_strategy: dict[str, pd.DataFrame] = {}
    risk_coverage_by_strategy: dict[str, tuple[pd.DataFrame, float]] = {}
    bootstrap_cis_by_strategy: dict[str, dict[str, Any]] = {}

    for sname, use_conf_gate in strategy_configs:
        dropout_mask = routed_tier == "NONE_AVAILABLE"
        if use_conf_gate:
            amb_mask = (~dropout_mask) & (np.abs(routed_probs - routed_dec_thr) < routed_conf_margin)
        else:
            amb_mask = np.zeros(n_win, dtype=bool)

        trusted = (~dropout_mask) & (~amb_mask)
        pos_mask = trusted & (routed_probs >= routed_dec_thr)
        neg_mask = trusted & (routed_probs < routed_dec_thr)

        labels = np.empty(n_win, dtype=object)
        reasons = np.full(n_win, REASON_NONE, dtype=object)
        y_pred = np.full(n_win, -1, dtype=np.int64)
        out_probs = routed_probs.copy()

        labels[pos_mask] = PRED_FOG
        y_pred[pos_mask] = 1
        labels[neg_mask] = PRED_NO_FOG
        y_pred[neg_mask] = 0
        labels[dropout_mask] = PRED_ABSTAIN_DROPOUT
        reasons[dropout_mask] = REASON_SENSOR_DROPOUT
        out_probs[dropout_mask] = np.nan
        labels[amb_mask] = PRED_ABSTAIN_AMBIGUOUS
        reasons[amb_mask] = REASON_AMBIGUOUS_MOTION

        full_pred_df = pd.concat(
            [
                wdata.metadata[
                    [
                        "window_id",
                        "subjectID",
                        "sessionID",
                        "taskID",
                        "window_start_timestamp",
                        "window_end_timestamp",
                        "window_start_ms",
                        "window_end_ms",
                        "fog_fraction",
                        "y_fog",
                        "dominant_severity",
                        "dominant_activity",
                    ]
                ],
                quality_df[
                    [
                        "sensor_quality_score",
                        "sensor_quality_state",
                        "raw_missing_fraction",
                        "missing_fraction",
                        "interpolated_fraction",
                        "longest_gap_ms",
                        "usable_channel_count",
                        "available_imu_count",
                    ]
                ],
            ],
            axis=1,
        )
        full_pred_df["predicted_label"] = labels
        full_pred_df["y_pred"] = y_pred
        full_pred_df["predicted_probability"] = out_probs
        full_pred_df["abstention_reason"] = reasons
        full_pred_df["is_abstained"] = ~trusted
        full_pred_df["handling_strategy"] = sname
        full_pred_df["fallback_tier_used"] = routed_tier
        full_pred_df["model_name"] = mcfg.name
        full_pred_df["sensor_config"] = "hierarchical_4_imu_tiers"
        full_pred_df["fold_id"] = fold_ids

        predictions_by_strategy[sname] = full_pred_df

        pooled = compute_window_metrics(y_true=y, y_pred=y_pred, y_prob=out_probs, is_abstained=(~trusted))
        pooled["abstained_sensor_dropout_count"] = int(np.sum(dropout_mask))
        pooled["abstained_ambiguous_motion_count"] = int(np.sum(amb_mask))
        pooled["fallback_tier_distribution"] = pd.Series(routed_tier).value_counts().to_dict()

        rc_df, aurc = compute_risk_coverage_curve(
            y_true=y,
            probs=routed_probs,
            quality_scores=quality_df["sensor_quality_score"].to_numpy(dtype=np.float64),
            quality_states=quality_df["sensor_quality_state"].to_numpy(),
            decision_threshold=float(np.median(routed_dec_thr)),
        )
        pooled["aurc"] = aurc
        risk_coverage_by_strategy[sname] = (rc_df, aurc)
        pooled_metrics_by_strategy[sname] = pooled

        fold_rows = []
        for s_id in unique_subjects:
            s_df = full_pred_df[full_pred_df["subjectID"] == s_id]
            s_wm = compute_window_metrics(
                y_true=s_df["y_fog"].to_numpy(dtype=np.int64),
                y_pred=s_df["y_pred"].to_numpy(dtype=np.int64),
                y_prob=s_df["predicted_probability"].to_numpy(dtype=np.float64),
                is_abstained=s_df["is_abstained"].to_numpy(dtype=bool),
            )
            s_gt = gt_episodes[gt_episodes["subjectID"] == s_id]
            s_hr = float((df_raw["subjectID"] == s_id).sum()) / (wspec.expected_hz * 3600.0)
            s_ev, _, _ = evaluate_events(s_gt, s_df, total_recording_hours=s_hr, cfg=ecfg)
            fold_rows.append(
                {
                    "subjectID": int(s_id),
                    "strategy_name": sname,
                    **{k: v for k, v in s_wm.items() if k != "note"},
                    "gt_episodes": s_ev["total_gt_episodes"],
                    "detected_episodes": s_ev["detected_event_count"],
                    "missed_model_error": s_ev["missed_model_error_count"],
                    "uncertain_sensor_loss": s_ev["uncertain_sensor_loss_count"],
                    "false_episodes": s_ev["false_event_count"],
                    "event_recall": s_ev["event_recall"],
                    "false_alerts_per_total_hour": s_ev["false_alerts_per_total_hour"],
                    "note": s_wm["note"],
                }
            )
        fold_df = pd.DataFrame.from_records(fold_rows)
        fold_metrics_by_strategy[sname] = fold_df

        ev_sum, gt_eval_df, pred_ev_df = evaluate_events(
            gt_episodes, full_pred_df, total_recording_hours=total_hours, cfg=ecfg
        )
        event_metrics_by_strategy[sname] = ev_sum
        gt_event_eval_by_strategy[sname] = gt_eval_df
        pred_events_by_strategy[sname] = pred_ev_df

        bootstrap_cis_by_strategy[sname] = {
            "f1": participant_bootstrap_ci(fold_df, "f1", seed=mcfg.random_state),
            "pr_auc": participant_bootstrap_ci(fold_df, "pr_auc", seed=mcfg.random_state),
            "balanced_accuracy": participant_bootstrap_ci(fold_df, "balanced_accuracy", seed=mcfg.random_state),
            "specificity": participant_bootstrap_ci(fold_df, "specificity", seed=mcfg.random_state),
            "coverage_percent": participant_bootstrap_ci(fold_df, "coverage_percent", seed=mcfg.random_state),
            "event_recall": participant_bootstrap_ci(fold_df, "event_recall", seed=mcfg.random_state),
        }

    return LOSOExperimentOutput(
        model_name=mcfg.name,
        sensor_config_name="hierarchical_4_imu_tiers",
        sensor_columns=all_cols,
        predictions_by_strategy=predictions_by_strategy,
        pooled_metrics_by_strategy=pooled_metrics_by_strategy,
        fold_metrics_by_strategy=fold_metrics_by_strategy,
        event_metrics_by_strategy=event_metrics_by_strategy,
        gt_event_eval_by_strategy=gt_event_eval_by_strategy,
        pred_events_by_strategy=pred_events_by_strategy,
        risk_coverage_by_strategy=risk_coverage_by_strategy,
        bootstrap_cis_by_strategy=bootstrap_cis_by_strategy,
        efficiency_summary=eff,
        fold_thresholds=pd.DataFrame.from_records(fold_thresh_rows),
        gt_episodes=gt_episodes,
    )
