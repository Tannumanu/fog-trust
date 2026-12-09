"""Leakage-free Leave-One-Subject-Out (LOSO) evaluation engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from fogtrust.features.extract import extract_window_features
from fogtrust.models.baseline import ModelConfig
from fogtrust.models.predict import (
    predict_calibrated_probabilities,
    predict_raw_and_calibrated_probabilities,
    profile_model_efficiency,
)
from fogtrust.models.train import FittedFoldModel, fit_fold_model
from fogtrust.preprocessing.imputation import bounded_short_gap_interpolate
from fogtrust.preprocessing.windowing import WindowDataset, WindowSpec, build_windows
from fogtrust.quality.quality_score import QualityConfig, score_windows
from fogtrust.robustness.strategies import (
    STRATEGY_A_OBSERVED_ONLY,
    STRATEGY_B_SHORT_GAP_INTERP,
    STRATEGY_D_TRUST_GATE,
    StrategySpec,
    apply_strategy_predictions,
)
from fogtrust.robustness.synthetic_dropout import (
    SyntheticDropoutSpec,
    apply_empirical_dropout_replay,
    apply_markov_burst_dropout,
)
from fogtrust.evaluation.classification import compute_window_metrics
from fogtrust.evaluation.coverage_risk import (
    compute_risk_coverage_curve,
    participant_bootstrap_ci,
)
from fogtrust.evaluation.event_metrics import (
    EventEvalConfig,
    evaluate_events,
    extract_ground_truth_episodes,
)


@dataclass
class LOSOExperimentOutput:
    """Complete reproducible result bundle from a single LOSO experiment run."""

    model_name: str
    sensor_config_name: str
    sensor_columns: list[str]
    predictions_by_strategy: dict[str, pd.DataFrame]
    pooled_metrics_by_strategy: dict[str, dict[str, Any]]
    fold_metrics_by_strategy: dict[str, pd.DataFrame]
    event_metrics_by_strategy: dict[str, dict[str, Any]]
    gt_event_eval_by_strategy: dict[str, pd.DataFrame]
    pred_events_by_strategy: dict[str, pd.DataFrame]
    risk_coverage_by_strategy: dict[str, tuple[pd.DataFrame, float]]
    bootstrap_cis_by_strategy: dict[str, dict[str, Any]]
    efficiency_summary: dict[str, Any]
    fold_thresholds: pd.DataFrame
    gt_episodes: pd.DataFrame
    actual_runtime_config: dict[str, Any] = field(default_factory=dict)


def prepare_windows_and_features(
    df_raw: pd.DataFrame,
    sensor_columns: Sequence[str],
    window_spec: WindowSpec,
    quality_cfg: QualityConfig,
    use_short_gap_interp: bool = True,
) -> tuple[WindowDataset, pd.DataFrame, pd.DataFrame]:
    """Apply optional bounded short-gap interpolation, build trial-safe windows, and extract features."""
    raw_miss_mask = df_raw[list(sensor_columns)].isna()
    if use_short_gap_interp:
        df_proc, interp_mask = bounded_short_gap_interpolate(
            df_raw,
            sensor_columns=sensor_columns,
            short_gap_limit_ms=quality_cfg.short_gap_limit_ms,
            expected_hz=window_spec.expected_hz,
        )
    else:
        df_proc = df_raw
        interp_mask = pd.DataFrame(False, index=df_raw.index, columns=list(sensor_columns), dtype=bool)

    wdata = build_windows(
        df_proc,
        sensor_columns=sensor_columns,
        spec=window_spec,
        interpolated_mask_df=interp_mask,
        raw_missing_mask_df=raw_miss_mask,
    )
    quality_df = score_windows(wdata, qcfg=quality_cfg)
    X_df, quality_df = extract_window_features(
        wdata,
        quality_df=quality_df,
        qcfg=quality_cfg,
        include_spectral=True,
        fill_unavailable=None,  # Keep missing channel stats as NaN so fold imputer fits ONLY on train!
    )
    return wdata, X_df, quality_df


def run_loso_experiment(
    df_raw: pd.DataFrame,
    sensor_columns: Sequence[str],
    sensor_config_name: str = "all_4_imus",
    model_cfg: ModelConfig | None = None,
    window_spec: WindowSpec | None = None,
    quality_cfg: QualityConfig | None = None,
    event_cfg: EventEvalConfig | None = None,
    strategies: Sequence[StrategySpec] | None = None,
    enable_calibration: bool = True,
    tune_thresholds: bool = True,
    progress_callback: Callable[[int, int, int], None] | None = None,
    precomputed_interp_bundle: tuple[WindowDataset, pd.DataFrame, pd.DataFrame] | None = None,
    precomputed_no_interp_bundle: tuple[WindowDataset, pd.DataFrame, pd.DataFrame] | None = None,
    test_corruption_spec: SyntheticDropoutSpec | None = None,
    fold_models_cache: dict[int, tuple[FittedFoldModel, FittedFoldModel | None]] | None = None,
) -> LOSOExperimentOutput:
    """Execute strict Leave-One-Subject-Out evaluation with zero subject leakage.

    All preprocessing (imputation, scaling, Platt calibration, probability & quality
    thresholds) are fitted strictly within each training fold.
    """
    mcfg = model_cfg or ModelConfig()
    wspec = window_spec or WindowSpec()
    qcfg = quality_cfg or QualityConfig(minimum_usable_channels=min(6, len(sensor_columns)))
    ecfg = event_cfg or EventEvalConfig()
    strat_list = list(
        strategies
        or (
            STRATEGY_A_OBSERVED_ONLY,
            STRATEGY_B_SHORT_GAP_INTERP,
            STRATEGY_D_TRUST_GATE,
        )
    )

    # Extract ground-truth episodes directly from raw sample labels
    gt_episodes = extract_ground_truth_episodes(
        df_raw,
        expected_hz=wspec.expected_hz,
        unit_scale_to_ms=wspec.unit_scale_to_ms,
    )
    total_hours = len(df_raw) / (wspec.expected_hz * 3600.0)

    # Build windows & features (or reuse precomputed deterministic feature matrix)
    any_interp = any(s.use_short_gap_interpolation for s in strat_list)
    if precomputed_interp_bundle is not None:
        wdata, X_df, quality_df = precomputed_interp_bundle
    else:
        wdata, X_df, quality_df = prepare_windows_and_features(
            df_raw,
            sensor_columns=sensor_columns,
            window_spec=wspec,
            quality_cfg=qcfg,
            use_short_gap_interp=any_interp,
        )

    # Skip redundant no-interp extraction when zero samples were actually interpolated
    need_no_interp = any(not s.use_short_gap_interpolation for s in strat_list)
    actually_interpolated = bool(np.any(wdata.interpolated_mask_tensor))
    if precomputed_no_interp_bundle is not None:
        wdata_no_interp, X_no_interp, q_no_interp = precomputed_no_interp_bundle
    elif need_no_interp and any_interp and actually_interpolated:
        wdata_no_interp, X_no_interp, q_no_interp = prepare_windows_and_features(
            df_raw,
            sensor_columns=sensor_columns,
            window_spec=wspec,
            quality_cfg=qcfg,
            use_short_gap_interp=False,
        )
    else:
        wdata_no_interp, X_no_interp, q_no_interp = wdata, X_df, quality_df

    groups = wdata.metadata["subjectID"].to_numpy(dtype=np.int64)
    y = wdata.y
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(groups)
    n_folds = len(unique_subjects)

    eval_quality_interp = quality_df.copy()
    eval_quality_no_interp = q_no_interp.copy()

    oof_probs_interp = np.full(len(y), np.nan, dtype=np.float64)
    oof_raw_interp = np.full(len(y), np.nan, dtype=np.float64)
    oof_probs_no_interp = np.full(len(y), np.nan, dtype=np.float64)
    oof_raw_no_interp = np.full(len(y), np.nan, dtype=np.float64)
    fold_ids = np.full(len(y), -1, dtype=np.int64)
    fold_decision_thr = np.full(len(y), 0.5, dtype=np.float64)
    fold_quality_thr = np.full(len(y), qcfg.insufficient_score_threshold, dtype=np.float64)
    fold_conf_margin = np.full(len(y), 0.05, dtype=np.float64)

    fold_thresh_rows: list[dict[str, Any]] = []
    fold_corruption_meta: list[dict[str, Any]] = []
    train_durations: list[float] = []
    representative_model: FittedFoldModel | None = None
    representative_X_test: pd.DataFrame | None = None

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_df, y, groups=groups)):
        held_out_subject = int(groups[test_idx[0]])
        if progress_callback is not None:
            progress_callback(fold_idx + 1, n_folds, held_out_subject)

        # Verify strict participant disjointness
        train_subjs = set(groups[train_idx].tolist())
        test_subjs = set(groups[test_idx].tolist())
        assert train_subjs.isdisjoint(test_subjs), "Subject leakage detected across train/test split!"

        # Fit (or reuse cached bit-exact) primary interpolated-window model strictly on clean/natural training subjects
        if fold_models_cache is not None and held_out_subject in fold_models_cache:
            fitted_interp, cached_no_interp = fold_models_cache[held_out_subject]
        else:
            fitted_interp = fit_fold_model(
                X_train=X_df.iloc[train_idx],
                y_train=y[train_idx],
                groups_train=groups[train_idx],
                model_cfg=mcfg,
                quality_scores_train=quality_df["sensor_quality_score"].to_numpy()[train_idx],
                default_quality_threshold=qcfg.insufficient_score_threshold,
                enable_calibration=enable_calibration,
                tune_thresholds=tune_thresholds,
            )
            cached_no_interp = None
            if need_no_interp and any_interp and not X_no_interp.equals(X_df):
                cached_no_interp = fit_fold_model(
                    X_train=X_no_interp.iloc[train_idx],
                    y_train=y[train_idx],
                    groups_train=groups[train_idx],
                    model_cfg=mcfg,
                    quality_scores_train=q_no_interp["sensor_quality_score"].to_numpy()[train_idx],
                    default_quality_threshold=qcfg.insufficient_score_threshold,
                    enable_calibration=enable_calibration,
                    tune_thresholds=tune_thresholds,
                )
            if fold_models_cache is not None:
                fold_models_cache[held_out_subject] = (fitted_interp, cached_no_interp)

        # Optional test-only synthetic corruption applied STRICTLY to held-out participant
        if test_corruption_spec is not None:
            df_test_clean = df_raw[df_raw["subjectID"] == held_out_subject].copy()
            if test_corruption_spec.method == "empirical_replay":
                df_pool = df_raw[df_raw["subjectID"] != held_out_subject]
                df_test_corr, corr_meta = apply_empirical_dropout_replay(
                    df_test_clean,
                    df_pool,
                    seed=int(test_corruption_spec.seed) + fold_idx,
                    scale_burst_len=test_corruption_spec.scale_burst_len,
                )
            elif test_corruption_spec.method == "markov_burst":
                fold_spec = SyntheticDropoutSpec(
                    method="markov_burst",
                    mean_burst_ms=float(test_corruption_spec.mean_burst_ms),
                    target_dropout_rate=float(test_corruption_spec.target_dropout_rate),
                    correlate_ankleL_back=bool(test_corruption_spec.correlate_ankleL_back),
                    ankleL_back_co_drop_prob=float(test_corruption_spec.ankleL_back_co_drop_prob),
                    expected_hz=float(test_corruption_spec.expected_hz),
                    seed=int(test_corruption_spec.seed) + fold_idx,
                )
                df_test_corr, corr_meta = apply_markov_burst_dropout(df_test_clean, spec=fold_spec)
            else:
                raise ValueError(f"Unsupported synthetic test corruption method: {test_corruption_spec.method!r}")

            corr_meta["held_out_subject"] = held_out_subject
            fold_corruption_meta.append(corr_meta)

            w_ti, X_test_i, q_ti = prepare_windows_and_features(
                df_test_corr,
                sensor_columns=sensor_columns,
                window_spec=wspec,
                quality_cfg=qcfg,
                use_short_gap_interp=any_interp,
            )
            assert len(X_test_i) == len(test_idx) and np.array_equal(w_ti.y, y[test_idx]), (
                "Corrupted held-out test windows misaligned with clean LOSO fold indices!"
            )
            for col_q in q_ti.columns:
                eval_quality_interp.iloc[test_idx, eval_quality_interp.columns.get_loc(col_q)] = q_ti[col_q].to_numpy()

            if need_no_interp and any_interp:
                _, X_test_ni, q_tni = prepare_windows_and_features(
                    df_test_corr,
                    sensor_columns=sensor_columns,
                    window_spec=wspec,
                    quality_cfg=qcfg,
                    use_short_gap_interp=False,
                )
                for col_q in q_tni.columns:
                    eval_quality_no_interp.iloc[test_idx, eval_quality_no_interp.columns.get_loc(col_q)] = q_tni[col_q].to_numpy()
            else:
                X_test_ni = X_test_i
        else:
            X_test_i = X_df.iloc[test_idx]
            X_test_ni = X_no_interp.iloc[test_idx]

        raw_i, cal_i = predict_raw_and_calibrated_probabilities(fitted_interp, X_test_i)
        oof_raw_interp[test_idx] = raw_i
        oof_probs_interp[test_idx] = cal_i
        train_durations.append(fitted_interp.train_duration_seconds)

        if representative_model is None and not fitted_interp.is_single_class_train:
            representative_model = fitted_interp
            representative_X_test = X_test_i

        # Use cached/fitted no-interp model if training sets differ, otherwise reuse clean training model on X_test_ni
        if need_no_interp and any_interp and not X_no_interp.equals(X_df):
            fitted_no_interp = (
                cached_no_interp
                if cached_no_interp is not None
                else fit_fold_model(
                    X_train=X_no_interp.iloc[train_idx],
                    y_train=y[train_idx],
                    groups_train=groups[train_idx],
                    model_cfg=mcfg,
                    quality_scores_train=q_no_interp["sensor_quality_score"].to_numpy()[train_idx],
                    default_quality_threshold=qcfg.insufficient_score_threshold,
                    enable_calibration=enable_calibration,
                    tune_thresholds=tune_thresholds,
                )
            )
            raw_ni, cal_ni = predict_raw_and_calibrated_probabilities(fitted_no_interp, X_test_ni)
            oof_raw_no_interp[test_idx] = raw_ni
            oof_probs_no_interp[test_idx] = cal_ni
        elif need_no_interp and test_corruption_spec is not None:
            raw_ni, cal_ni = predict_raw_and_calibrated_probabilities(fitted_interp, X_test_ni)
            oof_raw_no_interp[test_idx] = raw_ni
            oof_probs_no_interp[test_idx] = cal_ni
        else:
            oof_raw_no_interp[test_idx] = oof_raw_interp[test_idx]
            oof_probs_no_interp[test_idx] = oof_probs_interp[test_idx]

        fold_ids[test_idx] = held_out_subject
        fold_decision_thr[test_idx] = fitted_interp.decision_threshold
        fold_quality_thr[test_idx] = fitted_interp.quality_abstention_threshold
        fold_conf_margin[test_idx] = fitted_interp.confidence_margin

        fold_thresh_rows.append(
            {
                "fold_id": fold_idx,
                "held_out_subject": held_out_subject,
                "train_windows": int(len(train_idx)),
                "test_windows": int(len(test_idx)),
                "decision_threshold": fitted_interp.decision_threshold,
                "quality_abstention_threshold": fitted_interp.quality_abstention_threshold,
                "confidence_margin": fitted_interp.confidence_margin,
                "train_duration_seconds": fitted_interp.train_duration_seconds,
            }
        )

    # Profile CPU latency & serialized size on representative trained model
    if representative_model is not None and representative_X_test is not None:
        eff = profile_model_efficiency(
            representative_model,
            representative_X_test,
            sample_window_dataset=wdata,
            quality_cfg=qcfg,
        )
    else:
        eff = {
            "model_size_bytes": 0,
            "model_size_mb": 0.0,
            "mean_inference_latency_ms": None,
            "p95_inference_latency_ms": None,
            "mean_numpy_inference_latency_ms": None,
            "p95_numpy_inference_latency_ms": None,
            "mean_feature_extraction_latency_ms": None,
            "p95_feature_extraction_latency_ms": None,
            "end_to_end_single_window_latency_ms": None,
            "batch_throughput_windows_per_sec": None,
            "peak_rss_mb": None,
        }
    eff["mean_fold_train_seconds"] = round(float(np.mean(train_durations)), 3) if train_durations else 0.0
    eff["total_loso_train_seconds"] = round(float(np.sum(train_durations)), 3)
    if fold_corruption_meta:
        eff["test_only_corruption_applied"] = True
        eff["test_only_corruption_method"] = test_corruption_spec.method if test_corruption_spec else None
        eff["test_only_corruption_folds"] = len(fold_corruption_meta)
        eff["test_only_mean_post_corruption_missing_pct"] = round(
            float(np.mean([m.get("post_corruption_missing_pct", 0.0) for m in fold_corruption_meta])), 3
        )
    else:
        eff["test_only_corruption_applied"] = False

    # Evaluate each strategy across the exact same held-out test universe
    predictions_by_strategy: dict[str, pd.DataFrame] = {}
    pooled_metrics_by_strategy: dict[str, dict[str, Any]] = {}
    fold_metrics_by_strategy: dict[str, pd.DataFrame] = {}
    event_metrics_by_strategy: dict[str, dict[str, Any]] = {}
    gt_event_eval_by_strategy: dict[str, pd.DataFrame] = {}
    pred_events_by_strategy: dict[str, pd.DataFrame] = {}
    risk_coverage_by_strategy: dict[str, tuple[pd.DataFrame, float]] = {}
    bootstrap_cis_by_strategy: dict[str, dict[str, Any]] = {}

    for strat in strat_list:
        probs_vec = oof_probs_interp if strat.use_short_gap_interpolation else oof_probs_no_interp
        raw_probs_vec = oof_raw_interp if strat.use_short_gap_interpolation else oof_raw_no_interp
        q_source = eval_quality_interp if strat.use_short_gap_interpolation else eval_quality_no_interp
        w_source = wdata if (strat.use_short_gap_interpolation or wdata_no_interp is wdata) else wdata_no_interp

        # Apply fold-specific tuned thresholds per window
        strat_parts: list[pd.DataFrame] = []
        for s_id in unique_subjects:
            mask = groups == s_id
            part_df = apply_strategy_predictions(
                probs=probs_vec[mask],
                quality_df=q_source.iloc[mask],
                strategy=strat,
                decision_threshold=float(fold_decision_thr[mask][0]),
                quality_threshold=float(fold_quality_thr[mask][0]),
                confidence_margin=float(fold_conf_margin[mask][0]),
            )
            part_df.index = w_source.metadata.index[mask]
            strat_parts.append(part_df)

        strat_pred_df = pd.concat(strat_parts).sort_index()

        # Combine with full Section 18 prediction schema
        full_pred_df = pd.concat(
            [
                w_source.metadata[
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
                strat_pred_df,
                q_source[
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
        full_pred_df["raw_uncalibrated_probability"] = raw_probs_vec
        full_pred_df["model_name"] = mcfg.name
        full_pred_df["sensor_config"] = sensor_config_name
        full_pred_df["fold_id"] = fold_ids

        predictions_by_strategy[strat.name] = full_pred_df

        # Pooled out-of-fold classification metrics (including Brier & ECE raw vs calibrated)
        pooled = compute_window_metrics(
            y_true=y,
            y_pred=full_pred_df["y_pred"].to_numpy(dtype=np.int64),
            y_prob=full_pred_df["predicted_probability"].to_numpy(dtype=np.float64),
            is_abstained=full_pred_df["is_abstained"].to_numpy(dtype=bool),
            y_raw_prob=full_pred_df["raw_uncalibrated_probability"].to_numpy(dtype=np.float64),
        )
        pooled["abstained_sensor_dropout_count"] = int(
            (full_pred_df["abstention_reason"] == "SENSOR_DROPOUT").sum()
        )
        pooled["abstained_ambiguous_motion_count"] = int(
            (full_pred_df["abstention_reason"] == "AMBIGUOUS_MOTION").sum()
        )

        # Strategy-specific Risk-Coverage & AURC using per-window fold thresholds & unmasked probs
        rc_df, aurc = compute_risk_coverage_curve(
            y_true=y,
            probs=full_pred_df["unmasked_probability"].to_numpy(dtype=np.float64),
            quality_scores=q_source["sensor_quality_score"].to_numpy(dtype=np.float64),
            quality_states=q_source["sensor_quality_state"].to_numpy(),
            decision_threshold=full_pred_df["decision_threshold"].to_numpy(dtype=np.float64),
            ranking_mode=strat.ranking_mode,
            quality_gate_reject_mask=full_pred_df["dropout_abstained"].to_numpy(dtype=bool),
            raw_missing_fraction=q_source["raw_missing_fraction"].to_numpy(dtype=np.float64),
        )
        pooled["aurc"] = aurc
        risk_coverage_by_strategy[strat.name] = (rc_df, aurc)
        pooled_metrics_by_strategy[strat.name] = pooled

        # Per-subject metrics + per-subject event summary
        fold_rows: list[dict[str, Any]] = []
        for s_id in unique_subjects:
            s_mask = full_pred_df["subjectID"] == s_id
            s_df = full_pred_df[s_mask]
            s_win_metrics = compute_window_metrics(
                y_true=s_df["y_fog"].to_numpy(dtype=np.int64),
                y_pred=s_df["y_pred"].to_numpy(dtype=np.int64),
                y_prob=s_df["predicted_probability"].to_numpy(dtype=np.float64),
                is_abstained=s_df["is_abstained"].to_numpy(dtype=bool),
                y_raw_prob=s_df["raw_uncalibrated_probability"].to_numpy(dtype=np.float64),
            )
            s_gt_eps = gt_episodes[gt_episodes["subjectID"] == s_id]
            s_hours = float((df_raw["subjectID"] == s_id).sum()) / (wspec.expected_hz * 3600.0)
            s_ev_sum, _, _ = evaluate_events(s_gt_eps, s_df, total_recording_hours=s_hours, cfg=ecfg)
            fold_rows.append(
                {
                    "subjectID": int(s_id),
                    "strategy_name": strat.name,
                    **{k: v for k, v in s_win_metrics.items() if k != "note"},
                    "gt_episodes": s_ev_sum["total_gt_episodes"],
                    "detected_episodes": s_ev_sum["detected_event_count"],
                    "missed_model_error": s_ev_sum["missed_model_error_count"],
                    "uncertain_sensor_loss": s_ev_sum["uncertain_sensor_loss_count"],
                    "false_episodes": s_ev_sum["false_event_count"],
                    "event_recall": s_ev_sum["event_recall"],
                    "false_alerts_per_total_hour": s_ev_sum["false_alerts_per_total_hour"],
                    "note": s_win_metrics["note"],
                }
            )

        fold_df = pd.DataFrame.from_records(fold_rows)
        fold_metrics_by_strategy[strat.name] = fold_df

        # Overall pooled event evaluation
        ev_sum, gt_eval_df, pred_ev_df = evaluate_events(
            gt_episodes, full_pred_df, total_recording_hours=total_hours, cfg=ecfg
        )
        event_metrics_by_strategy[strat.name] = ev_sum
        gt_event_eval_by_strategy[strat.name] = gt_eval_df
        pred_events_by_strategy[strat.name] = pred_ev_df

        # Participant-level 95% bootstrap CIs
        bootstrap_cis_by_strategy[strat.name] = {
            "f1": participant_bootstrap_ci(fold_df, "f1", seed=mcfg.random_state),
            "pr_auc": participant_bootstrap_ci(fold_df, "pr_auc", seed=mcfg.random_state),
            "balanced_accuracy": participant_bootstrap_ci(
                fold_df, "balanced_accuracy", seed=mcfg.random_state
            ),
            "specificity": participant_bootstrap_ci(fold_df, "specificity", seed=mcfg.random_state),
            "coverage_percent": participant_bootstrap_ci(
                fold_df, "coverage_percent", seed=mcfg.random_state
            ),
            "event_recall": participant_bootstrap_ci(fold_df, "event_recall", seed=mcfg.random_state),
        }

    actual_cfg: dict[str, Any] = {
        "model": asdict(mcfg),
        "windowing": asdict(wspec),
        "quality": asdict(qcfg),
        "event_evaluation": asdict(ecfg),
        "enable_calibration": bool(enable_calibration),
        "tune_thresholds": bool(tune_thresholds),
        "strategies": [s.name for s in strat_list],
        "test_corruption": asdict(test_corruption_spec) if test_corruption_spec is not None else None,
    }

    return LOSOExperimentOutput(
        model_name=mcfg.name,
        sensor_config_name=sensor_config_name,
        sensor_columns=list(sensor_columns),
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
        actual_runtime_config=actual_cfg,
    )
