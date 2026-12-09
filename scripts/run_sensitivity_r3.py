"""EXP-R3 Runner: Sensitivity sweeps, activity FP breakdown, and post-hoc clinical correlation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fogtrust.data.loader import load_clinical_data, load_sensor_data
from fogtrust.data.schema import ACTIVITY_LABELS, get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.evaluation.event_metrics import (
    EventEvalConfig,
    evaluate_events,
    extract_ground_truth_episodes,
)
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.reporting.export import export_experiment_bundle
from fogtrust.utils.config import load_config
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed


def main() -> None:
    cfg = load_config("configs/default.yaml")
    exp_cfg = load_config("configs/experiments.yaml")["experiments"]["exp_r3_sensitivity"]
    ds_cfg = cfg["dataset"]
    w_cfg = cfg["windowing"]
    q_cfg = cfg["quality"]
    m_cfg = cfg["model"]
    ev_cfg = cfg["event_evaluation"]
    rep_cfg = cfg["reporting"]

    seed = int(m_cfg["random_state"])
    set_global_seed(seed)

    df_raw, schema_res = load_sensor_data(ds_cfg["sensor_csv"])
    assert schema_res.is_valid, schema_res.errors
    dataset_sha = compute_sha256(ds_cfg["sensor_csv"])
    sensor_cols = get_sensor_columns_for_positions(df_raw.columns)
    unit_scale = 1000.0 if ds_cfg.get("timestamp_unit", "seconds") == "seconds" else 1.0
    total_hours = len(df_raw) / (float(ds_cfg["expected_sampling_hz"]) * 3600.0)
    out_root = Path(rep_cfg["results_dir"]) / "runs"

    rf_cfg = ModelConfig(
        name="random_forest",
        random_state=seed,
        n_estimators=int(m_cfg["n_estimators"]),
        max_depth=m_cfg.get("max_depth"),
        min_samples_leaf=int(m_cfg.get("min_samples_leaf", 2)),
        class_weight=m_cfg.get("class_weight"),
        calibration_method=str(m_cfg.get("calibration_method", "sigmoid")),
        inner_cv_splits=int(m_cfg.get("inner_cv_splits", 5)),
        n_jobs=int(m_cfg.get("n_jobs", -1)),
    )
    qcfg = QualityConfig(
        minimum_usable_channels=min(int(q_cfg["minimum_usable_channels"]), len(sensor_cols)),
        short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"]),
    )
    ecfg_default = EventEvalConfig(
        merge_gap_seconds=float(ev_cfg["merge_gap_seconds"]),
        min_episode_seconds=float(ev_cfg["min_episode_seconds"]),
        max_uncertain_bridge_ms=float(ev_cfg["max_uncertain_bridge_ms"]),
        overlap_threshold=float(ev_cfg["overlap_threshold"]),
        min_consecutive_fog_windows=int(ev_cfg.get("min_consecutive_fog_windows", 1)),
    )

    # 1. Window FoG-fraction threshold sensitivity [0.10, 0.25, 0.50]
    sens_rows: list[dict[str, Any]] = []
    for fthr in exp_cfg["fog_fraction_thresholds"]:
        tag = f"fog_thr_{int(round(float(fthr) * 100)):03d}"
        default_thr = float(w_cfg["fog_fraction_threshold"])
        run_id = (
            "stage1_random_forest_all_4_imus"
            if abs(float(fthr) - default_thr) < 1e-6
            else f"exp_r3_{tag}_rf"
        )
        run_dir = out_root / run_id
        if not (run_dir / "metrics_summary.csv").exists():
            print(f"=== Running fog_fraction_threshold={fthr} ({run_id}) ===", flush=True)
            wspec = WindowSpec(
                window_seconds=float(w_cfg["window_seconds"]),
                stride_seconds=float(w_cfg["stride_seconds"]),
                expected_hz=float(ds_cfg["expected_sampling_hz"]),
                fog_fraction_threshold=float(fthr),
                unit_scale_to_ms=unit_scale,
            )
            exp = run_loso_experiment(
                df_raw=df_raw,
                sensor_columns=sensor_cols,
                sensor_config_name=f"all_4_imus_{tag}",
                model_cfg=rf_cfg,
                window_spec=wspec,
                quality_cfg=qcfg,
                event_cfg=ecfg_default,
            )
            export_experiment_bundle(
                exp=exp,
                output_dir=out_root,
                experiment_config=cfg,
                dataset_sha256=dataset_sha,
                seed=seed,
                run_id=run_id,
            )
        ms = pd.read_csv(run_dir / "metrics_summary.csv")
        ms["fog_fraction_threshold"] = float(fthr)
        sens_rows.extend(ms.to_dict(orient="records"))

    pd.DataFrame.from_records(sens_rows).to_csv(
        Path(rep_cfg["results_dir"]) / "exp_r3_fog_threshold_sensitivity.csv", index=False
    )

    # 2. Event overlap & persistence hysteresis + Activity FP + Post-hoc Clinical Correlation
    gt_episodes = extract_ground_truth_episodes(
        df_raw,
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        unit_scale_to_ms=unit_scale,
    )
    analysis: dict[str, Any] = {"event_sensitivity": [], "activity_fp_breakdown": {}, "clinical_correlations": {}}

    rf_dir = out_root / "stage1_random_forest_all_4_imus"
    if (rf_dir / "window_predictions.csv").exists():
        wdf = pd.read_csv(rf_dir / "window_predictions.csv")
        for sname, sgrp in wdf.groupby("handling_strategy"):
            for ov_thr in exp_cfg["overlap_thresholds"]:
                for min_k in exp_cfg["min_consecutive_fog_windows"]:
                    ev_s, _, _ = evaluate_events(
                        gt_episodes,
                        sgrp,
                        total_recording_hours=total_hours,
                        cfg=EventEvalConfig(
                            merge_gap_seconds=float(ev_cfg["merge_gap_seconds"]),
                            min_episode_seconds=float(ev_cfg["min_episode_seconds"]),
                            max_uncertain_bridge_ms=float(ev_cfg["max_uncertain_bridge_ms"]),
                            overlap_threshold=float(ov_thr),
                            min_consecutive_fog_windows=int(min_k),
                        ),
                    )
                    analysis["event_sensitivity"].append(
                        {
                            "strategy_name": str(sname),
                            "overlap_threshold": float(ov_thr),
                            "min_consecutive_fog_windows": int(min_k),
                            "event_recall": ev_s["event_recall"],
                            "event_precision": ev_s["event_precision"],
                            "false_event_count": ev_s["false_event_count"],
                            "false_alerts_per_total_hour": ev_s["false_alerts_per_total_hour"],
                            "median_detection_delay_ms": ev_s["median_detection_delay_ms"],
                        }
                    )

            # Activity-level window & event FP breakdown at default settings
            ev_def, _, _ = evaluate_events(
                gt_episodes, sgrp, total_recording_hours=total_hours, cfg=ecfg_default
            )
            cov_neg = sgrp[(~sgrp["is_abstained"]) & (sgrp["y_fog"] == 0)]
            win_fp_by_act: dict[str, dict[str, Any]] = {}
            for act_val, agrp in cov_neg.groupby("dominant_activity"):
                aid = int(act_val)
                fp_cnt = int((agrp["y_pred"] == 1).sum())
                win_fp_by_act[ACTIVITY_LABELS.get(aid, f"Activity_{aid}")] = {
                    "negative_covered_windows": int(len(agrp)),
                    "window_fp": fp_cnt,
                    "window_fp_rate": round(fp_cnt / max(1, len(agrp)), 4),
                    "false_events": int(ev_def.get("false_events_by_activity", {}).get(str(aid), 0)),
                }
            analysis["activity_fp_breakdown"][str(sname)] = win_fp_by_act

    # 3. Post-hoc clinical stratification on fold_metrics.csv
    clin_df, clin_res = load_clinical_data(ds_cfg["clinical_csv"])
    if clin_res.is_valid and (rf_dir / "fold_metrics.csv").exists():
        f_rf = pd.read_csv(rf_dir / "fold_metrics.csv")
        d_fold = f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"].merge(clin_df, on="subjectID")
        clin_vars = ["age", "disease_duration", "h_y", "updrs_iii", "fog_q", "moca", "fes-i", "pdq8"]
        for metric_col in ("f1", "specificity", "coverage_percent", "event_recall"):
            corrs: dict[str, dict[str, Any]] = {}
            for cvar in clin_vars:
                sub = d_fold[[metric_col, cvar]].dropna()
                if len(sub) >= 5 and np.std(sub[cvar]) > 0 and np.std(sub[metric_col]) > 0:
                    rho, pval = spearmanr(sub[cvar], sub[metric_col])
                    corrs[cvar] = {
                        "n": int(len(sub)),
                        "spearman_rho": round(float(rho), 4),
                        "p_value": round(float(pval), 4),
                    }
            analysis["clinical_correlations"][metric_col] = corrs

    with (Path(rep_cfg["results_dir"]) / "exp_r3_event_activity_clinical_analysis.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(analysis, f, indent=2)
    print("[OK] EXP-R3 sensitivity, activity FP, and clinical analysis saved.")


if __name__ == "__main__":
    main()
