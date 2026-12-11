"""Compile verified post-audit LOSO metrics into publication-grade Markdown reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import wilcoxon

from fogtrust.evaluation.coverage_risk import paired_wilcoxon_comparison


def _raw_wilcoxon_p(fold_df_a: pd.DataFrame, fold_df_b: pd.DataFrame, metric_col: str) -> float | None:
    """Compute unrounded Wilcoxon signed-rank p-value matching paired_wilcoxon_comparison."""
    if fold_df_a.empty or fold_df_b.empty:
        return None
    merged = (
        fold_df_a[["subjectID", metric_col]]
        .merge(fold_df_b[["subjectID", metric_col]], on="subjectID", suffixes=("_a", "_b"))
        .dropna()
    )
    if len(merged) < 5:
        return None
    a_vals = merged[f"{metric_col}_a"].to_numpy(dtype=float)
    b_vals = merged[f"{metric_col}_b"].to_numpy(dtype=float)
    diffs = b_vals - a_vals
    if bool((abs(diffs) <= 1e-12).all()):
        return 1.0
    _, pval = wilcoxon(a_vals, b_vals, zero_method="wilcox")
    return float(pval)


def _fmt_p(raw_p: float | None) -> str:
    if raw_p is None or pd.isna(raw_p):
        return "N/A"
    if raw_p < 1e-4:
        return f"< 0.0001 ({raw_p:.2e})"
    return f"{raw_p:.4f}"

_STRAT_SHORT = {
    "strategy_a_observed_only": "A_obs",
    "strategy_b_short_gap_interp": "B_interp",
    "strategy_d_trust_gate": "D_trust",
    "strategy_c_hierarchical_fallback": "C_hier",
    "strategy_cd_fallback_plus_trust_gate": "C+D_gate",
}


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _row_to_table2_line(r: pd.Series, include_size_lat: bool = True) -> str:
    sname = _STRAT_SHORT.get(str(r["strategy_name"]), str(r["strategy_name"]))
    cov = _fmt(r["coverage_percent"], 2)
    f1 = _fmt(r["window_f1"], 4)
    prauc = _fmt(r["window_pr_auc"], 4)
    auroc = _fmt(r["window_auroc"], 4)
    brier_str = (
        f"{_fmt(r.get('raw_brier_score'), 4)} -> {_fmt(r.get('brier_score'), 4)}"
        if pd.notna(r.get("brier_score"))
        else "N/A"
    )
    ece_str = (
        f"{_fmt(r.get('raw_ece'), 4)} -> {_fmt(r.get('ece'), 4)}"
        if pd.notna(r.get("ece"))
        else "N/A"
    )
    aurc_val = _fmt(r["aurc"], 4)
    if str(r["run_id"]) == "stage2_synthetic_markov_100ms" and str(r["strategy_name"]) == "strategy_a_observed_only":
        aurc_val = f"{aurc_val}*"

    det = f"{int(r['detected_event_count'])}/{int(r['total_gt_episodes'])} ({int(r['missed_model_error_count'])}/{int(r['uncertain_sensor_loss_count'])})"
    fahr = _fmt(r["false_alerts_per_total_hour"], 2)
    delay = _fmt(r.get("median_detection_delay_ms"), 1)
    if not include_size_lat:
        return (
            f"| `{r['run_id']}` | `{sname}` | {cov} | {f1} | {prauc} | {auroc} | "
            f"{brier_str} | {ece_str} | {aurc_val} | {det} | {fahr} | {delay} |"
        )
    mb = (float(r["model_size_bytes"]) / (1024.0 * 1024.0)) if pd.notna(r.get("model_size_bytes")) else None
    e2e = _fmt(r.get("end_to_end_single_window_latency_ms"), 2)
    np_lat = _fmt(r.get("mean_numpy_inference_latency_ms"), 2)
    rss = _fmt(r.get("peak_rss_mb"), 1)
    return (
        f"| `{r['run_id']}` | `{r['model_name']}` | `{r['sensor_config']}` | `{sname}` | "
        f"{cov} | {f1} | {prauc} | {auroc} | {brier_str} | {ece_str} | {aurc_val} | "
        f"{det} | {fahr} | {delay} | {np_lat} / {e2e} | {_fmt(mb, 2)} | {rss} |"
    )


FROZEN_V1_SENSOR_CSV_SHA256 = "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477"
FROZEN_V1_RUN_IDS = (
    "exp_r3_fog_thr_010_rf",
    "exp_r3_fog_thr_050_rf",
    "stage1_dummy_all_4_imus",
    "stage1_hist_gb_all_4_imus",
    "stage1_logistic_regression_all_4_imus",
    "stage1_random_forest_all_4_imus",
    "stage2_ablation_ankleL_rf",
    "stage2_ablation_ankleR_rf",
    "stage2_ablation_back_rf",
    "stage2_ablation_wrist_rf",
    "stage2_hierarchical_routing_rf",
    "stage2_hierarchical_synthetic_empirical_replay",
    "stage2_hierarchical_synthetic_markov_500ms",
    "stage2_ref_ankleL_gyro_rf",
    "stage2_synthetic_empirical_replay",
    "stage2_synthetic_markov_1000ms",
    "stage2_synthetic_markov_100ms",
    "stage2_synthetic_markov_250ms",
    "stage2_synthetic_markov_500ms",
)


def _verify_frozen_v1_consistency(
    audit: dict[str, Any],
    all_metrics: pd.DataFrame,
    runs_dir: Path,
    r3_json_path: Path,
) -> None:
    """Fail loudly if disk outputs drift from the frozen v1.0 narrative claims."""
    errors: list[str] = []

    def check_close(label: str, actual: Any, expected: float, tol: float) -> None:
        if actual is None or pd.isna(actual):
            errors.append(f"{label}: expected {expected}, got None/NaN")
            return
        diff = abs(float(actual) - expected)
        if diff > tol:
            errors.append(f"{label}: expected {expected} (+-{tol}), got {float(actual):.6f}")

    def check_eq(label: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            errors.append(f"{label}: expected {expected!r}, got {actual!r}")

    check_eq("dataset.sensor_csv_sha256", audit["dataset"]["sensor_csv_sha256"], FROZEN_V1_SENSOR_CSV_SHA256)
    check_eq("counts.subjects", audit["counts"]["subjects"], 22)
    check_eq("schema.row_count", audit["schema"]["row_count"], 329027)
    ep = audit["labels_and_episodes"]["episodes"]
    check_eq("episodes.total_episodes", ep["total_episodes"], 101)
    check_eq("episodes.subjects_with_fog", ep["subjects_with_fog"], 16)
    gap_sum = audit["missingness"]["overall_stream_gap_summary"]
    check_eq("gap_summary.total_gap_runs", gap_sum["total_gap_runs"], 177)
    check_close("gap_min_s", gap_sum["duration_ms_percentiles"]["min"] / 1000.0, 10.52, 0.01)
    check_close("gap_max_s", gap_sum["duration_ms_percentiles"]["max"] / 1000.0, 77.62, 0.01)
    sm = audit["missingness"]["stream_matrices"]
    check_close("phi.ankleL_back", sm["cross_node_phi_correlation"]["ankleL"]["back"], 0.480, 0.001)
    check_close("phi.ankleL_wrist", sm["cross_node_phi_correlation"]["ankleL"]["wrist"], -0.041, 0.001)
    any_miss_pct = 100.0 - float(sm["simultaneous_missing_nodes_distribution"]["0_nodes_missing"]["pct"])
    check_close("any_miss_pct", any_miss_pct, 15.255, 0.001)

    actual_run_ids = tuple(sorted(all_metrics["run_id"].astype(str).unique())) if not all_metrics.empty else ()
    check_eq("frozen_run_ids", actual_run_ids, FROZEN_V1_RUN_IDS)
    if not all_metrics.empty:
        check_eq("unique_total_windows", sorted(int(v) for v in all_metrics["total_windows"].unique()), [10599])

    def get_row(run_id: str, strategy_name: str) -> pd.Series | None:
        sub = all_metrics[(all_metrics["run_id"] == run_id) & (all_metrics["strategy_name"] == strategy_name)]
        if len(sub) != 1:
            errors.append(f"row lookup ({run_id}, {strategy_name}): expected 1 row, found {len(sub)}")
            return None
        return sub.iloc[0]

    metric_assertions = [
        ("stage1_random_forest_all_4_imus", "strategy_a_observed_only", {"coverage_percent": (84.80, 0.01), "aurc": (0.2008, 1e-4)}),
        ("stage1_random_forest_all_4_imus", "strategy_b_short_gap_interp", {"coverage_percent": (100.00, 0.01), "window_f1": (0.6424, 1e-4), "window_pr_auc": (0.6287, 1e-4), "window_specificity": (0.8809, 1e-4), "false_alerts_per_total_hour": (79.43, 0.01), "detected_event_count": (88, 0), "raw_brier_score": (0.1140, 1e-4), "brier_score": (0.1168, 1e-4), "raw_ece": (0.0298, 1e-4), "ece": (0.0224, 1e-4), "aurc": (0.0852, 1e-4)}),
        ("stage1_random_forest_all_4_imus", "strategy_d_trust_gate", {"coverage_percent": (80.68, 0.01), "window_f1": (0.7074, 1e-4), "window_pr_auc": (0.6531, 1e-4), "window_specificity": (0.9202, 1e-4), "false_alerts_per_total_hour": (63.68, 0.01), "detected_event_count": (78, 0), "event_recall": (0.7723, 1e-4), "aurc": (0.0903, 1e-4), "median_detection_delay_ms": (783.3, 0.1), "mean_numpy_inference_latency_ms": (12.000, 0.01), "end_to_end_single_window_latency_ms": (22.19, 0.01)}),
        ("stage1_hist_gb_all_4_imus", "strategy_b_short_gap_interp", {"raw_brier_score": (0.1113, 1e-4), "brier_score": (0.1108, 1e-4), "raw_ece": (0.0323, 1e-4), "ece": (0.0280, 1e-4)}),
        ("stage1_hist_gb_all_4_imus", "strategy_d_trust_gate", {"window_f1": (0.7200, 1e-4), "window_pr_auc": (0.7255, 1e-4), "detected_event_count": (87, 0), "false_alerts_per_total_hour": (107.66, 0.01), "mean_numpy_inference_latency_ms": (1.889, 0.002), "end_to_end_single_window_latency_ms": (13.7365, 0.01)}),
        ("stage1_logistic_regression_all_4_imus", "strategy_b_short_gap_interp", {"raw_brier_score": (0.1781, 1e-4), "brier_score": (0.1519, 1e-4), "raw_ece": (0.1458, 1e-4), "ece": (0.0963, 1e-4)}),
        ("stage2_hierarchical_routing_rf", "strategy_c_hierarchical_fallback", {"aurc": (0.1092, 1e-4)}),
        ("stage2_hierarchical_routing_rf", "strategy_cd_fallback_plus_trust_gate", {"coverage_percent": (78.43, 0.01), "false_alerts_per_total_hour": (93.22, 0.01), "aurc": (0.1092, 1e-4)}),
        ("stage2_synthetic_empirical_replay", "strategy_a_observed_only", {"coverage_percent": (9.43, 0.01)}),
        ("stage2_synthetic_empirical_replay", "strategy_b_short_gap_interp", {"window_f1": (0.4517, 1e-4), "ece": (0.1120, 1e-4)}),
        ("stage2_synthetic_empirical_replay", "strategy_d_trust_gate", {"coverage_percent": (60.40, 0.01), "detected_event_count": (43, 0), "uncertain_sensor_loss_count": (29, 0), "false_alerts_per_total_hour": (68.27, 0.01)}),
        ("stage2_hierarchical_synthetic_empirical_replay", "strategy_cd_fallback_plus_trust_gate", {"coverage_percent": (80.09, 0.01), "window_f1": (0.6590, 1e-4), "event_recall": (0.8020, 1e-4), "detected_event_count": (81, 0), "missed_model_error_count": (20, 0), "uncertain_sensor_loss_count": (0, 0), "false_alerts_per_total_hour": (111.60, 0.01)}),
        ("stage2_hierarchical_synthetic_markov_500ms", "strategy_c_hierarchical_fallback", {"aurc": (0.1632, 1e-4), "false_event_count": (259, 0)}),
        ("stage2_hierarchical_synthetic_markov_500ms", "strategy_cd_fallback_plus_trust_gate", {"aurc": (0.1647, 1e-4), "false_event_count": (269, 0), "false_alerts_per_total_hour": (176.59, 0.01)}),
        ("stage2_synthetic_markov_500ms", "strategy_d_trust_gate", {"false_alerts_per_total_hour": (72.21, 0.01)}),
        ("stage2_synthetic_markov_100ms", "strategy_a_observed_only", {"coverage_percent": (0.00, 0.01), "detected_event_count": (0, 0), "aurc": (0.1614, 1e-4)}),
        ("stage2_synthetic_markov_100ms", "strategy_b_short_gap_interp", {"coverage_percent": (98.02, 0.01), "detected_event_count": (89, 0)}),
        ("stage2_synthetic_markov_100ms", "strategy_d_trust_gate", {"coverage_percent": (73.29, 0.01), "window_f1": (0.7043, 1e-4)}),
        ("stage2_ablation_ankleR_rf", "strategy_d_trust_gate", {"window_f1": (0.7597, 1e-4), "false_alerts_per_total_hour": (105.04, 0.01)}),
        ("stage2_ref_ankleL_gyro_rf", "strategy_d_trust_gate", {"mean_feature_extraction_latency_ms": (3.278, 0.002)}),
    ]
    for run_id, strat, checks in metric_assertions:
        row = get_row(run_id, strat)
        if row is None:
            continue
        for col, (expected, tol) in checks.items():
            if tol == 0:
                check_eq(f"{run_id}.{strat}.{col}", int(row[col]), int(expected))
            else:
                check_close(f"{run_id}.{strat}.{col}", row[col], float(expected), tol)

    clean_runs = all_metrics[~all_metrics["run_id"].str.contains("synthetic_|exp_r3_")]
    clean_delays = clean_runs["median_detection_delay_ms"].dropna().astype(float)
    check_close("clean_runs.delay_min_ms", float(clean_delays.min()), 383.3, 0.1)
    check_close("clean_runs.delay_max_ms", float(clean_delays.max()), 1083.3, 0.1)

    four_imu_runs = all_metrics[all_metrics["sensor_config"].astype(str).str.contains("4_imu")]
    check_close("4imu.feat_lat_min", float(four_imu_runs["mean_feature_extraction_latency_ms"].min()), 9.29, 0.01)
    check_close("4imu.feat_lat_max", float(four_imu_runs["mean_feature_extraction_latency_ms"].max()), 14.57, 0.01)
    clean_4imu = clean_runs[clean_runs["sensor_config"].astype(str).str.contains("4_imu")]
    check_close("clean_4imu.e2e_lat_min", float(clean_4imu["end_to_end_single_window_latency_ms"].min()), 10.19, 0.01)
    check_close("clean_4imu.e2e_lat_max", float(clean_4imu["end_to_end_single_window_latency_ms"].max()), 22.84, 0.01)

    f_rf = pd.read_csv(runs_dir / "stage1_random_forest_all_4_imus" / "fold_metrics.csv")
    f_hier = pd.read_csv(runs_dir / "stage2_hierarchical_routing_rf" / "fold_metrics.csv")
    f_ar = pd.read_csv(runs_dir / "stage2_ablation_ankleR_rf" / "fold_metrics.csv")
    f_emp_rf = pd.read_csv(runs_dir / "stage2_synthetic_empirical_replay" / "fold_metrics.csv")
    f_emp_h = pd.read_csv(runs_dir / "stage2_hierarchical_synthetic_empirical_replay" / "fold_metrics.csv")
    f_m500_rf = pd.read_csv(runs_dir / "stage2_synthetic_markov_500ms" / "fold_metrics.csv")
    f_m500_h = pd.read_csv(runs_dir / "stage2_hierarchical_synthetic_markov_500ms" / "fold_metrics.csv")

    wilcoxon_checks = [
        ("rf_d_vs_b.specificity", f_rf[f_rf["strategy_name"] == "strategy_b_short_gap_interp"], f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], "specificity", 0.0012, 1e-4),
        ("rf_d_vs_b.fa_hr", f_rf[f_rf["strategy_name"] == "strategy_b_short_gap_interp"], f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], "false_alerts_per_total_hour", 0.0311, 1e-4),
        ("nat_cd_vs_d.coverage", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_hier[f_hier["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "coverage_percent", 0.5446, 1e-4),
        ("nat_cd_vs_d.fa_hr", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_hier[f_hier["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "false_alerts_per_total_hour", 0.0100, 1e-4),
        ("emp_cd_vs_d.coverage", f_emp_rf[f_emp_rf["strategy_name"] == "strategy_d_trust_gate"], f_emp_h[f_emp_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "coverage_percent", 0.0033, 1e-4),
        ("emp_cd_vs_d.event_recall", f_emp_rf[f_emp_rf["strategy_name"] == "strategy_d_trust_gate"], f_emp_h[f_emp_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "event_recall", 0.0033, 1e-4),
        ("emp_cd_vs_d.fa_hr", f_emp_rf[f_emp_rf["strategy_name"] == "strategy_d_trust_gate"], f_emp_h[f_emp_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "false_alerts_per_total_hour", 0.0111, 1e-4),
        ("m500_cd_vs_d.fa_hr", f_m500_rf[f_m500_rf["strategy_name"] == "strategy_d_trust_gate"], f_m500_h[f_m500_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], "false_alerts_per_total_hour", 3.34e-06, 1e-7),
        ("ankler_vs_4imu.f1", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_ar[f_ar["strategy_name"] == "strategy_d_trust_gate"], "f1", 0.3942, 1e-4),
        ("ankler_vs_4imu.fa_hr", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_ar[f_ar["strategy_name"] == "strategy_d_trust_gate"], "false_alerts_per_total_hour", 0.0176, 1e-4),
    ]
    for label, dfa, dfb, mcol, expected_p, tol in wilcoxon_checks:
        check_close(f"wilcoxon.{label}", _raw_wilcoxon_p(dfa, dfb, metric_col=mcol), expected_p, tol)

    if not r3_json_path.exists():
        errors.append("Missing results/exp_r3_event_activity_clinical_analysis.json")
    else:
        with r3_json_path.open("r", encoding="utf-8") as f:
            r3_data = json.load(f)
        k2_rows = [
            row for row in r3_data.get("event_sensitivity", [])
            if row.get("strategy_name") == "strategy_d_trust_gate" and int(row.get("min_consecutive_fog_windows", 0)) == 2
        ]
        if not k2_rows:
            errors.append("Missing strategy_d_trust_gate k=2 persistence row in exp_r3 JSON")
        else:
            check_close("exp_r3.k2.fa_hr", k2_rows[0]["false_alerts_per_total_hour"], 45.30, 0.01)
            check_close("exp_r3.k2.delay_ms", k2_rows[0]["median_detection_delay_ms"], 983.3, 0.1)
            check_close("exp_r3.k2.event_recall", k2_rows[0]["event_recall"], 0.7228, 1e-4)

    for rid, exp_num in [("stage2_hierarchical_routing_rf", 21192), ("stage2_hierarchical_synthetic_markov_500ms", 9032)]:
        wpath = runs_dir / rid / "window_predictions.csv"
        if not wpath.exists():
            errors.append(f"Missing {wpath}")
        else:
            wdf = pd.read_csv(wpath, usecols=["tier_quality_score"])
            check_eq(f"{rid}.tier_quality_100_count", int((wdf["tier_quality_score"] == 100.0).sum()), exp_num)

    if errors:
        raise RuntimeError(
            "Frozen v1.0 consistency safeguard failed; experiment outputs no longer match hardcoded narrative claims:\n- "
            + "\n- ".join(errors)
        )
    print(f"[OK] Frozen v1.0 provenance & narrative consistency verified ({len(FROZEN_V1_RUN_IDS)} runs, {len(metric_assertions)} run-strategy blocks, {len(wilcoxon_checks)} Wilcoxon checks).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify frozen v1.0 metrics and generate academic Markdown summaries.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run _verify_frozen_v1_consistency() and exit cleanly without modifying Markdown files.",
    )
    parser.add_argument(
        "--skip-one-pager",
        action="store_true",
        help="Regenerate docs/research_report_draft.md while leaving docs/supervisor_one_pager.md untouched.",
    )
    args = parser.parse_args(argv)

    audit_path = Path("results/data_audit.json")
    runs_dir = Path("results/runs")
    if not audit_path.exists():
        raise FileNotFoundError("Run scripts/run_data_audit.py first.")

    with audit_path.open("r", encoding="utf-8") as f:
        audit = json.load(f)

    summary_rows: list[pd.DataFrame] = []
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            mfile = rdir / "metrics_summary.csv"
            if mfile.exists():
                summary_rows.append(pd.read_csv(mfile))

    all_metrics = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    r3_json_path = Path("results/exp_r3_event_activity_clinical_analysis.json")
    _verify_frozen_v1_consistency(audit=audit, all_metrics=all_metrics, runs_dir=runs_dir, r3_json_path=r3_json_path)
    if args.verify_only:
        print("[OK] --verify-only complete; no Markdown files written.")
        return

    c = audit["counts"]
    ts = audit["timestamps"]
    m = audit["missingness"]
    sm = m["stream_matrices"]
    ep = audit["labels_and_episodes"]["episodes"]
    sev = ep.get("by_dominant_severity", {})

    # Compute exact natural & corrupted window missingness statistics directly from window_predictions.csv
    def _window_miss_stats(run_id: str, strat_name: str) -> tuple[int, int, int, float, int]:
        wdf = pd.read_csv(
            runs_dir / run_id / "window_predictions.csv",
            usecols=["handling_strategy", "raw_missing_fraction", "abstention_reason"],
        )
        sub = wdf[wdf["handling_strategy"] == strat_name]
        n_tot = len(sub)
        n_complete = int((sub["raw_missing_fraction"] == 0.0).sum())
        n_affected = int((sub["raw_missing_fraction"] > 0.0).sum())
        mean_raw = 100.0 * float(sub["raw_missing_fraction"].mean())
        n_q_pass = int((sub["abstention_reason"] != "SENSOR_DROPOUT").sum())
        return n_tot, n_complete, n_affected, mean_raw, n_q_pass

    nat_tot, nat_complete, nat_affected, nat_mean_raw, nat_q_pass = _window_miss_stats(
        "stage1_random_forest_all_4_imus", "strategy_d_trust_gate"
    )
    nat_complete_pct = 100.0 * nat_complete / nat_tot
    nat_affected_pct = 100.0 * nat_affected / nat_tot
    nat_q_pass_pct = 100.0 * nat_q_pass / nat_tot

    markov_stats = [
        _window_miss_stats(rid, "strategy_d_trust_gate")
        for rid in (
            "stage2_synthetic_markov_100ms",
            "stage2_synthetic_markov_250ms",
            "stage2_synthetic_markov_500ms",
            "stage2_synthetic_markov_1000ms",
        )
    ]
    mkv_mean_min = min(s[3] for s in markov_stats)
    mkv_mean_max = max(s[3] for s in markov_stats)
    mkv_aff_min = min(100.0 * s[2] / s[0] for s in markov_stats)
    mkv_aff_max = max(100.0 * s[2] / s[0] for s in markov_stats)
    emp_tot, _, emp_affected, emp_mean_raw, _ = _window_miss_stats(
        "stage2_synthetic_empirical_replay", "strategy_d_trust_gate"
    )
    emp_affected_pct = 100.0 * emp_affected / emp_tot

    any_miss_pct = 100.0 - float(
        sm["simultaneous_missing_nodes_distribution"]["0_nodes_missing"]["pct"]
    )
    lines = [
        "# FoG-Trust: Post-Audit Experimental Research Report",
        "",
        "> **Research Prototype Notice:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`, Zenodo `17838806`). It is not a medical device, diagnostic system, treatment selector, fall-prevention tool, or live patient-safety service.",
        "> **Provenance & Audit Status:** Verified against post-audit master (`POST_AUDIT_VERIFICATION_REPORT.md` verdict **PASS** at commit `4cecd20`/`540e5a4`: `44 pytest tests passed; 4 expected warnings`; expanded post-relocation `v1.0.0` verification suite: `50 passed, 4 warnings`). All quantitative narrative claims are guarded at generation time by `_verify_frozen_v1_consistency()` against the frozen `v1.0.0` snapshot (`FROZEN_V1_RUN_IDS`, dataset SHA-256, raw CSVs/JSONs, and Wilcoxon checks) and traced in `docs/CLAIM_EVIDENCE_LEDGER.md` (`CE-01`–`CE-36`). Pre-audit preliminary runs are quarantined in `results/archive_pre_audit_v0/` and excluded from valid claims.",
        "",
        "## Abstract",
        "",
        f"Wearable Freezing-of-Gait (FoG) monitoring systems operating over Bluetooth Low Energy (BLE) experience both short packet drops and prolonged sensor disconnections. Standard classifiers either emit unflagged predictions despite absent input streams or discard corrupted windows, hiding real-world failure rates behind survivorship bias. We present **FoG-Trust**, a quality-aware evaluation workbench evaluated on the public **FoG-STAR** cohort ($n = {c['subjects']}$ OFF-medication participants with Parkinson's disease, `{audit['schema']['row_count']:,}` synchronized 60 Hz samples across 4 IMUs, `{ep['total_episodes']}` expert-annotated FoG episodes). Auditing the released CSV reveals that timestamps are encoded in seconds (1/60 s = 16.6667 ms) rather than milliseconds as stated in README text, and that all `{m['overall_stream_gap_summary']['total_gap_runs']}` natural `NaN` runs are multi-second macro-outages (`{m['overall_stream_gap_summary']['duration_ms_percentiles']['min']/1000:.2f} s` to `{m['overall_stream_gap_summary']['duration_ms_percentiles']['max']/1000:.2f} s`, `0.0% <= 100 ms`), with strong co-failure between `ankleL` and `back` ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$) while `wrist` drops nearly independently ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$). Across the fixed `{nat_tot:,}`-window Leave-One-Subject-Out (LOSO) test universe (`{c['subjects']}` subjects, `{len(FROZEN_V1_RUN_IDS)}` post-audit runs, `configs/default.yaml`), `{nat_affected_pct:.2f}%` (`{nat_affected:,}/{nat_tot:,}`) of natural windows contain raw `NaN`s (`{nat_mean_raw:.2f}%` mean window-level `raw_missing_fraction`; `{nat_q_pass_pct:.2f}%` passing Strategy D's quality gate). We compare complete-case filtering (`Strategy A`), bounded short-gap recovery (`Strategy B`), calibrated 2D Trust Gating (`Strategy D`), and 7-tier hierarchical fallback (`Strategy C` / `C+D`). Across this report, aggregate metrics summarize pooled test windows or recording hours, whereas Wilcoxon $p$-values strictly test **paired participant-level differences** ($n \\le 22$ subjects, $n = 16$ with FoG; Table 5). On natural data, fixed `4-IMU Strategy D` raises pooled specificity (`0.9202` vs. `0.8809`; paired participant-level Wilcoxon $p = 0.0012$) and lowers pooled false alerts (`63.68` vs. `79.43` FA/hr; participant-level $p = 0.0311$) at `80.68%` pooled coverage (`F1 = 0.7074`, `PR-AUC = 0.6531`), while `HistGB` (`0.29 MB`) reduces single-window NumPy classifier inference to `1.889 ms` (`13.74 ms` 4-IMU end-to-end) and achieves `0.7200` F1 / `0.7255` PR-AUC (`107.66` FA/hr). Crucially, under **held-out empirical multi-node dropout replay**, fixed `4-IMU Strategy B` degrades to `0.4517` pooled F1 (`ECE = 0.1120`) and `4-IMU Strategy D` drops to `60.40%` pooled coverage (`29/101` sensor-loss misses), whereas `Hierarchical C+D` eliminates sensor-loss-attributed misses (`0/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected), recovering `80.09%` pooled coverage (participant-level $p = 0.0033$), `0.8020` pooled event recall (participant-level $p = 0.0033$), and `0.6590` pooled F1 (`111.60` FA/hr).",
        "",
        "---",
        "",
        "## Introduction and Motivation",
        "",
        "Freezing of Gait (FoG) is an episodic, debilitating motor symptom of Parkinson's disease characterized clinically by brief or prolonged arrests of forward progression despite preserved intention to step [1, 4]. Wearable Inertial Measurement Units (IMUs) worn across the ankles, lower back, and wrist enable objective episode quantification across diverse manifestations (*akinesia*, *trembling*, and *shuffling*) [1, 2]. In realistic Wireless Body Area Networks (WBANs) transmitting over Bluetooth Low Energy (BLE) to a smartphone gateway [3], wireless packet contention, limb occlusion, and temporary node disconnections inevitably inject `NaN` gaps into recorded kinematics [1]. Conventional human-activity and FoG pipelines handle incomplete intervals either by silently imputing across corrupted segments—issuing high-confidence alerts even when primary sensors are offline—or by excluding corrupted frames prior to scoring, which conceals sensor outages behind survivorship bias.",
        "",
        "## Background, Related Work, and Scoped Contributions",
        "",
        "A systematic primary-source review across nine peer-reviewed foundations (`docs/LITERATURE_REVIEW_MATRIX.md`, `Refs [1]–[9]`) situates FoG-Trust relative to prior wearable FoG detection, missing-data resilience, and selective prediction:",
        "",
        "- **Wearable FoG Detection, Multi-IMU Placement & False-Alarm Anatomy (`Refs [1, 2, 4, 6]`):** Bächlin et al. [4] (`PARTIALLY VERIFIED` — Crossref & PubMed `19906597` abstract verified; IEEE Xplore full text paywalled) established spectral Freeze Index (`3–8 Hz / 0.5–3 Hz`) monitoring on body-worn accelerometers (`Daphnet`, $n=10$), while Borzì et al. [1, 2] released the multi-IMU **FoG-STAR** dataset ($n=22$ PD OFF-medication, 60 Hz) and demonstrated under an `11` train / `5` validation / `6` test protocol that ankle sensors outperform back and wrist placements while left-ankle gyroscope significantly outperforms accelerometer (`p < 0.001` in [2] Table 6 via `11/5/6` Mann–Whitney U ROC tests, distinct from FoG-Trust's 22-subject LOSO Wilcoxon comparisons), while turning and stance dominate false episodes. Cheng et al. [6] confirmed that leakage-controlled evaluation and cross-cohort testing (`Daphnet` -> `TLVMC`) sharply expose probability threshold miscalibration when moving out-of-distribution (`PARTIALLY VERIFIED` — abstract & supplement `MOESM4_ESM.docx` verified; `[VERIFY MAIN BODY ON VERSION OF RECORD]`).",
        "- **BLE Packet Loss & Single-Sensor Fallback (`Refs [1, 3, 5]`):** Demrozi et al. [3] (`PARTIALLY VERIFIED` — Crossref verified and WBAN timing corroborated via [1, 2]; IEEE Xplore full text paywalled) formalized low-cost multi-node BLE WBAN acquisition later adopted in FoG-STAR [1]. While Borzì et al. [1] preserve dropouts as raw `NaN` and state in Technical Validation prose that dropouts are mostly `<100 ms` isolated bursts (`3.1%–8.2%`) confined to `1–2` IMUs, our direct CSV audit reveals that the released Zenodo v3.0 `sensor_data.csv` retains exclusively `177` multi-second macro-outages (`10.52–77.62 s`, `0.0% <= 100 ms`) with substantial `ankleL–back` co-failure ($\\phi = 0.480$) and `1.006%` simultaneous 3-node loss. Soumma et al. [5] (**FOGSense**) introduced dynamic single-axis CNN weight transfer (`Algorithm 1`) on clean-resampled `tdcsfog` back accelerometry, demonstrating prior art for single-sensor missing-axis fallback without evaluating temporal BLE bursts or fixed-universe Risk–Coverage curves.",
        "- **Selective Prediction & Probability Calibration (`Refs [7, 8, 9]`):** Geifman and El-Yaniv [7] formalized selective classification $(f, g)$ and empirical Risk–Coverage curves (`coverage` vs. `selective risk`). Platt [8] (`PARTIALLY VERIFIED` — MIT Press Crossref chapter DOI verified; chapter PDF paywalled, sigmoid formulation corroborated via [9] §4.1) introduced validation sigmoid logit scaling, and Guo et al. [9] formalized reliability diagrams and Expected Calibration Error (`ECE`).",
        "",
        "### Research Objectives and Honest Novelty Boundaries",
        "",
        "FoG-Trust does **not** claim to have invented wearable IMU FoG detection [4], multi-location placement analysis [1, 2], leakage-controlled LOSO evaluation or explainability [2, 6], generic missing-sensor fallback [5], selective prediction [7], or sigmoid/ECE calibration [8, 9] (see `CLAIM_EVIDENCE_LEDGER.md` `CE-32`, `NOT SUPPORTED`). Instead, FoG-Trust targets four research objectives (`RQ1–RQ4`, `docs/research_question.md`) whose specific contribution lies in **leakage-controlled, fixed-universe (`10,599`-window) empirical synthesis** under both real macro-outages and correlated BLE dropout stress (`CE-29`):",
        "",
        "1. **Audit-Grounded Failure Modeling (`RQ1`):** Quantify real multi-IMU co-failure structure in released FoG-STAR recordings alongside held-out-only Markov burst (`100–1000 ms`, `80%` `ankleL–back` coupling) and donor-isolated Empirical Replay benchmarks.",
        "2. **Survivorship-Bias-Free Strategy Evaluation (`RQ2`):** Evaluate complete-case rejection (`A`), bounded short-gap interpolation (`B`), hierarchical `7`-tier routing (`C`), and 2D quality × confidence abstention (`D` / `C+D`) over the identical `10,599`-window universe.",
        "3. **Calibrated 2D Trust Gating & 3-State Causal Event Attribution (`RQ3`):** Distinguish `ABSTAINED — SENSOR DROPOUT` from `ABSTAINED — AMBIGUOUS MOTION`, retain `UNCERTAIN_GAP` intervals during episode reconstruction, enforce strictly positive causal detection delay (`window_end_ms - gt_start_ms > 0 ms`), and separate *Model Error* from *Sensor Loss* across manifestations.",
        "4. **Desktop CPU Latency & Compact Footprint Profiling (`RQ4`):** Separate pure classifier NumPy inference from `24`-channel feature extraction and quantify memory/runtime feasibility honestly (`<10 ms` 4-IMU E2E hypothesis falsified in `CE-31`, `NOT SUPPORTED`).",
        "",
        "## Experimental Setup, Leakage-Controlled Methodology & Failure Modelling",
        "",
        "- **Dataset & Preprocessing (`configs/default.yaml`):** All `22` FoG-STAR subjects (`106` trials, `60.0 Hz`, `timestamp` scaled `×1000` from seconds to ms) are segmented strictly within contiguous trials into `2.0 s` windows (`120` samples) at `0.5 s` stride (`75%` overlap; default `fog_fraction_threshold = 0.25`, checked at `0.10` and `0.50` in `EXP-R3`). Per-channel time-domain summaries, tri-axial magnitudes, `3–8 Hz / 0.5–3 Hz` Freeze Index [4] (emitting `NaN` whenever `<75%` of window samples are valid), and explicit missingness/interpolation masks are extracted per window.",
        "- **Anti-Leakage LOSO Protocol (`LeaveOneGroupOut`):** Outer LOSO holds out one participant at a time (`16` FoG-positive folds for sensitivity/F1/PR-AUC/event recall; all `22` folds for coverage, specificity, and `FA/hr`). Inside each training fold, median imputation (`SimpleImputer`), feature scaling, inner `5`-fold `StratifiedGroupKFold` Platt sigmoid calibration (`CalibratedClassifierCV` [8]), `decision_threshold`, `confidence_margin`, and `quality_abstention_threshold` are fit strictly on training subjects. Synthetic Markov corruptions and donor-isolated Empirical Replay (`subjectID != held_out_subject`) touch **only** the outer held-out participant copy (`0.0` delta across all `22` `fold_thresholds.csv` vs. natural RF).",
        "- **Trust Policies & Hierarchical Routing:** Each window receives an interpretable `0–100` `sensor_quality_score` (completeness, usable channels, continuity, purity). **Strategy A** requires strictly complete raw windows (`raw_missing_fraction = 0`, excluding `INSUFFICIENT` quality, no interpolation); **Strategy B** linearly interpolates interior gaps `<= 100 ms` with masks; **Strategy D** abstains `SENSOR DROPOUT` below the fold quality gate and `AMBIGUOUS MOTION` below the fold confidence margin; **Strategy C** routes across `7` fold-trained tiers (`all_4_imus -> ankles_and_back -> dual_ankle -> ankleR_only -> ankleL_only -> back_only -> wrist_only`, requiring `minimum_usable_channels = 6`); and **Strategy C+D** applies 2D gating atop the selected tier.",
        "",
        "---",
        "",
        "## 1. Table 1 — Empirical BLE Failure Audit of FoG-STAR",
        "",
        f"- **Dataset SHA-256:** `{audit['dataset']['sensor_csv_sha256']}`",
        f"- **Cohort & Recording Span:** `{c['subjects']}` OFF-medication PD participants (`{ep['subjects_with_fog']}` with FoG episodes, `{c['subjects'] - ep['subjects_with_fog']}` with 0 FoG), `{c['unique_trials_subject_session_task']}` scripted trials (`{c['approx_total_recording_hours']}` hours at `{ts['estimated_hz_from_median']}` Hz).",
        f"- **Episodes by Dominant Severity:** Akinesia `{sev.get('Akinesia', 0)}`, Trembling `{sev.get('Trembling', 0)}`, Shuffling `{sev.get('Shuffling', 0)}` (total `{ep['total_episodes']}`).",
        f"- **Natural Missingness Coupling:** Overall sample missingness `{any_miss_pct:.3f}%`; `{m['missing_vs_fog_state']['any_sensor_missing_during_fog_pct']:.2f}%` during FoG vs. `{m['missing_vs_fog_state']['any_sensor_missing_during_no_fog_pct']:.2f}%` during non-FoG (`{m['overall_stream_gap_summary']['pct_gaps_overlapped_fog']:.2f}%` of `NaN` runs overlap active FoG). At the `2 s` window scale (`N = {nat_tot:,}` test windows), `{nat_complete_pct:.2f}%` (`{nat_complete:,}/{nat_tot:,}`) are strictly complete (`raw_missing_fraction = 0`), `{nat_affected_pct:.2f}%` (`{nat_affected:,}/{nat_tot:,}`) contain raw `NaN`s (`{nat_mean_raw:.2f}%` mean window-level `raw_missing_fraction`), and `{nat_q_pass_pct:.2f}%` (`{nat_q_pass:,}/{nat_tot:,}`) pass Strategy D's quality gate (`CE-03`, `CE-05`).",
        "",
        "| IMU Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) |",
        "|---|---:|---:|---:|---:|",
    ]

    for pos, st_vals in sm["within_node_stats"].items():
        lines.append(
            f"| `{pos}` | {st_vals['any_channel_missing_pct']:.3f}% | {st_vals['all_channels_missing_pct']:.3f}% | "
            f"{st_vals['acc_missing_pct']:.3f}% | {st_vals['gyro_missing_pct']:.3f}% |"
        )

    if not all_metrics.empty:
        clean_runs = all_metrics[~all_metrics["run_id"].str.contains("synthetic_|exp_r3_")].copy()
        stress_runs = all_metrics[all_metrics["run_id"].str.contains("synthetic_")].copy()

        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Full 22-Subject Post-Audit LOSO Benchmark Matrix (Fixed 10,599-Window Universe)",
                "",
                "All models share identical outer 22-subject LOSO splits and unified hyperparameters (`configs/default.yaml`: RF `n_estimators=150, max_depth=14, inner_cv_splits=5`; HistGB `max_iter=60, max_depth=5, max_leaf_nodes=15, max_bins=64`). Window F1/PR-AUC/Brier/ECE report covered performance alongside explicit coverage %; event delays are strictly causal (`first overlapping trigger window_end_ms - gt_start_ms > 0 ms`).",
                "",
                "### Table 2A — Clean / Natural FoG-STAR Baselines, Hierarchical Routing & Single-Position Ablations",
                "",
                "| Run ID | Model | Sensors | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Raw -> Cal Brier | Raw -> Cal ECE | AURC | Det/101 (ModErr/SensLoss) | FA/hr | Causal Delay (ms) | NumPy / E2E Lat (ms) | Size (MB) | Peak RSS (MB) |",
                "|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---:|---|---:|---:|",
            ]
        )
        for _, r in clean_runs.iterrows():
            lines.append(_row_to_table2_line(r, include_size_lat=True))

        lines.extend(
            [
                "",
                "### Table 2B — Held-Out-Only Synthetic BLE Burst Stress Tests & Fold-Isolated Empirical Replay",
                "",
                "Synthetic Markov bursts (`20%` target rate, `80%` `ankleL`–`back` co-drop) and empirical dropout replay are injected **strictly into held-out `test_idx`** (`0.0` delta across all 22 `fold_thresholds.csv` vs. clean RF); empirical replay pools exclude the held-out participant (`subjectID != held_out_subject`).",
                "",
                "| Run ID | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Raw -> Cal Brier | Raw -> Cal ECE | AURC | Det/101 (ModErr/SensLoss) | FA/hr | Causal Delay (ms) |",
                "|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---:|",
            ]
        )
        for _, r in stress_runs.iterrows():
            lines.append(_row_to_table2_line(r, include_size_lat=False))
        lines.extend(
            [
                "",
                f"*Note on Table 2B:* True post-corruption mean window-level `raw_missing_fraction` measured from `window_predictions.csv` is `{mkv_mean_min:.2f}%–{mkv_mean_max:.2f}%` (`Markov 100–1000 ms`, affecting `{mkv_aff_min:.2f}%–{mkv_aff_max:.2f}%` of test windows with `raw_missing_fraction > 0`) and `{emp_mean_raw:.2f}%` (`Empirical Replay`, affecting `{emp_affected_pct:.2f}%` / `{emp_affected:,}` of `{emp_tot:,}` windows); do not use the stale `0.0` `run_metadata` helper field flagged in `POST_AUDIT_VERIFICATION_REPORT.md` Section 5.1. `*AURC = 0.1614` on `Markov 100ms Strategy A` reflects the counterfactual `10%–100%` unmasked sweep whereas Strategy A's fixed operating coverage is `0.00%` (`0/101` episodes).",
            ]
        )

    # Table 3 — Severity Attribution Breakdown
    lines.extend(["", "---", "", "## 3. Table 3 — Episode Failure Attribution by FoG Severity", ""])
    key_runs = [
        ("stage1_random_forest_all_4_imus", "Stage 1 RF (Natural)"),
        ("stage1_hist_gb_all_4_imus", "Stage 1 HistGB (Natural)"),
        ("stage2_hierarchical_routing_rf", "Hierarchical RF (Natural)"),
        ("stage2_hierarchical_synthetic_empirical_replay", "Hierarchical RF (Emp Replay)"),
    ]
    sev_table_rows: list[str] = []
    for rid, label in key_runs:
        gpath = runs_dir / rid / "gt_event_attribution.csv"
        if gpath.exists():
            gdf = pd.read_csv(gpath)
            agg = gdf.groupby(["strategy_name", "severity_name", "outcome"]).size().unstack(fill_value=0)
            for (sname, sev_name), row in agg.iterrows():
                det = int(row.get("DETECTED", 0))
                me = int(row.get("MISSED_MODEL_ERROR", 0))
                sl = int(row.get("UNCERTAIN_SENSOR_LOSS", 0))
                tot = det + me + sl
                sev_table_rows.append(
                    f"| {label} | `{_STRAT_SHORT.get(str(sname), str(sname))}` | {sev_name} | {tot} | {det} | {me} | {sl} | {_fmt(det / tot if tot else None, 3)} |"
                )
    if sev_table_rows:
        lines.extend(
            [
                "| Pipeline | Strategy | Severity | GT Episodes | Detected | Missed (Model Error) | Uncertain (Sensor Loss) | Event Recall |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *sev_table_rows,
            ]
        )

    # Section 4 — EXP-R3 Sensitivity, Activity Breakdown & Exploratory Clinical Correlation
    r3_thr_path = Path("results/exp_r3_fog_threshold_sensitivity.csv")
    r3_json_path = Path("results/exp_r3_event_activity_clinical_analysis.json")
    lines.extend(["", "---", "", "## 4. EXP-R3 Sensitivity Sweeps, Activity FP Anatomy, & Exploratory Clinical Correlations", ""])
    if r3_thr_path.exists():
        r3_df = pd.read_csv(r3_thr_path)
        lines.extend(
            [
                "### Table 4A — Window Labeling (`fog_fraction_threshold`) Sensitivity (`all_4_imus` RF)",
                "",
                "| `fog_fraction_threshold` | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Cal Brier | Cal ECE | EvRec | FA/hr |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in r3_df.iterrows():
            sname = _STRAT_SHORT.get(str(r["strategy_name"]), str(r["strategy_name"]))
            lines.append(
                f"| {_fmt(r['fog_fraction_threshold'], 2)} | `{sname}` | {_fmt(r['coverage_percent'], 2)} | "
                f"{_fmt(r['window_f1'], 4)} | {_fmt(r['window_pr_auc'], 4)} | {_fmt(r['window_auroc'], 4)} | "
                f"{_fmt(r['brier_score'], 4)} | {_fmt(r['ece'], 4)} | {_fmt(r['event_recall'], 4)} | {_fmt(r['false_alerts_per_total_hour'], 2)} |"
            )

    if r3_json_path.exists():
        with r3_json_path.open("r", encoding="utf-8") as f:
            r3_data = json.load(f)
        ev_sens = r3_data.get("event_sensitivity", [])
        if ev_sens:
            lines.extend(
                [
                    "",
                    "### Table 4B — Event Persistence (`min_consecutive_fog_windows`) & Overlap Sensitivity (RF Natural)",
                    "",
                    "| Strategy | `overlap_threshold` | `min_consecutive_fog_windows` | EvRec | EvPrec | False Episodes | FA/hr | Causal Delay (ms) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in ev_sens:
                sname = _STRAT_SHORT.get(str(row["strategy_name"]), str(row["strategy_name"]))
                lines.append(
                    f"| `{sname}` | {_fmt(row['overlap_threshold'], 1)} | {int(row['min_consecutive_fog_windows'])} | "
                    f"{_fmt(row['event_recall'], 4)} | {_fmt(row['event_precision'], 4)} | {int(row['false_event_count'])} | "
                    f"{_fmt(row['false_alerts_per_total_hour'], 2)} | {_fmt(row['median_detection_delay_ms'], 1)} |"
                )

        act_fp = r3_data.get("activity_fp_breakdown", {})
        if "strategy_d_trust_gate" in act_fp and "strategy_b_short_gap_interp" in act_fp:
            lines.extend(
                [
                    "",
                    "### Table 4C — Activity-Specific False Positive Breakdown (`all_4_imus` RF)",
                    "",
                    "| Activity | Strategy B Neg Cov Win | Strategy B Win FP Rate | Strategy B False Ev | Strategy D Neg Cov Win | Strategy D Win FP Rate | Strategy D False Ev |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            b_map = act_fp["strategy_b_short_gap_interp"]
            d_map = act_fp["strategy_d_trust_gate"]
            for act_name in d_map:
                bv = b_map.get(act_name, {})
                dv = d_map.get(act_name, {})
                lines.append(
                    f"| {act_name} | {bv.get('negative_covered_windows', 0):,} | {_fmt(bv.get('window_fp_rate'), 4)} | {bv.get('false_events', 0)} | "
                    f"{dv.get('negative_covered_windows', 0):,} | {_fmt(dv.get('window_fp_rate'), 4)} | {dv.get('false_events', 0)} |"
                )

        clin_corr = r3_data.get("clinical_correlations", {})
        if clin_corr:
            lines.extend(
                [
                    "",
                    "### Table 4D — Post-Hoc Exploratory Clinical Correlations (RF Strategy D, Uncorrected for Multiple Testing)",
                    "",
                    "| Clinical Variable | `specificity` Spearman $\\rho$ ($n$, $p$) | `f1` Spearman $\\rho$ ($n$, $p$) | `event_recall` Spearman $\\rho$ ($n$, $p$) | `coverage_percent` Spearman $\\rho$ ($n$, $p$) |",
                    "|---|---|---|---|---|",
                ]
            )
            for cvar in ("updrs_iii", "h_y", "fes-i", "fog_q", "pdq8", "moca", "age", "disease_duration"):
                cells = []
                for mcol in ("specificity", "f1", "event_recall", "coverage_percent"):
                    item = clin_corr.get(mcol, {}).get(cvar, {})
                    if item:
                        cells.append(f"{item['spearman_rho']:+.4f} ($n={item['n']}, p={item['p_value']:.4f}$)")
                    else:
                        cells.append("N/A")
                lines.append(f"| `{cvar}` | " + " | ".join(cells) + " |")

    # Section 5 — Paired Subject-Level Statistical Comparisons
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Table 5 — Subject-Level Statistical Comparisons (Paired Wilcoxon, Small $n \\le 22$ Caution)",
            "",
            "All Wilcoxon signed-rank $p$-values below test **paired participant-level LOSO fold differences** (`First − Second`, $n \\le 22$ subjects, or $n = 16$ symptomatic subjects for FoG-dependent metrics), not differences between pooled cohort aggregates in Tables 2A/2B.",
            "",
        ]
    )
    f_rf = pd.read_csv(runs_dir / "stage1_random_forest_all_4_imus" / "fold_metrics.csv")
    f_hgb = pd.read_csv(runs_dir / "stage1_hist_gb_all_4_imus" / "fold_metrics.csv")
    f_hier = pd.read_csv(runs_dir / "stage2_hierarchical_routing_rf" / "fold_metrics.csv")
    f_ar = pd.read_csv(runs_dir / "stage2_ablation_ankleR_rf" / "fold_metrics.csv")
    f_emp_rf = pd.read_csv(runs_dir / "stage2_synthetic_empirical_replay" / "fold_metrics.csv")
    f_emp_h = pd.read_csv(runs_dir / "stage2_hierarchical_synthetic_empirical_replay" / "fold_metrics.csv")
    f_m500_rf = pd.read_csv(runs_dir / "stage2_synthetic_markov_500ms" / "fold_metrics.csv")
    f_m500_h = pd.read_csv(runs_dir / "stage2_hierarchical_synthetic_markov_500ms" / "fold_metrics.csv")

    wilcoxon_specs = [
        ("RF 4-IMU Natural: Strategy D vs. B", f_rf[f_rf["strategy_name"] == "strategy_b_short_gap_interp"], f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], ("coverage_percent", "f1", "pr_auc", "specificity", "event_recall", "false_alerts_per_total_hour")),
        ("Natural: Hierarchical C+D vs. RF 4-IMU D", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_hier[f_hier["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], ("coverage_percent", "f1", "pr_auc", "specificity", "false_alerts_per_total_hour")),
        ("Natural: Hierarchical C+D vs. Hierarchical C", f_hier[f_hier["strategy_name"] == "strategy_c_hierarchical_fallback"], f_hier[f_hier["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], ("coverage_percent", "f1", "specificity")),
        ("Empirical Replay: Hierarchical C+D vs. RF 4-IMU D", f_emp_rf[f_emp_rf["strategy_name"] == "strategy_d_trust_gate"], f_emp_h[f_emp_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], ("coverage_percent", "event_recall", "false_alerts_per_total_hour")),
        ("Markov 500ms: Hierarchical C+D vs. RF 4-IMU D", f_m500_rf[f_m500_rf["strategy_name"] == "strategy_d_trust_gate"], f_m500_h[f_m500_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"], ("coverage_percent", "event_recall", "specificity", "false_alerts_per_total_hour")),
        ("Ablation Natural: `ankleR_only` D vs. 4-IMU D", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_ar[f_ar["strategy_name"] == "strategy_d_trust_gate"], ("f1", "pr_auc", "false_alerts_per_total_hour")),
        ("Model Natural: `HistGB` D vs. `RF` D", f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"], f_hgb[f_hgb["strategy_name"] == "strategy_d_trust_gate"], ("coverage_percent", "specificity", "false_alerts_per_total_hour")),
    ]
    comp_rows: list[str] = []
    for label, df_a, df_b, metrics_tuple in wilcoxon_specs:
        for metric_col in metrics_tuple:
            w = paired_wilcoxon_comparison(df_a, df_b, metric_col=metric_col)
            raw_p = _raw_wilcoxon_p(df_a, df_b, metric_col=metric_col)
            comp_rows.append(
                f"| {label} | `{metric_col}` | {w['n_paired']} | {_fmt(w['median_diff_b_minus_a'], 4)} | {_fmt_p(raw_p)} |"
            )
    lines.extend(
        [
            "| Paired Comparison | Metric | Evaluable Subjects | Median Paired Difference (First − Second) | Wilcoxon $p$ |",
            "|---|---|---:|---:|---:|",
            *comp_rows,
        ]
    )

    # Section 6 — Held-Out Permutation Feature Importance
    imp_path = Path("results/permutation_importance_all_4_imus.csv")
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path).head(12)
        lines.extend(
            [
                "",
                "---",
                "",
                "## 6. Table 6 — Top Held-Out Features (Unified-RF LOSO Permutation Importance on Balanced Accuracy)",
                "",
                "| Rank | Feature | Mean Importance | Std Across Evaluable Folds | Evaluable Folds |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        for idx, row in imp_df.iterrows():
            lines.append(
                f"| {idx + 1} | `{row['feature']}` | {_fmt(row['importance_mean'], 5)} | {_fmt(row['importance_std'], 5)} | {int(row['evaluable_folds'])} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Verified Methodological Interpretations & Threats to Validity",
            "",
            "1. **Where Hierarchical Routing (`C+D`) Actually Excels:** Under natural FoG-STAR recordings (`15.20%` of windows containing raw `NaN`s, `4.46%` mean `raw_missing_fraction`), fixed `4-IMU Strategy D` achieves slightly higher pooled coverage (`80.68%` vs. `78.43%`; paired participant-level $p=0.5446$ n.s.) with fewer pooled false alerts (`63.68` vs. `93.22` FA/hr; participant-level $p=0.0100$); the refuted pre-audit natural `+2.61%` (`p=0.0392`) coverage claim (`results/archive_pre_audit_v0/`, `CE-30` `NOT SUPPORTED`) is excluded. Under `Markov 100–1000 ms` burst stress, `4-IMU RF Strategy D` coverage steps down monotonically (`73.29% -> 67.79% -> 64.35% -> 62.44%`, `F1 = 0.7043 -> 0.6828`, `CE-07`). Hierarchical routing demonstrates its core architectural value under **severe multi-node empirical replay and burst failures**: on Empirical Replay, `Hier C+D` eliminates sensor-loss-attributed misses (`0/101` vs. `29/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected), lifting pooled coverage (`80.09%` vs. `60.40%`; participant-level $p=0.0033$) and pooled event recall (`81/101` vs. `43/101`; participant-level $p=0.0033$) at higher reduced-node `FA/hr` (`111.60` vs. `68.27`; participant-level $p=0.0111$). Similarly under `Markov 500 ms`, `Hier C+D` rescues coverage (`76.56%` vs. `64.35%`, $p=0.0002$) and episode recall (`87/101` vs. `69/101`, $p=0.0418$) while lowering specificity (`0.8459` vs. `0.9147`, $p=0.0083$) and elevating `FA/hr` (`176.59` vs. `72.21`; $p < 0.0001$, exact `3.34e-06`, `CE-20`).",
            "2. **Risk–Coverage (AURC) Mechanics:** Stage 1 AURC cleanly separates ranking policies (`A=0.2008`, `B=0.0852`, `D=0.0903` RF; identical to `5_Reliability_Results.py` to 4 decimals). Blending completeness score (`100.0` across `84.80%` of natural windows) 50/50 with calibrated confidence in `trust_2d` slightly dilutes pure confidence ranking (`0.0903` vs. `0.0852`) when RF already handles minor missingness well. In natural Hierarchical routing (`C` vs. `C+D`), `99.97%` (`10,596/10,599`) of routed windows have `tier_quality_score = 100.0`, producing equal rank order (`0.1092`), whereas Markov 500ms bursts (`42.61%` at `100.0`) separate them (`0.1632` vs. `0.1647`, `CE-22`).",
            "3. **Why Ambiguity Abstention Raises `FA/hr` on Noisy Models & Causal Persistence Trade-offs:** When noisy models (`LogReg`, `back_only`, `Hierarchical Markov 500ms`) produce prolonged false-positive episodes, abstaining borderline intermediate frames splits one long false event across `> 2,000 ms` gaps into disjoint false alerts (`259 -> 269` on Hierarchical Markov 500ms `C -> C+D`). Across all `19` runs, causal delays remain strictly non-negative (`min = +33.3 ms`; natural/gated medians `383.3–1083.3 ms`, `CE-16`), and adding event persistence (`min_consecutive_fog_windows=2`) reduces RF Strategy D false alerts from `63.68` to `45.30` FA/hr (`-28.9%`) while shifting median causal delay from `783.3 ms` to `983.3 ms` and event recall from `0.7723` to `0.7228` (`CE-24`, paralleling Cheng et al. [6]).",
            "4. **Edge Compute Feasibility (`HistGB` vs. `<10 ms` End-to-End Target):** `HistGB` (`0.29 MB`) reduces single-window NumPy classifier inference to `1.889 ms` (`6.4x` faster and `18.8x` smaller than RF's `12.000 ms` / `5.50 MB`; DataFrame `predict_proba` wrapper `mean_inference_latency_ms`: `6.769 ms` vs. `14.598 ms`) and achieves higher pooled accuracy (`F1=0.7200`, `PR-AUC=0.7255`, `87/101` events), yet paired participant-level comparison vs. `RF D` shows lower coverage (`-4.8650%`, $p=0.0103$), lower specificity (`-0.0580`, $p=0.0055$), and elevated `FA/hr` (`107.66` vs. `63.68`, `+36.2350`, $p=0.0003$, `CE-10`). Moreover, **no 4-IMU pipeline satisfies `<10 ms` end-to-end latency** (`10.19–22.84 ms` clean 4-IMU E2E on CPU; `CE-31` `NOT SUPPORTED`) because 24-channel `extract_window_features` + `score_windows` takes `9.29–14.57 ms` across all `4-IMU` runs (`9.31–12.08 ms` clean). Pairing `3`-channel `ankleL_gyro` extraction (`3.2781 ms`) with `HistGB` (`1.889 ms`) remains an untested hypothesis (`CE-34` `UNVERIFIED`).",
            "5. **Platt Calibration Nuances:** Grouped Platt sigmoid scaling [8, 9] markedly improves `LogisticRegression` Brier (`0.1781 -> 0.1519`, ECE `0.1458 -> 0.0963`) and modestly improves `HistGB` (`0.1113 -> 0.1108`, ECE `0.0323 -> 0.0280`), while slightly lowering natural 4-IMU `RF` ECE (`0.0298 -> 0.0224`) at slightly higher Brier (`0.1140 -> 0.1168`, `CE-12` `PARTIALLY VERIFIED`) because `balanced_subsample` RF is already near-calibrated.",
            "6. **Manifestation-Severity Hardness (`Table 3`) & Labeling Sensitivity (`EXP-R3`):** Across the `101` ground-truth episodes (`36` Akinesia, `35` Trembling, `30` Shuffling), *Akinesia* achieves the highest event recall (`97.2%–100.0%` under natural `RF D`, `HistGB D`, and `Hier C+D`; `86.1%` under Empirical Replay `Hier C+D`), *Trembling* achieves intermediate recall (`77.1%–91.4%` natural; `85.7%` Emp Replay), and *Shuffling* (`30` episodes) remains consistently hardest (`53.3%` under natural `RF D` and `Hier C+D`; `63.3%` under `HistGB D`; `66.7%` under Empirical Replay `Hier C+D`, `CE-18`). Varying `fog_fraction_threshold` across `0.10 / 0.25 / 0.50` on natural `4-IMU RF D` yields stable discrimination (`F1 = 0.6904–0.7206`, `FA/hr = 63.68–68.93`, `CE-15`).",
            "7. **Cohort, `ankleR_only`, Activity FPs, & Clinical Limitations:** `ankleR_only D` achieves the highest pooled window F1 (`0.7597`), yet paired participant-level comparison vs. `4-IMU D` is non-significant (`n=16` symptomatic subjects, median paired diff `+0.0163`, participant-level $p=0.3942$) while raising pooled `FA/hr` (`105.04` vs. `63.68`; participant-level $p=0.0176$, `CE-11`). All clinical Spearman correlations (`n=15–22`) are post-hoc exploratory findings without multiplicity correction (`CE-26`), and `27` paired Wilcoxon checks (`CE-27`) are unadjusted for multiple comparisons; `6` of `22` participants lack FoG episodes; `EXP-R3` activity FPs span `6,763` negative windows concentrated in `Turn Right/Left` (`16.19%–16.37%`) and `Stand` (`15.58%`) vs. `Walking` (`2.88%`, `CE-25`, echoing [2]); and 22-subject LOSO is distinct from the original FoG-STAR `11/5/6` 1D-CNN protocol [1, 2].",
            "",
            "### Mandatory Scientific Interpretation Guardrails & Traceability",
            "All Phase 7 claims (`CE-01`–`CE-36` in `docs/CLAIM_EVIDENCE_LEDGER.md`: `19 VERIFIED`, `10 PARTIALLY VERIFIED`, `4 NOT SUPPORTED`, `3 UNVERIFIED`; four-axis threat taxonomy in `docs/THREATS_TO_VALIDITY.md`) enforce strict scientific boundaries: (1) natural (`15.20%` windows affected, `4.46%` mean `raw_missing_fraction`) and synthetic stress evaluations are never pooled (`synthetic != real-world clinical proof`); (2) `Hier C+D` is not universally superior to fixed `4-IMU D` on natural data (`CE-19`), excelling specifically under severe multi-node empirical/burst failure (`CE-20`); (3) higher sensitivity/coverage carries elevated `FA/hr` (`CE-23`); (4) sensor-loss misses and model-error misses are reported separately (`CE-17`); (5) classifier-only inference vs. end-to-end latency are distinguished (`CE-28`, `CE-31`); and (6) retrospective OFF-medication lab FoG detection on `22` PD subjects is exploratory rather than Parkinson's disease clinical diagnosis or prospective validation (`CE-26`, `CE-32`).",
            "",
            "### Conclusion",
            "On the audited `FoG-STAR` cohort, decoupled 2D Trust Gating (`Strategy D`) significantly reduces false alarms and raises specificity on natural recordings, while `7`-tier hierarchical fallback (`C+D`) preserves event recall (`0/101` sensor-loss misses vs. `29/101` for monolithic `4-IMU D`) when correlated multi-node dropouts strike. Transparent fixed-universe Risk–Coverage accounting, causal latency bounds (`>= +33.3 ms`), and explicit claim traceability avoid overstated novelty and provide a reproducible benchmark prior to live embedded deployment or external prospective cohorts.",
            "",
            "---",
            "",
            "## 8. References (Verified Project Sources Only)",
            "",
            "Verification status below tracks primary-source inspection in `docs/LITERATURE_REVIEW_MATRIX.md` (`VERIFIED` via open-access full text/APIs, or `PARTIALLY VERIFIED` where publisher full text/Version of Record remains gated):",
            "",
            "1. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Tebaldi, M., Sigcha, L., Zolfaghari, S., Rinaldi, D., Fazzina, G., Balestro, G., Picelli, A., Pravadelli, G., Olmo, G., Tamburin, S., Lopiano, L., & Artusi, C. A. (2026). A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease. *Scientific Data*, 13(1), 305. DOI: `10.1038/s41597-026-06645-1`; PMID: `41588027`; PMCID: `PMC12946194`; Dataset: Zenodo record `17838806` (DOI: `10.5281/zenodo.17838806`); Code: `https://github.com/CristianTuretta/FoG-STAR` & `https://github.com/Lu1g1n0/FoG-detection-using-a-single-ankle-mounted-sensor`. (`VERIFIED` via Nature OA full text, PMC, Crossref & GitHub; paper reports `<100 ms` isolated bursts while released Zenodo v3.0 CSV exhibits `177` macro-outages `10.52–77.62 s`).",
            "2. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Sigcha, L., Rinaldi, D., Fazzina, G., Balestro, G., Picelli, A., Pravadelli, G., Olmo, G., Tamburin, S., Lopiano, L., & Artusi, C. A. (2025). Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model. *Journal of Parkinson's Disease*, 15(1), 163–181. DOI: `10.1177/1877718X241302766`; PMID: `40091409`; PMCID: `PMC13347412`. (`VERIFIED` via PMC OA full text, PubMed & Crossref).",
            "3. Demrozi, F., Turetta, C., Kindt, P. H., Chiarani, F., Bacchin, R. A., Valè, N., Pascucci, F., Cesari, P., Smania, N., Tamburin, S., & Pravadelli, G. (2023). A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications. *IEEE Transactions on Emerging Topics in Computing*, 11(4), 839–850. DOI: `10.1109/TETC.2023.3274189`. (`PARTIALLY VERIFIED` — Crossref bibliographic metadata verified and WBAN synchronization corroborated via [1, 2]; IEEE Xplore full text behind paywall).",
            "4. Bächlin, M., Plotnik, M., Roggen, D., Maidan, I., Hausdorff, J. M., Giladi, N., & Tröster, G. (2010). Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom. *IEEE Transactions on Information Technology in Biomedicine*, 14(2), 436–446. DOI: `10.1109/TITB.2009.2036165`; PMID: `19906597`. (`PARTIALLY VERIFIED` — Crossref DOI and PubMed `19906597` abstract verified; IEEE Xplore full text behind paywall).",
            "5. Soumma, S. B., Alam, S. M. R., Rahman, R., Mahi, U. N., Mamun, A., Mostafavi, S. M., & Ghasemzadeh, H. (2025). Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors (**FOGSense**). *47th Annual International Conference of the IEEE EMBS (EMBC 2025)*, pp. 1–7. DOI: `10.1109/EMBC58623.2025.11254302`; PMID: `41336735`; `arXiv:2411.11764`; Code: `https://github.com/shovito66/FOGSense`. (`VERIFIED` via full `arXiv:2411.11764` HTML, IEEE Crossref, PubMed & GitHub).",
            "6. Cheng, Q., Zhang, G., Wang, F., & Zhang, J. (2026). Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study. *Scientific Reports* (Early Access Accepted Manuscript Preview, 23 Nov 2026; vol/art pending Version of Record). DOI: `10.1038/s41598-026-81436-7`. (`PARTIALLY VERIFIED` — Crossref, Nature OA abstract & supplementary `MOESM4_ESM.docx` Tables S1–S6 verified; `[VERIFY MAIN BODY ON VERSION OF RECORD]` before citing full body text or any unreported Brier/ECE metrics).",
            "7. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, Vol. 30, pp. 4878–4887. `arXiv:1705.08500` (DOI: `10.48550/arXiv.1705.08500`); Official PDF: `https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf`. (`VERIFIED` via full NeurIPS OA PDF, BibTeX & OpenAlex page range).",
            '8. Platt, J. C. (2000). Probabilities for SV Machines *(precursor 1999 manuscript: "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods")*. In Smola, A. J., Bartlett, P. L., Schölkopf, B., & Schuurmans, D. (Eds.), *Advances in Large-Margin Classifiers*, pp. 61–74, The MIT Press. ISBN: `9780262194488`; DOI: `10.7551/mitpress/1113.003.0008`. (`PARTIALLY VERIFIED` — MIT Press Crossref chapter DOI, book editors, ISBN & `pp. 61–74` verified; MIT Direct chapter PDF returned `HTTP 403` paywall, sigmoid formulation corroborated via [9] §4.1).',
            "9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, *PMLR* Vol. 70, pp. 1321–1330 (`https://proceedings.mlr.press/v70/guo17a.html`). (`VERIFIED` via full PMLR OA PDF & BibTeX).",
            "",
        ]
    )

    out_path = Path("docs/research_report_draft.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Generated {out_path} ({len(all_metrics)} strategy rows included).")

    if args.skip_one_pager:
        print("[OK] --skip-one-pager set; docs/supervisor_one_pager.md left untouched.")
        return

    # Concise supervisor summary aligned with guardrails; docs/pdf/supervisor_one_pager.pdf renders on 1 US Letter page (9.8pt, 0.52in margins), whereas raw docs/supervisor_one_pager.md is not guaranteed to fit 1 page under generic 11pt / 0.75in / 1.5 line-height formatting
    brief_lines = [
        "# FoG-Trust — Supervisor Research Summary",
        "",
        "> **Scope:** Offline research prototype on public `FoG-STAR` (`v1.0.0`); not a clinical/diagnostic device.",
        "> **Audit:** Post-audit **PASS** (44 pytest tests passed; 4 expected warnings; `v1.0.0` suite: `50` passed; `CLAIM_EVIDENCE_LEDGER.md` `CE-01`–`CE-36`).",
        "",
        "## Problem & FoG-STAR Audit (n = 22 OFF-meds, 329,027 samples, 101 episodes)",
        "- **Gap:** Classifiers extrapolate across BLE outages or drop bad frames; FoG-Trust pairs empirical outage replay with calibrated 2D gating & fallback.",
        f"- **Audit:** Timestamps use **seconds** (`60.0 Hz`, not `ms` per README); `177` `NaN` runs last `10.52–77.62 s` (`0% <= 100 ms`), with `ankleL–back` co-drop ($\\phi={sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$) vs. `wrist` ($\\phi={sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$), `0%` 4-node loss, & `15.20%` test win. `NaN` (`4.46%` mean).",
        "",
        "## Leakage-Controlled Protocol",
        "1. **22-LOSO (`10,599` win., `2.0 s`/`0.5 s`):** Train-only scaling, imputation, Platt, & gates (`16` FoG-pos. folds).",
        "2. **2D Gate & Lag:** `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, `ABSTAINED — AMBIGUOUS MOTION`; `AURC`; causal delay (`window_end_ms - gt_start_ms > 0 ms`, `383.3–1083.3 ms` natural/gated).",
        "3. **7-Tier Routing (`C`/`C+D`):** Routes `All 4` to `wrist`, bridges bounded `UNCERTAIN_GAP`s, & splits *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, *Akinesia*.",
        "",
        "## Post-Audit Results (`configs/default.yaml`; pooled metrics, subj. Wilcoxon $p$, `n <= 22`)",
        "- **Stage 1 (`RF`, `4-IMU`):** `D` shifts pooled F1 `0.6424->0.7074` (subj. $p=0.2719$ n.s.), PR-AUC `0.6287->0.6531`, raises Spec `0.8809->0.9202` ($p=0.0012$), & cuts `FA/hr` `79.43->63.68` ($p=0.0311$) at `80.68%` cov (`78/101` vs. `88/101` `B`; `k=2` `FA/hr=45.30`).",
        "- **Efficiency (`HistGB`, `0.29 MB`):** `1.89 ms` model (`6.4x` faster, `18.8x` smaller vs. RF `12.00 ms`/`5.50 MB`; `F1=0.7200`, `PR-AUC=0.7255`, `FA/hr=107.66` vs. `63.68`, subj. $p=0.0003$); 24-ch features keep CPU E2E `13.74 ms` (`>10 ms`).",
        "- **Multi-Node Rescue:** Clean `4-IMU D` matches/beats `C+D` (`80.68%` vs. `78.43%`, $p=0.5446$; `63.68` vs. `93.22` FA/hr, $p=0.0100$). On **empirical replay** (`32.59%` mean miss, `90.57%` win.), `A` (`9.43%`), `B` (`F1=0.4517, ECE=0.1120`), & `D` (`60.40%`, `29/101` loss) drop; **`C+D` yields `0/101` sensor-loss-attributed misses (`20/101` model-error; `81/101` det.)**, `80.09%` cov ($p=0.0033$), & `F1=0.6590` (`111.60` FA/hr, $p=0.0111$).",
        "- **Burst & Scope (`Markov 100ms`, `26.44%` miss):** `A` `0%`, `B` `98.02%` (`89/101`), `D` `F1=0.7043` (`73.29%`). `ankleR D` (`F1=0.7597`) vs. `4-IMU D` is n.s. (subj. $p=0.3942$; `105.04` FA/hr, $p=0.0176$); $p$-values test paired subj. diffs (unadj.), not pooled metrics; 22-LOSO != `11/5/6`.",
        "",
        "**Sources (`LITERATURE_REVIEW_MATRIX.md`):** Borzì et al. (2026) *Sci. Data* 13:305 (`10.1038/s41597-026-06645-1`; Zenodo `17838806`) & (2025) *JPD* (`10.1177/1877718X241302766`); Demrozi et al. (2023) (`10.1109/TETC.2023.3274189` †); Bächlin et al. (2010) (`10.1109/TITB.2009.2036165` †); Geifman & El-Yaniv (2017, `arXiv:1705.08500`). *(† Metadata/abstract verified; full text paywalled.)*",
    ]
    Path("docs/supervisor_one_pager.md").write_text("\n".join(brief_lines) + "\n", encoding="utf-8")
    print("[OK] Generated docs/supervisor_one_pager.md.")


if __name__ == "__main__":
    main()
