"""Compile verified post-audit LOSO metrics into publication-grade Markdown reports."""

from __future__ import annotations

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


def main() -> None:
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

    c = audit["counts"]
    ts = audit["timestamps"]
    m = audit["missingness"]
    sm = m["stream_matrices"]
    ep = audit["labels_and_episodes"]["episodes"]
    sev = ep.get("by_dominant_severity", {})

    any_miss_pct = 100.0 - float(
        sm["simultaneous_missing_nodes_distribution"]["0_nodes_missing"]["pct"]
    )
    lines = [
        "# FoG-Trust: Post-Audit Experimental Research Report",
        "",
        "> **Research Prototype Notice:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`). It is not a medical device, diagnostic tool, or patient-safety service.",
        "> **Provenance & Audit Status:** Verified against post-audit master (`POST_AUDIT_VERIFICATION_REPORT.md` verdict **PASS**; `44 pytest tests passed; 4 expected warnings.`). Narrative claims are guarded at generation time against the frozen v1.0 snapshot (`FROZEN_V1_RUN_IDS`, dataset SHA-256, CSVs, and Wilcoxon checks). Pre-audit preliminary outputs are archived separately in `results/archive_pre_audit_v0/`.",
        "",
        "## Abstract",
        "",
        f"Wearable Freezing-of-Gait (FoG) monitoring systems operating over Bluetooth Low Energy (BLE) experience both short packet drops and prolonged sensor disconnections. Standard classifiers either emit unflagged predictions despite absent input streams or discard corrupted windows, hiding real-world failure rates behind survivorship bias. We present **FoG-Trust**, a quality-aware evaluation workbench evaluated on the public **FoG-STAR** cohort ($n = {c['subjects']}$ participants with Parkinson's disease, `{audit['schema']['row_count']:,}` synchronized 60 Hz samples across 4 IMUs, `{ep['total_episodes']}` expert-annotated FoG episodes). Auditing the released CSV reveals that timestamps are encoded in seconds (1/60 s = 16.6667 ms) rather than milliseconds as stated in README text, and that all `{m['overall_stream_gap_summary']['total_gap_runs']}` natural `NaN` runs are multi-second macro-outages (`{m['overall_stream_gap_summary']['duration_ms_percentiles']['min']/1000:.2f} s` to `{m['overall_stream_gap_summary']['duration_ms_percentiles']['max']/1000:.2f} s`, `0.0% <= 100 ms`), with strong co-failure between `ankleL` and `back` ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$) while `wrist` drops nearly independently ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$). Under strict 22-subject Leave-One-Subject-Out (LOSO) cross-validation using unified model parameters (`configs/default.yaml`) across a fixed `10,599`-window test universe (`19` post-audit runs), we compare complete-case filtering (`Strategy A`), bounded short-gap recovery (`Strategy B`), calibrated 2D Trust Gating (`Strategy D`), and hierarchical sensor-subset fallback (`Strategy C` / `C+D`). Across this report, aggregate metrics summarize pooled test windows or recording hours, whereas Wilcoxon $p$-values strictly test **paired participant-level differences** ($n \\le 22$ subjects, $n = 16$ with FoG; Table 5). On natural data, fixed `4-IMU Strategy D` raises pooled specificity (`0.9202` vs. `0.8809`; paired participant-level Wilcoxon $p = 0.0012$) and lowers pooled false alerts (`63.68` vs. `79.43` FA/hr; participant-level $p = 0.0311$) at `80.68%` pooled coverage (`F1 = 0.7074`, `PR-AUC = 0.6531`), while `HistGB` (`0.29 MB`) reduces single-window classifier inference to `1.89 ms` (`13.74 ms` 4-IMU end-to-end) and achieves `0.7200` F1 / `0.7255` PR-AUC (`107.66` FA/hr). Crucially, under **held-out empirical multi-node dropout replay**, fixed `4-IMU Strategy B` degrades to `0.4517` pooled F1 (`ECE = 0.1120`) and `4-IMU Strategy D` drops to `60.40%` pooled coverage (`29/101` sensor-loss misses), whereas `Hierarchical C+D` eliminates sensor-loss-attributed misses (`0/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected), recovering `80.09%` pooled coverage (participant-level $p = 0.0033$), `0.8020` pooled event recall (participant-level $p = 0.0033$), and `0.6590` pooled F1 (`111.60` FA/hr).",
        "",
        "---",
        "",
        "## 1. Table 1 — Empirical BLE Failure Audit of FoG-STAR",
        "",
        f"- **Dataset SHA-256:** `{audit['dataset']['sensor_csv_sha256']}`",
        f"- **Cohort & Recording Span:** `{c['subjects']}` PD participants (`{ep['subjects_with_fog']}` with FoG episodes, `{c['subjects'] - ep['subjects_with_fog']}` with 0 FoG), `{c['unique_trials_subject_session_task']}` scripted trials (`{c['approx_total_recording_hours']}` hours at `{ts['estimated_hz_from_median']}` Hz).",
        f"- **Episodes by Dominant Severity:** Akinesia `{sev.get('Akinesia', 0)}`, Trembling `{sev.get('Trembling', 0)}`, Shuffling `{sev.get('Shuffling', 0)}` (total `{ep['total_episodes']}`).",
        f"- **Natural Missingness Coupling:** Overall sample missingness `{any_miss_pct:.3f}%`; `{m['missing_vs_fog_state']['any_sensor_missing_during_fog_pct']:.2f}%` during FoG vs. `{m['missing_vs_fog_state']['any_sensor_missing_during_no_fog_pct']:.2f}%` during non-FoG (`{m['overall_stream_gap_summary']['pct_gaps_overlapped_fog']:.2f}%` of `NaN` runs overlap active FoG).",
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
                "*Note on Table 2B:* True post-corruption test missingness measured from `window_predictions.csv` is `26.44%–26.76%` (`Markov 100–1000 ms`) and `32.59%` (`Empirical Replay`); do not use the stale `0.0` `run_metadata` helper field flagged in `POST_AUDIT_VERIFICATION_REPORT.md` Section 5.1. `*AURC = 0.1614` on `Markov 100ms Strategy A` reflects the counterfactual `10%–100%` unmasked sweep whereas Strategy A's fixed operating coverage is `0.00%` (`0/101` episodes).",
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
            "1. **Where Hierarchical Routing (`C+D`) Actually Excels:** Under natural FoG-STAR recordings, fixed `4-IMU Strategy D` achieves higher pooled coverage (`80.68%` vs. `78.43%`; paired participant-level $p=0.5446$ n.s.) with fewer pooled false alerts (`63.68` vs. `93.22` FA/hr; participant-level $p=0.0100$). Hierarchical routing demonstrates its core architectural value under **severe multi-node empirical replay and burst failures**, eliminating sensor-loss-attributed misses (`0/101` vs. `29/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected on Empirical Replay), lifting pooled coverage (`80.09%` vs. `60.40%`; participant-level $p=0.0033$) and pooled event recall (`81/101` vs. `43/101`; participant-level $p=0.0033$), at the explicit cost of higher pooled reduced-node `FA/hr` (`111.60` vs. `68.27`; participant-level $p=0.0111$; Markov 500ms `176.59` vs. `72.21`; participant-level $p < 0.0001$, exact `3.34e-06`).",
            "2. **Risk–Coverage (AURC) Mechanics:** Stage 1 AURC cleanly separates ranking policies (`A=0.2008`, `B=0.0852`, `D=0.0903` RF; identical to `5_Reliability_Results.py` to 4 decimals). Blending completeness score (`100.0` across `84.8%` of natural windows) 50/50 with calibrated confidence in `trust_2d` slightly dilutes pure confidence ranking (`0.0903` vs. `0.0852`) when RF already handles minor missingness well. In natural Hierarchical routing (`C` vs. `C+D`), `99.97%` (`10,596/10,599`) of routed windows have `tier_quality_score = 100.0`, producing equal rank order (`0.1092`), whereas Markov 500ms bursts (`42.61%` at `100.0`) separate them (`0.1632` vs. `0.1647`).",
            "3. **Why Ambiguity Abstention Raises `FA/hr` on Noisy Models:** When noisy models (`LogReg`, `back_only`, `Hierarchical Markov 500ms`) produce prolonged false-positive episodes, abstaining borderline intermediate frames splits one long false event across `> 2,000 ms` gaps into disjoint false alerts (`259 -> 269` on Hierarchical Markov 500ms `C -> C+D`). Adding event persistence (`min_consecutive_fog_windows=2`) reduces RF Strategy D false alerts from `63.68` to `45.30` FA/hr while shifting median causal delay from `783.3 ms` to `983.3 ms` and event recall from `0.7723` to `0.7228`.",
            "4. **Edge Compute Feasibility (`HistGB` vs. `<10 ms` End-to-End Target):** `HistGB` (`0.29 MB`) reduces single-window NumPy classifier inference to `1.889 ms` (`6.4x` faster and `18.8x` smaller than RF's `12.000 ms` / `5.50 MB`) with strong pooled accuracy (`F1=0.7200`, `PR-AUC=0.7255`, `87/101` events, higher `FA/hr=107.66`). However, **no 4-IMU pipeline satisfies `<10 ms` end-to-end latency** (`10.19–22.84 ms` on CPU) because 24-channel `extract_window_features` + `score_windows` takes `9.29–14.57 ms`. Sub-10 ms end-to-end execution with 3-channel single-sensor `HistGB` (where `ankleL_gyro` extraction takes `3.278 ms`) remains a plausible hypothesis requiring direct future benchmarking.",
            "5. **Platt Calibration Nuances:** Grouped Platt sigmoid scaling markedly improves `LogisticRegression` Brier (`0.1781 -> 0.1519`, ECE `0.1458 -> 0.0963`) and modestly improves `HistGB` (`0.1113 -> 0.1108`, ECE `0.0323 -> 0.0280`), while slightly lowering RF ECE (`0.0298 -> 0.0224`) at slightly higher Brier (`0.1140 -> 0.1168`) because `balanced_subsample` RF is already near-calibrated.",
            "6. **Cohort, `ankleR_only`, & Clinical Limitations:** `ankleR_only D` achieves the highest pooled window F1 (`0.7597`), yet paired participant-level comparison vs. `4-IMU D` is non-significant (`n=16` symptomatic subjects, median paired diff `+0.0163`, participant-level $p=0.3942$) while raising pooled `FA/hr` (`105.04` vs. `63.68`; participant-level $p=0.0176$). All clinical Spearman correlations (`n=15–22`) are post-hoc exploratory findings without multiplicity correction; `6` of `22` participants lack FoG episodes; and 22-subject LOSO is distinct from the original FoG-STAR 11/5/6 protocol.",
            "",
            "---",
            "",
            "## 8. References (Verified Project Sources Only)",
            "",
            "1. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Tebaldi, M., Sigcha, L., Zolfaghari, S., Rinaldi, D., Fazzina, G., Balestro, G., Picelli, A., Pravadelli, G., Olmo, G., Tamburin, S., Lopiano, L., & Artusi, C. A. (2026). A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease. *Scientific Data*, 13, 305. DOI: `10.1038/s41597-026-06645-1`. Dataset: Zenodo record `17838806` (DOI: `10.5281/zenodo.17838806`). Reference code: `https://github.com/CristianTuretta/FoG-STAR`. `[VERIFY FULL TEXT: check paper <100 ms gap stats & 11/5/6 split details]`.",
            "2. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Sigcha, L., et al. (2025). Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model. *Journal of Parkinson's Disease*, 15(1), 163–181. `[VERIFY DOI & FULL TEXT: cited via FoG-STAR README.txt]`.",
            "3. Demrozi, F., Turetta, C., Kindt, P. H., Chiarani, F., Bacchin, R. A., Valè, N., Pascucci, F., Cesari, P., Smania, N., Tamburin, S., & Pravadelli, G. (2023). A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications. *IEEE Transactions on Emerging Topics in Computing*, 11(4), 839–850. DOI: `10.1109/TETC.2023.3274189`.",
            "4. Bächlin, M., Plotnik, M., Roggen, D., Maidan, I., Hausdorff, J. M., Giladi, N., & Tröster, G. (2010). Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom. *IEEE Transactions on Information Technology in Biomedicine*, 14(2), 436–446. DOI: `10.1109/TITB.2009.2036165`.",
            "5. Soumma, S. B., Alam, S. M. R., Rahman, R., Mahi, U. N., Mamun, A., Mostafavi, S. M., & Ghasemzadeh, H. (2025). Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors. *47th Annual International Conference of the IEEE EMBS*. PMID: `41336735`; `arXiv:2411.11764`. `[VERIFY FULL TEXT: check exact datasets and dropout protocol]`.",
            "6. Cheng, Q., et al. (2026). Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study. *Scientific Reports*. DOI: `10.1038/s41598-026-81436-7`. `[VERIFY FULL TEXT: check full author list, calibration metrics, & datasets]`.",
            "7. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS 2017)*. `arXiv:1705.08500`. `[VERIFY PUBLISHER PAGES / DOI]`.",
            "8. Platt, J. C. (1999/2000). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin Classifiers*, MIT Press. `[VERIFY ISBN / PAGE RANGE / DOI]`.",
            "9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70 (`https://proceedings.mlr.press/v70/guo17a.html`). `[VERIFY PAGE RANGE]`.",
            "",
        ]
    )

    out_path = Path("docs/research_report_draft.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Generated {out_path} ({len(all_metrics)} strategy rows included).")

    # Concise 1-page supervisor summary strictly aligned with Section 4 guardrails & 1-page print budget
    brief_lines = [
        "# FoG-Trust — Supervisor Research Summary",
        "",
        "> **Scope:** Offline research prototype on public `FoG-STAR` data; not a clinical/diagnostic device.",
        "> **Audit (`POST_AUDIT_VERIFICATION_REPORT.md`):** **PASS** (44 pytest tests passed; 4 expected warnings).",
        "",
        "## Problem & FoG-STAR Audit (n = 22, 329,027 samples, 101 episodes)",
        "- **Failure Gap:** Standard classifiers extrapolate across BLE outages or drop bad frames; FoG-Trust pairs empirical outage replay with calibrated 2D abstention and fallback.",
        f"- **Dataset Audit:** CSV timestamps use **seconds** (`60.0 Hz`, not `ms` per README); all `177` `NaN` runs are multi-second macro-outages (`10.52–77.62 s`, `0% <= 100 ms`), with `ankleL–back` co-drop ($\\phi={sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$) vs. independent `wrist` ($\\phi={sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$) and `0%` 4-node loss.",
        "",
        "## Architecture & Leakage-Controlled Protocol",
        "1. **Strict 22-LOSO (`10,599` windows, `2.0 s`/`0.5 s`):** Train-only scaling, imputation, Platt, & gates.",
        "2. **2D Gate & Delay:** `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, `ABSTAINED — AMBIGUOUS MOTION`; `AURC`; lag (`window_end_ms - gt_start_ms`, 383.3–1083.3 ms across natural/gated runs).",
        "3. **Hierarchical Fallback (`C`/`C+D`):** Routes 7 trained IMU tiers (`All 4` to `wrist`), bridges bounded `UNCERTAIN_GAP`s, & splits *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, *Akinesia*.",
        "",
        "## Post-Audit Findings (`configs/default.yaml`; pooled metrics, subj. Wilcoxon $p$, `n <= 22`)",
        "- **Stage 1 (`RF`, `4-IMU`):** `D` raises F1 (`0.6424->0.7074`), PR-AUC (`0.6287->0.6531`), Spec (`0.8809->0.9202`; subj. $p=0.0012$), & cuts `FA/hr` (`79.43->63.68`; subj. $p=0.0311$) at `80.68%` cov (`78/101` vs. `88/101` `B`; `k=2` `FA/hr=45.30`).",
        "- **Efficiency (`HistGB`, `0.29 MB`):** `1.89 ms` model (`6.4x` faster, `18.8x` smaller vs. RF `12.00 ms`/`5.50 MB`; `F1=0.7200`, `PR-AUC=0.7255`, `FA/hr=107.66`); 24-ch features leave CPU E2E `13.74 ms` (`>10 ms`).",
        "- **Multi-Node Rescue:** Clean `4-IMU D` matches/beats `C+D` (`80.68%` vs. `78.43%`, subj. $p=0.5446$; `63.68` vs. `93.22` FA/hr, subj. $p=0.0100$). On **empirical replay** (`32.59%` miss), `A` (`9.43%`), `B` (`F1=0.4517, ECE=0.1120`), & `D` (`60.40%`, `29/101` sensor-loss) fall; **`C+D` yields `0/101` sensor-loss-attributed misses (`20/101` model-error; `81/101` detected)**, `80.09%` cov (subj. $p=0.0033$), & `F1=0.6590` (`111.60` FA/hr, subj. $p=0.0111$).",
        "- **Burst Stress & Scope (`Markov 100ms`, `26.44%` miss):** `A` `0%`, `B` `98.02%` (`89/101`), `D` `F1=0.7043` (`73.29%`). `ankleR_only D` (`F1=0.7597`) vs. `4-IMU D` is n.s. (subj. $p=0.3942$; `105.04` FA/hr, subj. $p=0.0176$); $p$-values test paired subject diffs, not pooled metrics; 22-LOSO (`n=16` FoG) != `11/5/6`.",
        "",
        "**Sources:** Borzì et al. (2026) *Sci. Data* 13:305 (`10.1038/s41597-026-06645-1`; Zenodo `17838806`); Demrozi et al. (2023) *IEEE TETC* (`10.1109/TETC.2023.3274189`); Bächlin et al. (2010) *IEEE TITB* (`10.1109/TITB.2009.2036165`); Geifman & El-Yaniv (2017, `arXiv:1705.08500`).",
    ]
    Path("docs/supervisor_one_pager.md").write_text("\n".join(brief_lines) + "\n", encoding="utf-8")
    print("[OK] Generated docs/supervisor_one_pager.md.")


if __name__ == "__main__":
    main()
