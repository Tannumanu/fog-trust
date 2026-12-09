"""Compile verified audit & LOSO experiment metrics into publication-grade Markdown reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from fogtrust.evaluation.coverage_risk import paired_wilcoxon_comparison


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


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

    c = audit["counts"]
    ts = audit["timestamps"]
    m = audit["missingness"]
    sm = m["stream_matrices"]
    ep = audit["labels_and_episodes"]["episodes"]
    sev = ep.get("by_dominant_severity", {})

    lines = [
        "# FoG-Trust: Experimental Research Report",
        "",
        "> **Research Prototype Notice:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`). It is not a medical device, diagnostic tool, or patient-safety service.",
        "",
        "## Abstract",
        "",
        f"Wearable Freezing-of-Gait (FoG) monitoring systems operating over Bluetooth Low Energy (BLE) experience packet drops and prolonged sensor disconnections. Standard classifiers either emit unflagged predictions despite absent input streams or discard corrupted windows, masking failure rates via survivorship bias. We present **FoG-Trust**, a quality-aware evaluation workbench built on the **FoG-STAR** dataset ($n = {c['subjects']}$ participants with Parkinson's disease, `{audit['schema']['row_count']:,}` synchronized 60 Hz samples across 4 IMUs, `{ep['total_episodes']}` expert-annotated FoG episodes). Auditing the released CSV reveals that timestamps are recorded in seconds (not milliseconds as stated in summary documentation) and that all `{m['overall_stream_gap_summary']['total_gap_runs']}` natural `NaN` runs are multi-second macro-outages (`{m['overall_stream_gap_summary']['duration_ms_percentiles']['min']/1000:.1f} s` to `{m['overall_stream_gap_summary']['duration_ms_percentiles']['max']/1000:.1f} s`), with strong co-failure between `ankleL` and `back` ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$) while `wrist` fails nearly independently ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$). Under strict 22-subject Leave-One-Subject-Out (LOSO) evaluation on a fixed test universe, we compare observed-only filtering, bounded short-gap recovery, hierarchical sensor-subset routing, and a two-dimensional Trust Gate (`Signal Quality` $\\times$ `Grouped-Calibrated Confidence`) using 3-state event attribution (*Detected*, *Missed — Model Error*, and *Uncertain — Sensor Loss*) alongside Risk–Coverage analysis (AURC).",
        "",
        "---",
        "",
        "## 1. Table 1 — Empirical BLE Failure Audit of FoG-STAR",
        "",
        f"- **Dataset SHA-256:** `{audit['dataset']['sensor_csv_sha256'][:16]}...`",
        f"- **Cohort:** `{c['subjects']}` subjects (`{ep['subjects_with_fog']}` with FoG episodes, `{c['subjects'] - ep['subjects_with_fog']}` with 0 FoG), `{c['unique_trials_subject_session_task']}` trials (`{c['approx_total_recording_hours']}` hours at `{ts['estimated_hz_from_median']}` Hz).",
        f"- **Episodes by Severity:** Akinesia `{sev.get('Akinesia', 0)}`, Trembling `{sev.get('Trembling', 0)}`, Shuffling `{sev.get('Shuffling', 0)}`.",
        f"- **Missingness vs. FoG State:** `{m['missing_vs_fog_state']['any_sensor_missing_during_fog_pct']:.2f}%` during FoG vs. `{m['missing_vs_fog_state']['any_sensor_missing_during_no_fog_pct']:.2f}%` during non-FoG (`{m['overall_stream_gap_summary']['pct_gaps_overlapped_fog']:.2f}%` of `NaN` runs overlap active FoG).",
        "",
        "| IMU Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) |",
        "|---|---:|---:|---:|---:|",
    ]

    for pos, st_vals in sm["within_node_stats"].items():
        lines.append(
            f"| `{pos}` | {st_vals['any_channel_missing_pct']:.3f}% | {st_vals['all_channels_missing_pct']:.3f}% | "
            f"{st_vals['acc_missing_pct']:.3f}% | {st_vals['gyro_missing_pct']:.3f}% |"
        )

    lines.extend(["", "## 2. Table 2 — Full 22-Subject LOSO Benchmark Matrix (Fixed Test Universe)", ""])
    if not all_metrics.empty:
        lines.append(
            "| Run ID | Model | Sensors | Strategy | Coverage (%) | Window F1 | Window PR-AUC | AURC | Event Recall | Detected / GT | Missed (Model) | Uncertain (Sensor) | FA / hr | Size (MB) | Mean Latency (ms) |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in all_metrics.iterrows():
            mb = (float(r["model_size_bytes"]) / (1024.0 * 1024.0)) if pd.notna(r.get("model_size_bytes")) else None
            lines.append(
                f"| `{r['run_id']}` | `{r['model_name']}` | `{r['sensor_config']}` | `{r['strategy_name']}` | "
                f"{_fmt(r['coverage_percent'], 1)} | {_fmt(r['window_f1'])} | {_fmt(r['window_pr_auc'])} | {_fmt(r['aurc'])} | "
                f"{_fmt(r['event_recall'])} | {int(r['detected_event_count'])}/{int(r['total_gt_episodes'])} | "
                f"{int(r['missed_model_error_count'])} | {int(r['uncertain_sensor_loss_count'])} | "
                f"{_fmt(r['false_alerts_per_total_hour'], 2)} | {_fmt(mb, 2)} | {_fmt(r['mean_inference_latency_ms'], 2)} |"
            )

    # Table 3 — Severity Attribution Breakdown for Key Models
    lines.extend(["", "## 3. Table 3 — Episode Failure Attribution by FoG Severity", ""])
    key_runs = [
        ("stage1_random_forest_all_4_imus", "All 4 IMUs RF"),
        ("stage2_hierarchical_routing_rf", "Hierarchical Fallback RF"),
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
                    f"| {label} | `{sname}` | {sev_name} | {tot} | {det} | {me} | {sl} | {_fmt(det / tot if tot else None)} |"
                )
    if sev_table_rows:
        lines.extend(
            [
                "| Pipeline | Strategy | Severity | GT Episodes | Detected | Missed (Model Error) | Uncertain (Sensor Loss) | Event Recall |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *sev_table_rows,
            ]
        )

    # Table 4 — Paired Subject-Level Statistical Comparisons
    lines.extend(["", "## 4. Table 4 — Subject-Level Statistical Comparisons (Paired Wilcoxon, Small n ≤ 22 Caution)", ""])
    f_rf_path = runs_dir / "stage1_random_forest_all_4_imus" / "fold_metrics.csv"
    f_hier_path = runs_dir / "stage2_hierarchical_routing_rf" / "fold_metrics.csv"
    f_ar_path = runs_dir / "stage2_ablation_ankleR_rf" / "fold_metrics.csv"
    if f_rf_path.exists():
        f_rf = pd.read_csv(f_rf_path)
        comp_rows: list[str] = []
        for metric_col in ("f1", "pr_auc", "balanced_accuracy", "event_recall"):
            w_bd = paired_wilcoxon_comparison(
                f_rf[f_rf["strategy_name"] == "strategy_b_short_gap_interp"],
                f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"],
                metric_col=metric_col,
            )
            comp_rows.append(
                f"| `all_4_imus`: Strategy B vs. Strategy D (2D Trust Gate) | `{metric_col}` | {w_bd['n_paired']} | {_fmt(w_bd['median_diff_b_minus_a'], 4)} | {_fmt(w_bd['p_value'], 4)} |"
            )
        if f_hier_path.exists():
            f_hier = pd.read_csv(f_hier_path)
            for metric_col in ("pr_auc", "coverage_percent", "event_recall"):
                w_dh = paired_wilcoxon_comparison(
                    f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"],
                    f_hier[f_hier["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"],
                    metric_col=metric_col,
                )
                comp_rows.append(
                    f"| Stage 1 Trust Gate vs. Stage 2 Hierarchical+Trust Gate | `{metric_col}` | {w_dh['n_paired']} | {_fmt(w_dh['median_diff_b_minus_a'], 4)} | {_fmt(w_dh['p_value'], 4)} |"
                )
        if f_ar_path.exists():
            f_ar = pd.read_csv(f_ar_path)
            w_ar = paired_wilcoxon_comparison(
                f_rf[f_rf["strategy_name"] == "strategy_d_trust_gate"],
                f_ar[f_ar["strategy_name"] == "strategy_d_trust_gate"],
                metric_col="f1",
            )
            comp_rows.append(
                f"| `all_4_imus` vs. `ankleR_only` (Strategy D) | `f1` | {w_ar['n_paired']} | {_fmt(w_ar['median_diff_b_minus_a'], 4)} | {_fmt(w_ar['p_value'], 4)} |"
            )
        lines.extend(
            [
                "| Comparison | Metric | Evaluable Subjects | Median Δ (B − A) | Wilcoxon p |",
                "|---|---|---:|---:|---:|",
                *comp_rows,
            ]
        )

    # Table 5 — Held-Out Permutation Feature Importance
    imp_path = Path("results/permutation_importance_all_4_imus.csv")
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path).head(12)
        lines.extend(
            [
                "",
                "## 5. Table 5 — Top Held-Out Features (LOSO Permutation Importance on Balanced Accuracy)",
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
            "## 6. Threats to Validity & Protocol Notes",
            "1. **Cohort size (`n = 22`):** Bootstrap 95% CIs and paired Wilcoxon p-values must be treated cautiously; 6 subjects have zero FoG episodes.",
            "2. **Protocol distinction:** Original FoG-STAR literature evaluated a single-ankle CNN on an 11-train / 5-val / 6-test split; FoG-Trust evaluates under full 22-subject LOSO cross-validation.",
            "3. **Natural vs. Synthetic Missingness:** Controlled Markov burst runs (`stage2_synthetic_markov_*`) and empirical replay are explicitly separated from natural FoG-STAR observations.",
            "",
        ]
    )

    out_path = Path("docs/research_report_draft.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Generated {out_path} ({len(all_metrics)} strategy rows included).")

    # Also write crisp 1-page supervisor outreach brief
    rf_rows = all_metrics[all_metrics["run_id"] == "stage1_random_forest_all_4_imus"] if not all_metrics.empty else pd.DataFrame()
    hier_rows = all_metrics[all_metrics["run_id"] == "stage2_hierarchical_routing_rf"] if not all_metrics.empty else pd.DataFrame()
    ar_rows = all_metrics[all_metrics["run_id"] == "stage2_ablation_ankleR_rf"] if not all_metrics.empty else pd.DataFrame()
    m100_rows = all_metrics[all_metrics["run_id"] == "stage2_synthetic_markov_100ms"] if not all_metrics.empty else pd.DataFrame()

    brief_lines = [
        "# FoG-Trust — 1-Page Research Summary for Prospective Supervisors",
        "",
        "> **Scope Disclaimer:** Retrospective research prototype analyzing the public FoG-STAR dataset; not a clinical or diagnostic device.",
        "",
        "## Core Problem",
        "Wearable inertial monitoring of Freezing of Gait (FoG) in Parkinson's disease depends on wireless Bluetooth Low Energy (BLE) links that experience both short packet losses and prolonged node dropouts. Standard classifiers assume complete inputs or silently extrapolate across missing intervals—emitting confident `NO_FOG` outputs even when sensors disconnect.",
        "",
        "## Empirical Discovery from FoG-STAR Audit (n = 22, 329,027 samples)",
        "- **Timestamp & Schema Audit:** Released `sensor_data.csv` encodes timestamps in seconds (`1/60 s`, `60.0 Hz`) despite README summary documentation stating milliseconds.",
        f"- **Failure Anatomy:** All `{m['overall_stream_gap_summary']['total_gap_runs']}` natural `NaN` runs are prolonged multi-second dropouts (`10.5–77.6 s`), with strong co-failure between `ankleL` and `back` ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['back']:.3f}$), whereas `wrist` drops independently ($\\phi = {sm['cross_node_phi_correlation']['ankleL']['wrist']:.3f}$). `0.0%` of samples lose all 4 IMUs simultaneously.",
        "",
        "## Proposed Architecture & Evaluation Protocol",
        "1. **Strict 22-Subject LOSO Cross-Validation:** Zero subject leakage; imputation, scaling, grouped Platt sigmoid calibration, and thresholds fit strictly on training participants.",
        "2. **Two-Dimensional Trust Gate:** Separates `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, and `ABSTAINED — AMBIGUOUS MOTION` on a fixed test universe evaluated via Risk–Coverage curves (AURC).",
        "3. **Hierarchical Sensor-Subset Routing:** Dynamically falls back across trained IMU subsets (`All 4` → `Ankles+Back` → `Dual-Ankle` → `Single-Ankle` / `Back` / `Wrist`) when peripheral nodes fail.",
        "4. **Three-State Event Attribution:** Links `FOG → UNCERTAIN_GAP → FOG` without false episode splitting, attributing missed episodes to *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*.",
        "",
    ]
    if not all_metrics.empty:
        brief_lines.append("## Headline Measured LOSO Outcomes")
        for df_sub in (rf_rows, hier_rows, ar_rows, m100_rows):
            for _, r in df_sub.iterrows():
                brief_lines.append(
                    f"- **`{r['run_id']}` / `{r['strategy_name']}`:** "
                    f"Coverage `{_fmt(r['coverage_percent'], 1)}%` | Window F1 `{_fmt(r['window_f1'])}` | "
                    f"PR-AUC `{_fmt(r['window_pr_auc'])}` | AURC `{_fmt(r['aurc'])}` | "
                    f"Detected `{int(r['detected_event_count'])}/{int(r['total_gt_episodes'])}` "
                    f"(ModelErr=`{int(r['missed_model_error_count'])}`, SensorLoss=`{int(r['uncertain_sensor_loss_count'])}`) | "
                    f"FA/hr `{_fmt(r['false_alerts_per_total_hour'], 2)}`"
                )
    Path("docs/supervisor_one_pager.md").write_text("\n".join(brief_lines) + "\n", encoding="utf-8")
    print("[OK] Generated docs/supervisor_one_pager.md.")


if __name__ == "__main__":
    main()
