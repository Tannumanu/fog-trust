"""Reproducible CSV, JSON, and publication-style HTML research report exporter."""

from __future__ import annotations

import html
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from fogtrust.evaluation.cross_validation import LOSOExperimentOutput
from fogtrust.utils.reproducibility import collect_runtime_metadata


def build_strategy_summary_dataframe(
    exp: LOSOExperimentOutput,
    run_id: str,
    seed: int,
) -> pd.DataFrame:
    """Build unified per-strategy metrics summary table matching Section 19 schema."""
    rows: list[dict[str, Any]] = []
    eff = exp.efficiency_summary
    for strat_name, pm in exp.pooled_metrics_by_strategy.items():
        em = exp.event_metrics_by_strategy[strat_name]
        cis = exp.bootstrap_cis_by_strategy.get(strat_name, {})
        f1_ci = cis.get("f1", {})
        pr_ci = cis.get("pr_auc", {})
        ev_ci = cis.get("event_recall", {})
        rows.append(
            {
                "run_id": run_id,
                "model_name": exp.model_name,
                "sensor_config": exp.sensor_config_name,
                "strategy_name": strat_name,
                "validation_method": "leave_one_subject_out",
                "total_windows": pm["total_windows"],
                "covered_windows": pm["covered_windows"],
                "abstained_windows": pm["abstained_windows"],
                "abstained_sensor_dropout": pm.get("abstained_sensor_dropout_count", 0),
                "abstained_ambiguous_motion": pm.get("abstained_ambiguous_motion_count", 0),
                "coverage_percent": pm["coverage_percent"],
                "window_precision": pm["precision"],
                "window_recall": pm["recall"],
                "window_specificity": pm["specificity"],
                "window_f1": pm["f1"],
                "window_balanced_accuracy": pm["balanced_accuracy"],
                "window_pr_auc": pm["pr_auc"],
                "window_auroc": pm["auroc"],
                "brier_score": pm.get("brier_score"),
                "ece": pm.get("ece"),
                "raw_brier_score": pm.get("raw_brier_score"),
                "raw_ece": pm.get("raw_ece"),
                "selective_error": pm["selective_error"],
                "full_universe_recall": pm["full_universe_recall"],
                "aurc": pm.get("aurc"),
                "subject_mean_f1": f1_ci.get("mean"),
                "subject_f1_ci95_low": f1_ci.get("ci_low"),
                "subject_f1_ci95_high": f1_ci.get("ci_high"),
                "subject_mean_pr_auc": pr_ci.get("mean"),
                "subject_pr_auc_ci95_low": pr_ci.get("ci_low"),
                "subject_pr_auc_ci95_high": pr_ci.get("ci_high"),
                "total_gt_episodes": em["total_gt_episodes"],
                "detected_event_count": em["detected_event_count"],
                "missed_model_error_count": em["missed_model_error_count"],
                "uncertain_sensor_loss_count": em["uncertain_sensor_loss_count"],
                "false_event_count": em["false_event_count"],
                "event_recall": em["event_recall"],
                "event_recall_on_observed": em["event_recall_on_observed_episodes"],
                "event_precision": em["event_precision"],
                "subject_mean_event_recall": ev_ci.get("mean"),
                "subject_event_recall_ci95_low": ev_ci.get("ci_low"),
                "subject_event_recall_ci95_high": ev_ci.get("ci_high"),
                "false_alerts_per_total_hour": em["false_alerts_per_total_hour"],
                "false_alerts_per_covered_hour": em["false_alerts_per_covered_hour"],
                "median_detection_delay_ms": em["median_detection_delay_ms"],
                "model_size_bytes": eff.get("model_size_bytes"),
                "mean_inference_latency_ms": eff.get("mean_inference_latency_ms"),
                "p95_inference_latency_ms": eff.get("p95_inference_latency_ms"),
                "mean_numpy_inference_latency_ms": eff.get("mean_numpy_inference_latency_ms"),
                "p95_numpy_inference_latency_ms": eff.get("p95_numpy_inference_latency_ms"),
                "mean_feature_extraction_latency_ms": eff.get("mean_feature_extraction_latency_ms"),
                "end_to_end_single_window_latency_ms": eff.get("end_to_end_single_window_latency_ms"),
                "peak_rss_mb": eff.get("peak_rss_mb"),
                "random_seed": seed,
            }
        )
    return pd.DataFrame.from_records(rows)


def _df_to_html_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p><em>No records available.</em></p>"
    return df.to_html(index=False, classes="data-table", na_rep="N/A", float_format=lambda x: f"{x:.4f}")


def render_html_report(
    exp: LOSOExperimentOutput,
    summary_df: pd.DataFrame,
    run_meta: dict[str, Any],
) -> str:
    """Render a clean, academic-grade self-contained HTML research report."""
    # Select concise display columns for main table
    disp_cols = [
        "strategy_name",
        "coverage_percent",
        "window_precision",
        "window_recall",
        "window_specificity",
        "window_f1",
        "window_pr_auc",
        "aurc",
        "detected_event_count",
        "missed_model_error_count",
        "uncertain_sensor_loss_count",
        "false_alerts_per_total_hour",
    ]
    compact_df = summary_df[[c for c in disp_cols if c in summary_df.columns]]

    # Build severity breakdown rows
    sev_rows: list[dict[str, Any]] = []
    for strat_name, em in exp.event_metrics_by_strategy.items():
        for sev_name, svals in em.get("by_severity", {}).items():
            sev_rows.append(
                {
                    "strategy_name": strat_name,
                    "severity": sev_name,
                    "gt_episodes": svals["total"],
                    "detected": svals["detected"],
                    "missed_model_error": svals["missed_model_error"],
                    "uncertain_sensor_loss": svals["uncertain_sensor_loss"],
                    "event_recall": svals["event_recall"],
                }
            )
    sev_df = pd.DataFrame.from_records(sev_rows)

    eff = exp.efficiency_summary
    cfg_pretty = html.escape(json.dumps(run_meta.get("experiment_config", {}), indent=2))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>FoG-Trust Experiment Report — {html.escape(run_meta['run_id'])}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2.5rem auto; max-width: 1080px; color: #1e293b; line-height: 1.55; padding: 0 1.25rem; background: #ffffff; }}
    h1, h2, h3 {{ color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.3rem; }}
    .notice {{ background: #f8fafc; border-left: 4px solid #1f4e78; padding: 0.9rem 1.1rem; margin: 1.2rem 0; font-size: 0.95rem; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.8rem; margin: 1rem 0; }}
    .meta-card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.75rem 1rem; }}
    .data-table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; margin: 1rem 0; overflow-x: auto; display: block; }}
    .data-table th, .data-table td {{ border: 1px solid #cbd5e1; padding: 0.45rem 0.65rem; text-align: right; white-space: nowrap; }}
    .data-table th {{ background: #eff3f8; text-align: center; font-weight: 600; }}
    .data-table td:first-child, .data-table th:first-child {{ text-align: left; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; }}
    footer {{ margin-top: 2.5rem; font-size: 0.85rem; color: #475569; border-top: 1px solid #e2e8f0; padding-top: 1rem; }}
  </style>
</head>
<body>
  <h1>FoG-Trust: Experimental Evaluation Report</h1>
  <div class="notice">
    <strong>Research Prototype Notice:</strong> FoG-Trust is an offline academic research prototype for retrospective analysis of the public FoG-STAR dataset. It is <strong>not</strong> a medical device, diagnostic tool, or patient-safety service.
  </div>

  <div class="meta-grid">
    <div class="meta-card"><strong>Run ID:</strong><br/>{html.escape(run_meta['run_id'])}</div>
    <div class="meta-card"><strong>Timestamp (UTC):</strong><br/>{html.escape(run_meta['timestamp_utc'])}</div>
    <div class="meta-card"><strong>Model &amp; Sensors:</strong><br/>{html.escape(exp.model_name)} ({html.escape(exp.sensor_config_name)})</div>
    <div class="meta-card"><strong>Validation Split:</strong><br/>22-Subject LOSO (Participant-Disjoint)</div>
    <div class="meta-card"><strong>Model Size / CPU Latency:</strong><br/>{eff.get('model_size_mb', 0):.3f} MB | {eff.get('mean_inference_latency_ms')} ms (p95: {eff.get('p95_inference_latency_ms')} ms)</div>
    <div class="meta-card"><strong>Dataset SHA-256 (prefix):</strong><br/><code>{html.escape(str(run_meta.get('dataset_sha256', ''))[:16])}...</code></div>
  </div>

  <h2>1. Strategy Comparison (Fixed Held-Out Test Universe)</h2>
  <p>All strategies are evaluated across identical Leave-One-Subject-Out (LOSO) participant folds. Window metrics on abstained strategies reflect covered predictions alongside explicit coverage percentage and Area Under the Risk–Coverage Curve (AURC).</p>
  {_df_to_html_table(compact_df)}

  <h2>2. Episode Outcome Breakdown by FoG Severity</h2>
  <p>Ground-truth episodes (n = {len(exp.gt_episodes)}) are categorized into <em>DETECTED</em>, <em>MISSED_MODEL_ERROR</em> (adequate signal quality, model failed), and <em>UNCERTAIN_SENSOR_LOSS</em> (insufficient sensor data prevented evaluation).</p>
  {_df_to_html_table(sev_df)}

  <h2>3. Methodological Limitations &amp; Threats to Validity</h2>
  <ul>
    <li><strong>Small Cohort (n = 22):</strong> 6 of 22 participants exhibit zero FoG episodes; per-subject sensitivity/F1/PR-AUC are marked N/A on those folds while specificity and false alerts per hour remain measured.</li>
    <li><strong>Structured Lab Context:</strong> FoG-STAR records seven scripted tasks rather than multi-day unsupervised home living.</li>
    <li><strong>Protocol Distinction:</strong> This evaluation uses 22-subject LOSO cross-validation rather than the 11/5/6 split used in the original FoG-STAR reference paper.</li>
    <li><strong>Natural vs. Synthetic Loss:</strong> Natural CSV missingness consists of prolonged multi-second outages (10.5–77.6 s); short BLE bursts (100–1000 ms) are evaluated separately in controlled synthetic experiments.</li>
  </ul>

  <h2>4. Reproducibility Metadata &amp; Configuration</h2>
  <pre>{cfg_pretty}</pre>

  <footer>
    <strong>Dataset Attribution:</strong> Borzì, L. et al. (2026), <em>FoG-STAR: Freezing of Gait Severity, Tasks, Activities, and Ratings</em>, Scientific Data 13, 305 (DOI: 10.1038/s41597-026-06645-1; Zenodo DOI: 10.5281/zenodo.17838806; License: CC BY 4.0).
  </footer>
</body>
</html>
"""


def export_experiment_bundle(
    exp: LOSOExperimentOutput,
    output_dir: str | Path,
    experiment_config: dict[str, Any],
    dataset_sha256: str = "",
    seed: int = 42,
    run_id: str | None = None,
) -> Path:
    """Export all CSVs, JSON metadata, and HTML research report to a run directory."""
    rid = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(output_dir) / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_df = build_strategy_summary_dataframe(exp, run_id=rid, seed=seed)
    summary_df.to_csv(run_dir / "metrics_summary.csv", index=False)

    non_empty_folds = [df for df in exp.fold_metrics_by_strategy.values() if not df.empty]
    fold_df = pd.concat(non_empty_folds, ignore_index=True) if non_empty_folds else pd.DataFrame()
    fold_df.insert(0, "run_id", rid)
    fold_df.to_csv(run_dir / "fold_metrics.csv", index=False)

    win_df = pd.concat(list(exp.predictions_by_strategy.values()), ignore_index=True)
    win_df.insert(0, "run_id", rid)
    win_df.to_csv(run_dir / "window_predictions.csv", index=False)

    ev_frames = []
    for strat_name, edf in exp.pred_events_by_strategy.items():
        if not edf.empty:
            tmp = edf.copy()
            tmp.insert(0, "strategy_name", strat_name)
            tmp.insert(0, "run_id", rid)
            ev_frames.append(tmp)
    ev_all = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame()
    ev_all.to_csv(run_dir / "event_predictions.csv", index=False)

    gt_frames = []
    for strat_name, gdf in exp.gt_event_eval_by_strategy.items():
        if not gdf.empty:
            tmp = gdf.copy()
            tmp.insert(0, "strategy_name", strat_name)
            tmp.insert(0, "run_id", rid)
            gt_frames.append(tmp)
    gt_all = pd.concat(gt_frames, ignore_index=True) if gt_frames else pd.DataFrame()
    gt_all.to_csv(run_dir / "gt_event_attribution.csv", index=False)

    exp.fold_thresholds.to_csv(run_dir / "fold_thresholds.csv", index=False)

    run_meta = {
        "run_id": rid,
        "dataset_sha256": dataset_sha256,
        "random_seed": seed,
        "model_name": exp.model_name,
        "sensor_config": exp.sensor_config_name,
        "sensor_columns": exp.sensor_columns,
        "efficiency": exp.efficiency_summary,
        "bootstrap_cis": exp.bootstrap_cis_by_strategy,
        "event_metrics": exp.event_metrics_by_strategy,
        "pooled_metrics": exp.pooled_metrics_by_strategy,
        "actual_runtime_config": exp.actual_runtime_config,
        "experiment_config": experiment_config,
        **collect_runtime_metadata(),
    }
    with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    html_content = render_html_report(exp, summary_df, run_meta)
    (run_dir / "research_report.html").write_text(html_content, encoding="utf-8")

    return run_dir
