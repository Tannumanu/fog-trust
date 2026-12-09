"""FoG-Trust — Overview (Page 1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fogtrust.reporting.ui_helpers import (
    DISCLAIMER_TEXT,
    get_config,
    list_saved_runs,
    load_saved_audit,
    render_sidebar_status,
)

st.set_page_config(
    page_title="FoG-Trust — Overview",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg = get_config()
render_sidebar_status(cfg)

st.title("FoG-Trust: Quality-Aware Freezing-of-Gait Research Workbench")
st.caption(
    "Retrospective research tool analyzing how wearable BLE packet drops affect "
    "Parkinson's Freezing-of-Gait detection under patient-independent LOSO evaluation."
)
st.warning(f"**Research Prototype Notice:** {DISCLAIMER_TEXT}")

audit = load_saved_audit(cfg["reporting"]["audit_json"])

col1, col2, col3, col4, col5 = st.columns(5)
if audit:
    c = audit["counts"]
    ep = audit["labels_and_episodes"]["episodes"]
    col1.metric("Participants", c["subjects"])
    col2.metric("Trials (subj×sess×task)", c["unique_trials_subject_session_task"])
    col3.metric("IMU Positions", "4 (24 ch)")
    col4.metric("Annotated FoG Episodes", ep["total_episodes"])
    col5.metric("FoG Samples", f"{c['fog_sample_pct']:.2f}%")
else:
    col1.metric("Participants", "N/A")
    col2.metric("Trials", "N/A")
    col3.metric("IMU Positions", "4")
    col4.metric("FoG Episodes", "Run Audit")
    col5.metric("FoG Samples", "N/A")

st.markdown("### Key Audit Highlights (FoG-STAR)")
if audit:
    sm = audit["missingness"]["stream_matrices"]
    ts = audit["timestamps"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Observed BLE Missingness & Timestamp Verification**")
        st.write(
            f"- Verified `sensor_data.csv` shape: `{audit['schema']['row_count']:,}` × `{audit['schema']['column_count']}`\n"
            f"- Timestamp unit detected: **`{ts['detected_timestamp_unit']}`** (`median dt = {ts['median_dt_ms']} ms`, `60.0 Hz`)\n"
            f"- Natural NaN runs: **`{audit['missingness']['overall_stream_gap_summary']['total_gap_runs']}`** multi-second macro-outages "
            f"(`10.5 s – 77.6 s`; `0.0% <= 100 ms` in synchronized CSV)\n"
            f"- Simultaneous node availability: `84.75%` all 4 IMUs, `15.25%` 1–3 nodes degraded, **`0.00%` all 4 nodes missing**"
        )
    with c2:
        st.markdown("**Cross-Node Failure Structure & Severity Distribution**")
        phi_lb = sm["cross_node_phi_correlation"]["ankleL"]["back"]
        sev = audit["labels_and_episodes"]["episodes"].get("by_dominant_severity", {})
        st.write(
            f"- `ankleL`–`back` failure correlation: **$\\phi = {phi_lb:.3f}$** (while `wrist` fails nearly independently)\n"
            f"- FoG episodes (`101` across `16` subjects; `6` subjects have `0` FoG): "
            f"`Akinesia={sev.get('Akinesia', 0)}`, `Trembling={sev.get('Trembling', 0)}`, `Shuffling={sev.get('Shuffling', 0)}`\n"
            f"- Missingness during FoG vs. non-FoG: `{audit['missingness']['missing_vs_fog_state']['any_sensor_missing_during_fog_pct']:.2f}%` "
            f"vs. `{audit['missingness']['missing_vs_fog_state']['any_sensor_missing_during_no_fog_pct']:.2f}%`"
        )
else:
    st.info("Run `python scripts/run_data_audit.py` or inspect Dataset Explorer to generate `results/data_audit.json`.")

st.markdown("### Most Recent Saved LOSO Experiments")
runs = list_saved_runs(Path(cfg["reporting"]["results_dir"]) / "runs")
if runs:
    summary_frames = []
    for rdir in runs[:5]:
        df_s = pd.read_csv(rdir / "metrics_summary.csv")
        summary_frames.append(df_s)
    combined = pd.concat(summary_frames, ignore_index=True)
    show_cols = [
        "run_id",
        "model_name",
        "sensor_config",
        "strategy_name",
        "coverage_percent",
        "window_f1",
        "window_pr_auc",
        "aurc",
        "event_recall",
        "missed_model_error_count",
        "uncertain_sensor_loss_count",
        "false_alerts_per_total_hour",
    ]
    st.dataframe(combined[[c for c in show_cols if c in combined.columns]], use_container_width=True)
else:
    st.info("No saved LOSO runs yet. Visit **Model Lab** or run `python scripts/run_baseline.py`.")
