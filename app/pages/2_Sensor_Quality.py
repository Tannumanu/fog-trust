"""Page 3 — Sensor Quality Monitor."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from fogtrust.reporting.ui_helpers import get_config, load_cached_sensor_data, load_saved_audit, render_sidebar_status
from fogtrust.data.schema import IMU_POSITIONS, IMU_SENSORS, TASK_LABELS
from fogtrust.quality.gap_detection import detect_missing_runs
from fogtrust.reporting.plots import (
    plot_cross_node_correlation_heatmap,
    plot_sensor_signal_with_annotations,
)

st.set_page_config(page_title="Sensor Quality Monitor — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Sensor Quality & BLE Dropout Monitor")
st.caption("Inspect raw IMU waveforms, natural BLE dropouts (`NaN`), and cross-node co-failure patterns.")

df, _, errors = load_cached_sensor_data(cfg["dataset"]["sensor_csv"])
if df is None:
    st.error("Load FoG-STAR first. " + " ".join(errors))
    st.stop()

audit = load_saved_audit(cfg["reporting"]["audit_json"])

col_a, col_b, col_c, col_d = st.columns(4)
subj = col_a.selectbox("Subject ID", sorted(df["subjectID"].unique().tolist()))
df_s = df[df["subjectID"] == subj]
sess = col_b.selectbox("Session ID", sorted(df_s["sessionID"].unique().tolist()))
df_ss = df_s[df_s["sessionID"] == sess]
task = col_c.selectbox(
    "Task ID",
    sorted(df_ss["taskID"].unique().tolist()),
    format_func=lambda t: f"{t}: {TASK_LABELS.get(int(t), 'Task')}",
)
pos = col_d.selectbox("IMU Position", list(IMU_POSITIONS))

mod = st.radio("Modality", options=["acc", "gyro"], horizontal=True)
channels = [f"{pos}_{mod}_{ax}" for ax in ("x", "y", "z")]

df_trial = df_ss[df_ss["taskID"] == task].sort_values("timestamp")
unit_scale = 1000.0 if cfg["dataset"].get("timestamp_unit", "seconds") == "seconds" else 1.0

c_m1, c_m2, c_m3 = st.columns(3)
miss_pct = float(df_trial[channels].isna().any(axis=1).mean() * 100.0) if not df_trial.empty else 0.0
fog_pct = float((df_trial["fog"] == 1).mean() * 100.0) if not df_trial.empty else 0.0
c_m1.metric("Trial Samples", f"{len(df_trial):,}")
c_m2.metric(f"{pos}_{mod} Missing (%)", f"{miss_pct:.2f}%")
c_m3.metric("Trial FoG (%)", f"{fog_pct:.2f}%")

fig_sig = plot_sensor_signal_with_annotations(
    df_trial,
    channels=channels,
    unit_scale_to_ms=unit_scale,
    title=f"Subject {subj} | Session {sess} | Task {task} — {pos}_{mod} (Measured Raw Signal)",
)
st.plotly_chart(fig_sig, use_container_width=True)

st.markdown("### Cohort-Wide Sensor Availability & Cross-Node Coupling")
if audit:
    sm = audit["missingness"]["stream_matrices"]
    c1, c2 = st.columns(2)
    with c1:
        node_rows = [
            {"Position": p, **vals} for p, vals in sm["within_node_stats"].items()
        ]
        st.dataframe(pd.DataFrame(node_rows), use_container_width=True)
        # Gap duration histogram from audit buckets
        b = audit["missingness"]["overall_stream_gap_summary"].get("duration_buckets", {})
        if b:
            b_df = pd.DataFrame({"Gap Bucket": list(b.keys()), "Count": list(b.values())})
            st.plotly_chart(px.bar(b_df, x="Gap Bucket", y="Count", title="Observed Natural Gap Duration Buckets"), use_container_width=True)
    with c2:
        st.plotly_chart(
            plot_cross_node_correlation_heatmap(sm["cross_node_phi_correlation"]),
            use_container_width=True,
        )
else:
    rep_cols = [f"{p}_{s}_x" for p in IMU_POSITIONS for s in IMU_SENSORS if f"{p}_{s}_x" in df_trial.columns]
    trial_gaps = detect_missing_runs(df_trial, columns=rep_cols, expected_hz=float(cfg["dataset"]["expected_sampling_hz"]), unit_scale_to_ms=unit_scale)
    st.dataframe(trial_gaps, use_container_width=True)
