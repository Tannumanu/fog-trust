"""Page 2 — Dataset Explorer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fogtrust.reporting.ui_helpers import (
    get_config,
    load_cached_clinical_data,
    load_cached_sensor_data,
    load_saved_audit,
    render_sidebar_status,
)
from fogtrust.data.audit import format_audit_markdown, run_dataset_audit
from fogtrust.data.loader import load_clinical_data, load_sensor_data

st.set_page_config(page_title="Dataset Explorer — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Dataset Explorer & Schema Validation")
st.caption("Inspect FoG-STAR sensor recordings, clinical metadata, and reproducible data audit statistics.")

mode = st.radio(
    "Data source",
    options=["Use local FoG-STAR files (configs/default.yaml)", "Upload custom sensor CSV"],
    horizontal=True,
)

df_sensor: pd.DataFrame | None = None
if mode.startswith("Use local"):
    path_str = st.text_input("Sensor CSV path", value=cfg["dataset"]["sensor_csv"])
    st.session_state["sensor_csv_path"] = path_str
    df_sensor, warnings, errors = load_cached_sensor_data(path_str)
    for w in warnings:
        st.warning(w)
    for e in errors:
        st.error(e)
else:
    uploaded = st.file_uploader("Upload sensor_data.csv", type=["csv"])
    if uploaded is not None:
        try:
            df_tmp, res = load_sensor_data(uploaded)
            if not res.is_valid:
                st.error("Schema validation failed: " + " | ".join(res.errors))
            else:
                df_sensor = df_tmp
                for w in res.warnings:
                    st.warning(w)
        except Exception as exc:  # pragma: no cover - defensive UI guard
            st.error(f"Could not parse uploaded CSV: {exc}")

if df_sensor is not None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(df_sensor):,}")
    c2.metric("Columns", df_sensor.shape[1])
    c3.metric("Subjects", int(df_sensor["subjectID"].nunique()))
    c4.metric("FoG Samples", f"{int((df_sensor['fog'] == 1).sum()):,}")
    c5.metric("FoG Rate", f"{df_sensor['fog'].mean()*100:.2f}%")

    tab1, tab2, tab3, tab4 = st.tabs(["Columns & Types", "Sample Rows", "Clinical Metadata", "Audit Report"])
    with tab1:
        col_df = pd.DataFrame(
            {
                "column": df_sensor.columns,
                "dtype": [str(t) for t in df_sensor.dtypes],
                "missing_count": [int(df_sensor[c].isna().sum()) for c in df_sensor.columns],
                "missing_pct": [round(float(df_sensor[c].isna().mean() * 100.0), 3) for c in df_sensor.columns],
            }
        )
        st.dataframe(col_df, use_container_width=True)
    with tab2:
        st.dataframe(df_sensor.head(100), use_container_width=True)
    with tab3:
        clin_path = Path(cfg["dataset"]["clinical_csv"])
        clin_df = load_cached_clinical_data(str(clin_path))
        if clin_df is not None:
            st.caption(
                f"Displayed for cohort description only ({len(clin_df)} participants); "
                "strictly excluded from FoG prediction inputs."
            )
            st.dataframe(clin_df, use_container_width=True)
        elif clin_path.exists():
            _, clin_res = load_clinical_data(clin_path)
            st.error("Clinical metadata failed schema validation: " + " | ".join(clin_res.errors))
        else:
            st.info("`clinical_data.csv` not found locally.")
    with tab4:
        audit = load_saved_audit(cfg["reporting"]["audit_json"])
        if audit is not None:
            md_txt = format_audit_markdown(audit)
            st.download_button(
                "Download data_audit_report.md",
                data=md_txt,
                file_name="data_audit_report.md",
                mime="text/markdown",
            )
            st.markdown(md_txt)
        elif st.button("Compute Data Audit Now"):
            with st.spinner("Auditing dataset..."):
                fresh = run_dataset_audit(cfg["dataset"]["sensor_csv"], cfg["dataset"]["clinical_csv"])
                st.markdown(format_audit_markdown(fresh))
