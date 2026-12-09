"""Page 7 — Report & Reproducible Artifact Export."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from fogtrust.reporting.ui_helpers import get_config, list_saved_runs, render_sidebar_status

st.set_page_config(page_title="Report Export — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Research Report & Reproducible Artifact Export")
st.caption("Download CSV predictions, fold metrics, audit files, run metadata, and self-contained HTML research reports.")

runs = list_saved_runs(Path(cfg["reporting"]["results_dir"]) / "runs")
if not runs:
    st.warning("No saved runs available yet.")
    st.stop()

run_names = [r.name for r in runs]
sel_name = st.selectbox("Select Run Bundle to Export", run_names)
run_dir = Path(cfg["reporting"]["results_dir"]) / "runs" / sel_name

files_to_offer = [
    ("research_report.html", "text/html"),
    ("metrics_summary.csv", "text/csv"),
    ("fold_metrics.csv", "text/csv"),
    ("fold_thresholds.csv", "text/csv"),
    ("window_predictions.csv", "text/csv"),
    ("event_predictions.csv", "text/csv"),
    ("gt_event_attribution.csv", "text/csv"),
    ("run_metadata.json", "application/json"),
]

cols = st.columns(2)
for idx, (fname, mime) in enumerate(files_to_offer):
    fpath = run_dir / fname
    if fpath.exists():
        cols[idx % 2].download_button(
            label=f"Download {fname}",
            data=fpath.read_bytes(),
            file_name=f"{sel_name}_{fname}",
            mime=mime,
            key=f"dl_{sel_name}_{fname}",
            use_container_width=True,
        )

audit_json = Path(cfg["reporting"]["audit_json"])
if audit_json.exists():
    st.download_button(
        label="Download data_audit.json",
        data=audit_json.read_bytes(),
        file_name="data_audit.json",
        mime="application/json",
    )

html_path = run_dir / "research_report.html"
if html_path.exists():
    st.markdown("### HTML Research Report Preview")
    components.html(html_path.read_text(encoding="utf-8"), height=750, scrolling=True)
