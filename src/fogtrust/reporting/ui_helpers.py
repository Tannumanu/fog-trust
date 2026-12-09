"""Shared Streamlit UI helpers, cached loaders, and disclaimers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from fogtrust.data.loader import load_clinical_data, load_sensor_data
from fogtrust.utils.config import load_config

DISCLAIMER_TEXT = (
    "Research prototype only — not a medical device, diagnostic system, "
    "treatment tool, or patient-safety service."
)


@st.cache_resource
def get_config() -> dict[str, Any]:
    return load_config("configs/default.yaml")


@st.cache_data(show_spinner="Loading FoG-STAR sensor_data.csv...")
def load_cached_sensor_data(path: str) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    p = Path(path)
    if not p.exists():
        return None, [], [f"File not found: {p}"]
    df, res = load_sensor_data(p)
    if not res.is_valid:
        return None, res.warnings, res.errors
    return df, res.warnings, []


@st.cache_data
def load_cached_clinical_data(path: str) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    df, res = load_clinical_data(p)
    return df if res.is_valid else None


def load_saved_audit(audit_json_path: str | Path) -> dict[str, Any] | None:
    p = Path(audit_json_path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_saved_runs(results_dir: str | Path = "results/runs") -> list[Path]:
    root = Path(results_dir)
    if not root.exists():
        return []
    runs = [d for d in root.iterdir() if d.is_dir() and (d / "metrics_summary.csv").exists()]
    return sorted(runs, key=lambda d: d.stat().st_mtime, reverse=True)


def render_sidebar_status(cfg: dict[str, Any]) -> None:
    """Render consistent sidebar header, dataset status, and academic disclaimer."""
    st.sidebar.markdown("## FoG-Trust")
    st.sidebar.caption("Quality-Aware & Failure-Tolerant FoG Research Workbench")

    sensor_path = Path(st.session_state.get("sensor_csv_path", cfg["dataset"]["sensor_csv"]))
    if sensor_path.exists():
        st.sidebar.success("Dataset status: FoG-STAR loaded locally")
    else:
        st.sidebar.warning("Dataset status: FoG-STAR not found locally")

    runs = list_saved_runs(Path(cfg["reporting"]["results_dir"]) / "runs")
    st.sidebar.info(f"Saved LOSO runs: {len(runs)}")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Disclaimer:** {DISCLAIMER_TEXT}")
