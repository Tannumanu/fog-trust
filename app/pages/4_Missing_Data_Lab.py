"""Page 5 — Failure & Missing-Data Lab."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fogtrust.reporting.ui_helpers import get_config, load_cached_sensor_data, render_sidebar_status
from fogtrust.data.schema import IMU_POSITIONS, get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.evaluation.event_metrics import EventEvalConfig
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.imputation import bounded_short_gap_interpolate
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.reporting.export import export_experiment_bundle
from fogtrust.reporting.plots import plot_sensor_signal_with_annotations
from fogtrust.robustness.synthetic_dropout import (
    SyntheticDropoutSpec,
    apply_empirical_dropout_replay,
    apply_markov_burst_dropout,
)
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed

st.set_page_config(page_title="Missing-Data Lab — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Failure & Missing-Data Simulation Lab")
st.warning(
    "**Natural vs. Synthetic Separation:** Controlled dropout scenarios generated here are **SYNTHETIC** stress tests "
    "and are tagged `synthetic_` in all saved exports. Never conflate them with natural FoG-STAR BLE dropouts."
)

df_raw, _, errors = load_cached_sensor_data(cfg["dataset"]["sensor_csv"])
if df_raw is None:
    st.error("Load FoG-STAR first. " + " ".join(errors))
    st.stop()

col1, col2, col3, col4 = st.columns(4)
sim_method = col1.selectbox("Simulation Method", ["Method B: Markov Burst", "Method A: Empirical Dropout Replay"])
burst_ms = col2.select_slider("Mean Burst Duration (ms)", options=[100, 250, 500, 1000], value=250)
drop_rate = col3.slider("Target Dropout Rate", min_value=0.05, max_value=0.50, value=0.15, step=0.05)
short_gap_ms = col4.slider("Bounded Interpolation Limit (ms)", min_value=0, max_value=500, value=100, step=50)

co_drop = st.checkbox("Preserve empirical ankleL → back co-failure coupling (80%)", value=True)

st.markdown("### Signal-Level Preview: Clean vs. Synthetic Burst vs. Bounded Interpolation")
subj_preview = st.selectbox("Preview Subject (pick a clean subject like 1, 2, or 3)", sorted(df_raw["subjectID"].unique().tolist()))
df_sub = df_raw[df_raw["subjectID"] == subj_preview].copy()
task_preview = st.selectbox("Preview Task", sorted(df_sub["taskID"].unique().tolist()))
df_trial = df_sub[df_sub["taskID"] == task_preview].sort_values("timestamp")
pos_preview = st.selectbox("Preview IMU Position", list(IMU_POSITIONS))
preview_cols = [f"{pos_preview}_acc_x", f"{pos_preview}_gyro_x"]

if sim_method.startswith("Method B"):
    spec = SyntheticDropoutSpec(
        method="markov_burst",
        mean_burst_ms=float(burst_ms),
        target_dropout_rate=float(drop_rate),
        correlate_ankleL_back=bool(co_drop),
        expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
        seed=42,
    )
    df_corr, sim_meta = apply_markov_burst_dropout(df_trial, spec=spec)
else:
    # Pool masks strictly from OTHER subjects
    df_pool = df_raw[df_raw["subjectID"] != subj_preview]
    df_corr, sim_meta = apply_empirical_dropout_replay(df_trial, df_pool, seed=42)

df_interp, interp_mask = bounded_short_gap_interpolate(
    df_corr,
    sensor_columns=preview_cols,
    short_gap_limit_ms=float(short_gap_ms),
    expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
)

unit_scale = 1000.0 if cfg["dataset"].get("timestamp_unit", "seconds") == "seconds" else 1.0
fig_preview = plot_sensor_signal_with_annotations(
    df_corr,
    channels=[preview_cols[0]],
    unit_scale_to_ms=unit_scale,
    title=f"[SYNTHETIC STRESS TEST] Subject {subj_preview} Task {task_preview} — {preview_cols[0]} ({sim_meta['method']})",
    df_interpolated=df_interp,
    interp_mask_df=interp_mask,
)
st.plotly_chart(fig_preview, use_container_width=True)
st.caption(
    f"Orange circles show samples reconstructed by bounded interpolation (≤ {short_gap_ms} ms); "
    "longer gaps remain unrecovered `NaN` so the Trust Gate flags `SENSOR_DROPOUT`."
)

st.markdown("### Run Controlled Synthetic Burst LOSO Stress Test")
st.caption(
    "Applies the selected synthetic dropout cleanly to held-out participants and compares Strategies A, B, and D."
)
if st.button("Run Synthetic Stress-Test LOSO (Random Forest, All 4 IMUs)"):
    seed = int(cfg["model"]["random_state"])
    set_global_seed(seed)
    sensor_cols = get_sensor_columns_for_positions(df_raw.columns)
    m_cfg = cfg["model"]
    w_cfg = cfg["windowing"]
    ev_cfg = cfg["event_evaluation"]
    q_cfg = cfg["quality"]

    if sim_method.startswith("Method B"):
        spec_all = SyntheticDropoutSpec(
            method="markov_burst",
            mean_burst_ms=float(burst_ms),
            target_dropout_rate=float(drop_rate),
            correlate_ankleL_back=bool(co_drop),
            expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
            seed=seed,
        )
        tag = f"synthetic_markov_{int(burst_ms)}ms_r{int(drop_rate*100)}"
    else:
        spec_all = SyntheticDropoutSpec(
            method="empirical_replay",
            expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
            seed=seed,
        )
        tag = "synthetic_empirical_replay"

    prog = st.progress(0.0, text="Running held-out-only synthetic LOSO stress test...")
    exp = run_loso_experiment(
        df_raw=df_raw,
        sensor_columns=sensor_cols,
        sensor_config_name=f"all_4_imus_{tag}",
        model_cfg=ModelConfig(
            name=str(m_cfg.get("name", "random_forest")),
            n_estimators=int(m_cfg["n_estimators"]),
            max_depth=m_cfg.get("max_depth"),
            min_samples_leaf=int(m_cfg.get("min_samples_leaf", 2)),
            class_weight=m_cfg.get("class_weight"),
            inner_cv_splits=int(m_cfg.get("inner_cv_splits", 5)),
            random_state=seed,
            n_jobs=int(m_cfg.get("n_jobs", -1)),
        ),
        window_spec=WindowSpec(
            window_seconds=float(w_cfg["window_seconds"]),
            stride_seconds=float(w_cfg["stride_seconds"]),
            expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
            fog_fraction_threshold=float(w_cfg["fog_fraction_threshold"]),
            unit_scale_to_ms=unit_scale,
        ),
        quality_cfg=QualityConfig(
            minimum_usable_channels=min(int(q_cfg["minimum_usable_channels"]), len(sensor_cols)),
            short_gap_limit_ms=float(short_gap_ms),
        ),
        event_cfg=EventEvalConfig(
            merge_gap_seconds=float(ev_cfg["merge_gap_seconds"]),
            min_episode_seconds=float(ev_cfg["min_episode_seconds"]),
            max_uncertain_bridge_ms=float(ev_cfg["max_uncertain_bridge_ms"]),
            overlap_threshold=float(ev_cfg["overlap_threshold"]),
            min_consecutive_fog_windows=int(ev_cfg.get("min_consecutive_fog_windows", 1)),
        ),
        progress_callback=lambda idx, tot, subj: prog.progress(
            idx / max(1, tot), text=f"Synthetic LOSO Fold {idx}/{tot} (Subject {subj})"
        ),
        test_corruption_spec=spec_all,
    )
    run_dir = export_experiment_bundle(
        exp=exp,
        output_dir=Path(cfg["reporting"]["results_dir"]) / "runs",
        experiment_config=cfg,
        dataset_sha256=compute_sha256(cfg["dataset"]["sensor_csv"]),
        seed=seed,
        run_id=tag,
    )
    st.session_state["active_experiment"] = exp
    st.success(f"Synthetic stress test saved to `{run_dir.name}`! View it in **Reliability & Results**.")
