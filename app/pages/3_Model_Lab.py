"""Page 4 — Model Lab (Patient-Independent LOSO Evaluation)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from fogtrust.reporting.ui_helpers import get_config, load_cached_sensor_data, render_sidebar_status
from fogtrust.data.schema import get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import run_loso_experiment
from fogtrust.evaluation.event_metrics import EventEvalConfig
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.reporting.export import export_experiment_bundle
from fogtrust.reporting.plots import plot_confusion_matrix
from fogtrust.robustness.hierarchical_routing import run_hierarchical_routing_loso
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed

st.set_page_config(page_title="Model Lab — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Model Lab — Leakage-Controlled LOSO Evaluation")
st.caption("Train and evaluate lightweight classifiers with strict Leave-One-Subject-Out (LOSO) separation.")

df_raw, _, errors = load_cached_sensor_data(cfg["dataset"]["sensor_csv"])
if df_raw is None:
    st.error("Load FoG-STAR first. " + " ".join(errors))
    st.stop()

c1, c2, c3 = st.columns(3)
model_options = ["random_forest", "hist_gb", "logistic_regression", "dummy"]
default_model = str(cfg["model"].get("name", "random_forest")).lower().strip()
default_model_idx = model_options.index(default_model) if default_model in model_options else 0
model_name = c1.selectbox("Baseline Model", model_options, index=default_model_idx)
sensor_configs = ["hierarchical_4_imu_tiers", *list(cfg["sensor_configurations"].keys())]
sensor_cfg_name = c2.selectbox("Sensor Configuration / Routing", sensor_configs)
fog_frac = c3.select_slider(
    "Window FoG Fraction Threshold",
    options=[0.10, 0.25, 0.50],
    value=float(cfg["windowing"]["fog_fraction_threshold"]),
)

c4, c5, c6 = st.columns(3)
win_sec = c4.number_input("Window Duration (s)", min_value=1.0, max_value=5.0, value=float(cfg["windowing"]["window_seconds"]), step=0.5)
stride_sec = c5.number_input("Stride (s)", min_value=0.25, max_value=2.0, value=float(cfg["windowing"]["stride_seconds"]), step=0.25)
short_gap_ms = c6.number_input("Short-Gap Interp Limit (ms)", min_value=0.0, max_value=1000.0, value=float(cfg["quality"]["short_gap_limit_ms"]), step=50.0)

st.info("Primary evaluation protocol is locked to **22-Subject Leave-One-Subject-Out (LOSO)** (`subjectID`-grouped). Calibration & thresholds fit strictly on training folds.")

if st.button("Run 22-Subject LOSO Evaluation", type="primary"):
    seed = int(cfg["model"]["random_state"])
    set_global_seed(seed)

    unit_scale = 1000.0 if cfg["dataset"].get("timestamp_unit", "seconds") == "seconds" else 1.0
    wspec = WindowSpec(
        window_seconds=float(win_sec),
        stride_seconds=float(stride_sec),
        expected_hz=float(cfg["dataset"]["expected_sampling_hz"]),
        fog_fraction_threshold=float(fog_frac),
        unit_scale_to_ms=unit_scale,
    )
    ecfg = EventEvalConfig(
        merge_gap_seconds=float(cfg["event_evaluation"]["merge_gap_seconds"]),
        min_episode_seconds=float(cfg["event_evaluation"]["min_episode_seconds"]),
        max_uncertain_bridge_ms=float(cfg["event_evaluation"]["max_uncertain_bridge_ms"]),
        overlap_threshold=float(cfg["event_evaluation"]["overlap_threshold"]),
        min_consecutive_fog_windows=int(cfg["event_evaluation"].get("min_consecutive_fog_windows", 1)),
    )
    mcfg = ModelConfig(
        name=model_name,
        random_state=seed,
        n_estimators=int(cfg["model"]["n_estimators"]),
        max_depth=cfg["model"].get("max_depth"),
        min_samples_leaf=int(cfg["model"].get("min_samples_leaf", 2)),
        class_weight=cfg["model"].get("class_weight"),
        calibration_method=str(cfg["model"].get("calibration_method", "sigmoid")),
        inner_cv_splits=int(cfg["model"].get("inner_cv_splits", 5)),
        n_jobs=int(cfg["model"].get("n_jobs", -1)),
    )

    prog = st.progress(0.0, text="Preparing windows and features...")

    def _on_fold(idx: int, tot: int, subj: int) -> None:
        prog.progress(idx / max(1, tot), text=f"LOSO Fold {idx}/{tot} — Held-out Subject {subj}")

    if sensor_cfg_name == "hierarchical_4_imu_tiers":
        qcfg = QualityConfig(
            minimum_usable_channels=int(cfg["quality"]["minimum_usable_channels"]),
            short_gap_limit_ms=float(short_gap_ms),
        )
        exp = run_hierarchical_routing_loso(
            df_raw=df_raw,
            model_cfg=mcfg,
            window_spec=wspec,
            quality_cfg=qcfg,
            event_cfg=ecfg,
            progress_callback=_on_fold,
        )
    else:
        positions = cfg["sensor_configurations"][sensor_cfg_name]
        if sensor_cfg_name == "reference_ankleL_gyro":
            sensor_cols = get_sensor_columns_for_positions(df_raw.columns, positions=["ankleL"], sensors=["gyro"])
        else:
            sensor_cols = get_sensor_columns_for_positions(df_raw.columns, positions=positions)

        qcfg = QualityConfig(
            minimum_usable_channels=min(int(cfg["quality"]["minimum_usable_channels"]), len(sensor_cols)),
            short_gap_limit_ms=float(short_gap_ms),
        )
        exp = run_loso_experiment(
            df_raw=df_raw,
            sensor_columns=sensor_cols,
            sensor_config_name=sensor_cfg_name,
            model_cfg=mcfg,
            window_spec=wspec,
            quality_cfg=qcfg,
            event_cfg=ecfg,
            enable_calibration=(model_name != "dummy"),
            tune_thresholds=(model_name != "dummy"),
            progress_callback=_on_fold,
        )
    prog.progress(1.0, text="Exporting reproducible run bundle...")

    sha = compute_sha256(cfg["dataset"]["sensor_csv"])
    run_dir = export_experiment_bundle(
        exp=exp,
        output_dir=Path(cfg["reporting"]["results_dir"]) / "runs",
        experiment_config=cfg,
        dataset_sha256=sha,
        seed=seed,
    )
    st.session_state["active_experiment"] = exp
    st.session_state["active_run_dir"] = str(run_dir)
    st.success(f"LOSO evaluation complete! Saved bundle to `{run_dir.name}`.")

if "active_experiment" in st.session_state:
    exp = st.session_state["active_experiment"]
    st.markdown("### Active Run Strategy Summary")
    rows = []
    for sname, pm in exp.pooled_metrics_by_strategy.items():
        em = exp.event_metrics_by_strategy[sname]
        rows.append(
            {
                "Strategy": sname,
                "Coverage (%)": pm["coverage_percent"],
                "Precision": pm["precision"],
                "Recall": pm["recall"],
                "Specificity": pm["specificity"],
                "F1": pm["f1"],
                "PR-AUC": pm["pr_auc"],
                "AURC": pm.get("aurc"),
                "Event Recall": em["event_recall"],
                "Missed (Model)": em["missed_model_error_count"],
                "Uncertain (Sensor)": em["uncertain_sensor_loss_count"],
                "False Alerts / hr": em["false_alerts_per_total_hour"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    strat_pick = st.selectbox("Inspect Fold Details & Confusion Matrix", list(exp.pooled_metrics_by_strategy.keys()))
    pm_sel = exp.pooled_metrics_by_strategy[strat_pick]
    c_l, c_r = st.columns(2)
    with c_l:
        st.plotly_chart(
            plot_confusion_matrix(pm_sel["tn"], pm_sel["fp"], pm_sel["fn"], pm_sel["tp"]),
            use_container_width=True,
        )
    with c_r:
        eff = exp.efficiency_summary
        st.metric("Serialized Model Size", f"{eff['model_size_mb']} MB")
        st.metric("Mean CPU Single-Window Latency", f"{eff['mean_inference_latency_ms']} ms")
        st.metric("p95 CPU Single-Window Latency", f"{eff['p95_inference_latency_ms']} ms")
    st.dataframe(exp.fold_metrics_by_strategy[strat_pick], use_container_width=True)
