"""Page 6 — Reliability, Risk-Coverage & Synchronized 3-Track Episode Replay."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from fogtrust.reporting.ui_helpers import (
    get_config,
    list_saved_runs,
    load_cached_sensor_data,
    render_sidebar_status,
)
from fogtrust.data.schema import TASK_LABELS
from fogtrust.evaluation.coverage_risk import compute_risk_coverage_curve, paired_wilcoxon_comparison
from fogtrust.reporting.plots import (
    plot_confusion_matrix,
    plot_risk_coverage_curves,
    plot_three_track_episode_replay,
)

st.set_page_config(page_title="Reliability & Results — FoG-Trust", layout="wide")
cfg = get_config()
render_sidebar_status(cfg)

st.title("Reliability, Risk–Coverage & Episode Replay")
st.caption("Compare strategies on a fixed evaluation universe and inspect individual FoG episodes across 3 synchronized tracks.")

runs = list_saved_runs(Path(cfg["reporting"]["results_dir"]) / "runs")
if not runs:
    st.warning("No saved LOSO experiment runs found yet. Run `scripts/run_baseline.py` or use **Model Lab**.")
    st.stop()

run_names = [r.name for r in runs]
selected_run_name = st.selectbox("Select Saved Experiment Run", run_names)
run_dir = Path(cfg["reporting"]["results_dir"]) / "runs" / selected_run_name

summary_df = pd.read_csv(run_dir / "metrics_summary.csv")
fold_df = pd.read_csv(run_dir / "fold_metrics.csv")
wp_path = run_dir / "window_predictions.csv"
win_preds = pd.read_csv(wp_path) if wp_path.exists() else pd.DataFrame()
gt_eval = pd.read_csv(run_dir / "gt_event_attribution.csv")

st.markdown("### 1. Strategy Comparison Table (Fixed Test Universe)")
disp_cols = [
    "strategy_name",
    "coverage_percent",
    "abstained_sensor_dropout",
    "abstained_ambiguous_motion",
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
st.dataframe(summary_df[[c for c in disp_cols if c in summary_df.columns]], use_container_width=True)

# Risk-Coverage Curve across strategies in this run (using fold-calibrated median threshold)
thr_path = run_dir / "fold_thresholds.csv"
med_thr = 0.5
ft_df = pd.DataFrame()
if thr_path.exists():
    ft_df = pd.read_csv(thr_path)
    if "decision_threshold" in ft_df.columns and not ft_df.empty:
        med_thr = float(ft_df["decision_threshold"].median())

_STRATEGY_RANKING_MODE = {
    "strategy_a_observed_only": "quality_only",
    "strategy_b_short_gap_interp": "confidence_only",
    "strategy_c_hierarchical_fallback": "confidence_only",
    "strategy_d_trust_gate": "trust_2d",
    "strategy_cd_fallback_plus_trust_gate": "trust_2d",
}

rc_dict = {}
if not win_preds.empty:
    for sname, sgrp in win_preds.groupby("handling_strategy"):
        sname_str = str(sname)
        probs_col = (
            sgrp["unmasked_probability"].to_numpy(dtype=float)
            if "unmasked_probability" in sgrp.columns
            else sgrp["predicted_probability"].to_numpy(dtype=float)
        )
        thr_col = (
            sgrp["decision_threshold"].to_numpy(dtype=float)
            if "decision_threshold" in sgrp.columns
            else med_thr
        )
        q_col = (
            sgrp["tier_quality_score"].to_numpy(dtype=float)
            if (sname_str.startswith("strategy_c") and "tier_quality_score" in sgrp.columns)
            else sgrp["sensor_quality_score"].to_numpy(dtype=float)
        )
        rej_mask = (
            sgrp["dropout_abstained"].to_numpy(dtype=bool)
            if "dropout_abstained" in sgrp.columns
            else (sgrp["abstention_reason"].to_numpy() == "SENSOR_DROPOUT")
        )
        raw_miss_col = (
            sgrp["raw_missing_fraction"].to_numpy(dtype=float)
            if "raw_missing_fraction" in sgrp.columns
            else None
        )
        rc_df, aurc = compute_risk_coverage_curve(
            y_true=sgrp["y_fog"].to_numpy(),
            probs=probs_col,
            quality_scores=q_col,
            quality_states=sgrp["sensor_quality_state"].to_numpy(),
            decision_threshold=thr_col,
            ranking_mode=_STRATEGY_RANKING_MODE.get(sname_str, "trust_2d"),
            quality_gate_reject_mask=rej_mask,
            raw_missing_fraction=raw_miss_col,
        )
        rc_dict[sname_str] = (rc_df, aurc)

if rc_dict:
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(plot_risk_coverage_curves(rc_dict), use_container_width=True)
    with col_b:
        strat_pick = st.selectbox("Confusion Matrix Strategy", sorted(win_preds["handling_strategy"].unique().tolist()))
        sub_w = win_preds[(win_preds["handling_strategy"] == strat_pick) & (~win_preds["is_abstained"])]
        if not sub_w.empty:
            tn = int(((sub_w["y_fog"] == 0) & (sub_w["y_pred"] == 0)).sum())
            fp = int(((sub_w["y_fog"] == 0) & (sub_w["y_pred"] == 1)).sum())
            fn = int(((sub_w["y_fog"] == 1) & (sub_w["y_pred"] == 0)).sum())
            tp = int(((sub_w["y_fog"] == 1) & (sub_w["y_pred"] == 1)).sum())
            st.plotly_chart(plot_confusion_matrix(tn, fp, fn, tp, title=f"Covered Windows — {strat_pick}"), use_container_width=True)
else:
    st.info(
        "`window_predictions.csv` is not present locally (`169.25 MB` across 19 runs; distributed in the v1.0 release archive). "
        "Extract the release archive into `results/runs/` or re-run the experiment to view Risk–Coverage curves, Confusion Matrix, Episode Replay, and Tier Usage."
    )
    strat_opts = sorted(summary_df["strategy_name"].astype(str).unique().tolist())
    strat_pick = st.selectbox("Inspect Strategy (Summary / Per-Subject View)", strat_opts)

st.markdown("### 2. Episode Outcome Attribution by FoG Severity (Shuffling / Trembling / Akinesia)")
if not gt_eval.empty and "outcome" in gt_eval.columns:
    sev_agg = (
        gt_eval.groupby(["strategy_name", "severity_name", "outcome"])
        .size()
        .reset_index(name="episode_count")
    )
    fig_sev = px.bar(
        sev_agg,
        x="severity_name",
        y="episode_count",
        color="outcome",
        facet_col="strategy_name",
        barmode="stack",
        title="Ground-Truth FoG Episodes: Detected vs. Missed (Model Error) vs. Uncertain (Sensor Loss)",
        color_discrete_map={
            "DETECTED": "#16a34a",
            "MISSED_MODEL_ERROR": "#dc2626",
            "UNCERTAIN_SENSOR_LOSS": "#64748b",
        },
    )
    fig_sev.for_each_annotation(
        lambda a: a.update(text=a.text.split("=")[-1].replace("strategy_", "").replace("_", " "))
    )
    st.plotly_chart(fig_sev, use_container_width=True)

st.markdown("### 3. Per-Participant Performance & Paired Statistical Check")
f_strat = fold_df[fold_df["strategy_name"] == strat_pick]
fig_subj = px.bar(
    f_strat,
    x="subjectID",
    y=["f1", "specificity", "coverage_percent"],
    barmode="group",
    title=f"Per-Subject LOSO Breakdown — {strat_pick} (Zero-FoG subjects show specificity only)",
)
st.plotly_chart(fig_subj, use_container_width=True)

strategies_avail = sorted(fold_df["strategy_name"].unique().tolist())
if len(strategies_avail) >= 2:
    c_w1, c_w2, c_w3 = st.columns(3)
    sa = c_w1.selectbox("Strategy A (baseline)", strategies_avail, index=0)
    sb = c_w2.selectbox("Strategy B (comparator)", strategies_avail, index=min(1, len(strategies_avail) - 1))
    metric_w = c_w3.selectbox("Metric for Paired Wilcoxon", ["f1", "pr_auc", "balanced_accuracy", "coverage_percent", "event_recall"])
    w_res = paired_wilcoxon_comparison(
        fold_df[fold_df["strategy_name"] == sa],
        fold_df[fold_df["strategy_name"] == sb],
        metric_col=metric_w,
    )
    st.caption(
        f"Paired Wilcoxon signed-rank across {w_res['n_paired']} evaluable subjects "
        f"(caution: small n ≤ 22): median Δ({sb} − {sa}) = **{w_res['median_diff_b_minus_a']}**, p = **{w_res['p_value']}**"
    )

st.markdown("### 4. Synchronized 3-Track Episode Replay")
df_raw, _, _ = load_cached_sensor_data(cfg["dataset"]["sensor_csv"])
if df_raw is not None and not win_preds.empty:
    r1, r2, r3, r4 = st.columns(4)
    subj_r = r1.selectbox("Replay Subject", sorted(win_preds["subjectID"].unique().tolist()))
    sub_df_w = win_preds[(win_preds["subjectID"] == subj_r) & (win_preds["handling_strategy"] == strat_pick)]
    sess_r = r2.selectbox("Replay Session", sorted(sub_df_w["sessionID"].unique().tolist()))
    sub_df_ws = sub_df_w[sub_df_w["sessionID"] == sess_r]
    task_r = r3.selectbox(
        "Replay Task",
        sorted(sub_df_ws["taskID"].unique().tolist()),
        format_func=lambda t: f"{t}: {TASK_LABELS.get(int(t), 'Task')}",
    )
    channel_r = r4.selectbox(
        "Signal Channel",
        ["ankleL_gyro_y", "ankleL_acc_x", "ankleR_gyro_y", "back_gyro_y", "wrist_acc_x"],
    )

    trial_raw = df_raw[
        (df_raw["subjectID"] == subj_r) & (df_raw["sessionID"] == sess_r) & (df_raw["taskID"] == task_r)
    ].sort_values("timestamp")
    trial_preds = sub_df_ws[sub_df_ws["taskID"] == task_r].sort_values("window_start_ms")
    unit_scale = 1000.0 if cfg["dataset"].get("timestamp_unit", "seconds") == "seconds" else 1.0

    # Track 2 parity: display tier_quality_score for hierarchical routing and the subject's fold-tuned threshold
    replay_preds = trial_preds.copy()
    is_hierarchical_strat = strat_pick.startswith("strategy_c")
    uses_tier_quality = (
        is_hierarchical_strat
        and "tier_quality_score" in replay_preds.columns
        and replay_preds["tier_quality_score"].notna().any()
    )
    if uses_tier_quality:
        replay_preds["sensor_quality_score"] = replay_preds["tier_quality_score"]

    fold_q_thr: float | None = None
    if "quality_threshold" in replay_preds.columns and replay_preds["quality_threshold"].notna().any():
        fold_q_thr = float(replay_preds["quality_threshold"].dropna().iloc[0])
    elif not ft_df.empty and {"held_out_subject", "quality_abstention_threshold"}.issubset(ft_df.columns):
        sub_ft = ft_df[ft_df["held_out_subject"] == subj_r]
        if not sub_ft.empty and pd.notna(sub_ft["quality_abstention_threshold"].iloc[0]):
            fold_q_thr = float(sub_ft["quality_abstention_threshold"].iloc[0])
    if fold_q_thr is None:
        fold_q_thr = float(cfg["quality"].get("abstention_threshold") or 55.0)

    is_quality_gated = strat_pick in {"strategy_d_trust_gate", "strategy_cd_fallback_plus_trust_gate"}
    fig_replay = plot_three_track_episode_replay(
        df_trial=trial_raw,
        trial_preds=replay_preds,
        channel=channel_r,
        unit_scale_to_ms=unit_scale,
        quality_threshold=fold_q_thr,
        title=f"Episode Replay — Subject {subj_r} | Session {sess_r} | Task {task_r} ({strat_pick})",
    )
    if uses_tier_quality:
        fig_replay.update_traces(name="Tier Quality Score", selector={"name": "Quality Score"})
    gate_label = (
        f"Fold Quality Gate ({fold_q_thr:.0f})"
        if is_quality_gated
        else f"Fold Quality Ref ({fold_q_thr:.0f}, un-gated in {strat_pick})"
    )
    fig_replay.for_each_annotation(
        lambda a: (
            a.update(text="Track 2: Active Tier Quality Score (0–100) & Available IMUs")
            if (uses_tier_quality and a.text == "Track 2: Window Sensor Quality Score (0–100) & Available IMUs")
            else (a.update(text=gate_label) if a.text.startswith("Quality Gate (") else a)
        )
    )
    st.plotly_chart(fig_replay, use_container_width=True)
    quality_basis = (
        "`tier_quality_score` (routed IMU subset quality)"
        if uses_tier_quality
        else "`sensor_quality_score` (global window quality)"
    )
    gate_note = (
        f"active fold-tuned quality gate = `{fold_q_thr:.1f}`"
        if is_quality_gated
        else f"reference fold-tuned Trust Gate threshold = `{fold_q_thr:.1f}` (not applied as a score cutoff in `{strat_pick}`)"
    )
    st.caption(f"Track 2 displays {quality_basis} for Subject `{subj_r}` with {gate_note}.")
elif win_preds.empty:
    st.info("Episode Replay requires `window_predictions.csv` (from the v1.0 release archive or a fresh experiment run).")
else:
    st.info("Episode Replay Track 1 requires `data/raw/FoG-STAR/sensor_data.csv` (run `python scripts/download_fog_star.py`).")

if not win_preds.empty and "fallback_tier_used" in win_preds.columns:
    st.markdown("### 5. Hierarchical Sensor-Subset Fallback Routing Usage")
    tier_counts = (
        win_preds[win_preds["handling_strategy"] == strat_pick]["fallback_tier_used"]
        .value_counts()
        .reset_index()
    )
    tier_counts.columns = ["Fallback Tier", "Windows"]
    st.plotly_chart(
        px.bar(tier_counts, x="Fallback Tier", y="Windows", title="Dynamic Routing Tier Counts"),
        use_container_width=True,
    )

imp_csv = run_dir / "permutation_importance.csv"
if imp_csv.exists():
    st.markdown("### 6. Global Explainability — LOSO Permutation Feature Importance")
    st.caption("Computed strictly on held-out folds (averaged across subjects with both classes). Reflects global model reliance, not patient-level causality.")
    imp_df = pd.read_csv(imp_csv).head(15)
    st.plotly_chart(
        px.bar(
            imp_df.sort_values("importance_mean", ascending=True),
            x="importance_mean",
            y="feature",
            error_x="importance_std",
            orientation="h",
            title="Top 15 Features by Held-Out Permutation Importance (Balanced Accuracy)",
        ),
        use_container_width=True,
    )
