"""Generate publication-quality static figures (docs/figures/) and standalone PDFs (docs/pdf/)
strictly from verified frozen v1.0 FoG-STAR outputs.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as po
from PIL import Image
from plotly.subplots import make_subplots

from fogtrust.evaluation.coverage_risk import compute_risk_coverage_curve


def _find_edge_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError("Could not locate Microsoft Edge or Chrome executable for headless rendering.")


def _render_plotly_to_png(
    fig: go.Figure,
    out_png: Path,
    edge_exe: str,
    width: int = 1280,
    height: int = 760,
    scale: int = 2,
) -> None:
    """Render a Plotly figure cleanly using offline Plotly.js + headless Chromium screenshot."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(width=width, height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
    chart_div = po.plot(
        fig,
        include_plotlyjs=False,
        output_type="div",
        config={"staticPlot": True, "displayModeBar": False},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        js_path = tmp / "plotly.min.js"
        js_path.write_text(po.get_plotlyjs(), encoding="utf-8")
        html_path = tmp / "figure.html"
        raw_png = tmp / "raw.png"
        doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<style>html,body{margin:0;padding:0;background:#fff;overflow:hidden;}</style>"
            "<script src='plotly.min.js'></script></head>"
            f"<body>{chart_div}</body></html>"
        )
        html_path.write_text(doc, encoding="utf-8")
        subprocess.run(
            [
                edge_exe,
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--force-device-scale-factor={scale}",
                "--virtual-time-budget=4000",
                f"--window-size={width},{height}",
                f"--screenshot={raw_png}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(raw_png) as img:
            img.save(out_png, format="PNG", optimize=True)


def build_fig1_episode_replay_case_study() -> go.Figure:
    """Figure 1: Real natural BLE macro-outage (Subj 4, Sess 1, Task 1) showing 4-IMU dropout vs Hier C+D rescue."""
    df_raw = pd.read_csv("data/raw/FoG-STAR/sensor_data.csv")
    t_df = df_raw[(df_raw["subjectID"] == 4) & (df_raw["sessionID"] == 1) & (df_raw["taskID"] == 1)].sort_values("timestamp")
    t0 = float(t_df["timestamp"].iloc[0])
    t_sec = t_df["timestamp"].to_numpy(dtype=float) - t0

    # Downsample cleanly for crisp SVG vector plotting while preserving the exact NaN outage jump
    step = 2
    t_p = t_sec[::step]
    ankle_sig = t_df["ankleL_gyro_y"].to_numpy(dtype=float)[::step]
    back_sig = t_df["back_gyro_y"].to_numpy(dtype=float)[::step]

    wp_4imu = pd.read_csv("results/runs/stage1_random_forest_all_4_imus/window_predictions.csv")
    p4 = wp_4imu[
        (wp_4imu["subjectID"] == 4)
        & (wp_4imu["sessionID"] == 1)
        & (wp_4imu["taskID"] == 1)
        & (wp_4imu["handling_strategy"] == "strategy_d_trust_gate")
    ].sort_values("window_start_ms")

    wp_hier = pd.read_csv("results/runs/stage2_hierarchical_routing_rf/window_predictions.csv")
    ph = wp_hier[
        (wp_hier["subjectID"] == 4)
        & (wp_hier["sessionID"] == 1)
        & (wp_hier["taskID"] == 1)
        & (wp_hier["handling_strategy"] == "strategy_cd_fallback_plus_trust_gate")
    ].sort_values("window_start_ms")

    t_w4 = ((p4["window_start_ms"].to_numpy() + p4["window_end_ms"].to_numpy()) * 0.5) / 1000.0 - t0
    t_wh = ((ph["window_start_ms"].to_numpy() + ph["window_end_ms"].to_numpy()) * 0.5) / 1000.0 - t0

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.36, 0.28, 0.36],
        subplot_titles=(
            "Track 1: Raw 60 Hz Gyro Signals — Natural 52.9 s BLE Macro-Outage on Back/Wrist (51.7–104.5 s)",
            "Track 2: Global 4-IMU Quality Score vs. Routed Hierarchical Tier Quality Score (0–100)",
            "Track 3: GT Shuffling FoG (#25, 93.5–99.7 s) vs. 4-IMU D Abstention & Hierarchical C+D Rescue",
        ),
    )

    # Track 1: surviving ankleL vs failing back IMU
    fig.add_trace(
        go.Scatter(x=t_p, y=ankle_sig, mode="lines", name="ankleL_gyro_y (streaming)", line={"color": "#1d4ed8", "width": 1.4}, connectgaps=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_p, y=back_sig, mode="lines", name="back_gyro_y (drops at 51.7 s)", line={"color": "#dc2626", "width": 1.3}, connectgaps=False),
        row=1,
        col=1,
    )

    # Track 2: global vs tier quality + fold thresholds
    fig.add_trace(
        go.Scatter(x=t_w4, y=p4["sensor_quality_score"].to_numpy(), mode="lines", name="Global 4-IMU Quality (D)", line={"color": "#d97706", "width": 2.2}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_wh, y=ph["tier_quality_score"].to_numpy(), mode="lines", name="Routed Tier Quality (Hier C+D: dual_ankle)", line={"color": "#0f766e", "width": 2.2, "dash": "dot"}),
        row=2,
        col=1,
    )
    q_thr_4imu = float(p4["quality_threshold"].dropna().iloc[0])
    fig.add_hline(y=q_thr_4imu, line_dash="dash", line_color="#92400e", annotation_text=f"Fold Quality Gate ({q_thr_4imu:.0f})", row=2, col=1)

    # Track 3: Calibrated P(FoG) & 3-state labels for both strategies
    fig.add_trace(
        go.Scatter(x=t_w4, y=p4["predicted_probability"].to_numpy(dtype=float), mode="lines", name="4-IMU D Calibrated P(FoG)", line={"color": "#94a3b8", "width": 2.0}, connectgaps=False),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_wh, y=ph["predicted_probability"].to_numpy(dtype=float), mode="lines", name="Hier C+D Calibrated P(FoG)", line={"color": "#2563eb", "width": 2.2}, connectgaps=False),
        row=3,
        col=1,
    )

    # Outcome markers on Track 3
    drop4 = p4["predicted_label"].to_numpy() == "ABSTAINED — SENSOR DROPOUT"
    fog_h = ph["predicted_label"].to_numpy() == "FOG"
    amb_h = ph["predicted_label"].to_numpy() == "ABSTAINED — AMBIGUOUS MOTION"
    fig.add_trace(
        go.Scatter(x=t_w4[drop4], y=np.full(drop4.sum(), 1.07), mode="markers", name="4-IMU D: SENSOR DROPOUT", marker={"color": "#64748b", "size": 6, "symbol": "x"}),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_wh[fog_h], y=np.full(fog_h.sum(), 1.15), mode="markers", name="Hier C+D: Predicted FOG (Rescued)", marker={"color": "#16a34a", "size": 7, "symbol": "square"}),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_wh[amb_h], y=np.full(amb_h.sum(), 0.99), mode="markers", name="Hier C+D: AMBIGUOUS MOTION", marker={"color": "#f59e0b", "size": 6, "symbol": "diamond"}),
        row=3,
        col=1,
    )

    # Shade GT FoG intervals cleanly across all 3 tracks (only annotate Track 3 so Tracks 1-2 never render default 'new text')
    fog_arr = t_df["fog"].to_numpy() == 1
    padded = np.concatenate(([False], fog_arr, [False]))
    ch = np.diff(padded.astype(np.int8))
    starts, ends = np.where(ch == 1)[0], np.where(ch == -1)[0]
    for s_i, e_i in zip(starts, ends):
        x0, x1 = float(t_sec[s_i]), float(t_sec[e_i - 1])
        lbl = "GT FoG #25 (in outage)" if x0 > 50 else "GT FoG #26"
        for r in (1, 2):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(220, 38, 38, 0.14)",
                line_width=1,
                line_color="rgba(220, 38, 38, 0.45)",
                row=r,
                col=1,
            )
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(220, 38, 38, 0.14)",
            line_width=1,
            line_color="rgba(220, 38, 38, 0.45)",
            row=3,
            col=1,
        )
        fig.add_annotation(
            x=x0,
            y=1.28,
            text=lbl,
            showarrow=False,
            font={"size": 10, "color": "#991b1b"},
            bgcolor="rgba(255,255,255,0.85)",
            xanchor="left",
            row=3,
            col=1,
        )
    # Outage shaded interval on Track 1 & 2
    fig.add_vrect(
        x0=51.65,
        x1=104.53,
        fillcolor="rgba(100, 116, 139, 0.08)",
        line_width=0,
        annotation_text="Natural back + wrist NaN outage (52.9 s)",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.add_vrect(
        x0=51.65,
        x1=104.53,
        fillcolor="rgba(100, 116, 139, 0.08)",
        line_width=0,
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Gyro (deg/s)", row=1, col=1)
    fig.update_yaxes(title_text="Quality (0–100)", range=[40, 108], row=2, col=1)
    fig.update_yaxes(title_text="P(FoG) / State", range=[-0.05, 1.34], row=3, col=1)
    fig.update_xaxes(title_text="Elapsed trial time (seconds) — FoG-STAR Subject 4, Session 1, Task 1 (Timed Up-and-Go)", row=3, col=1)
    fig.update_layout(
        title=dict(text="<b>Figure 1. Synchronized 3-Track Episode Replay During Natural Multi-Node BLE Dropout</b>", x=0.02, y=0.98, font={"size": 16}),
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "size": 11, "color": "#0f172a"},
        margin=dict(l=65, r=25, t=65, b=105),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font={"size": 10}),
    )
    return fig


def build_fig2_risk_coverage_aurc() -> go.Figure:
    """Figure 2: Side-by-side Risk-Coverage curves for Clean Natural vs Held-Out Empirical Replay."""
    specs = [
        ("Clean Natural FoG-STAR", "stage1_random_forest_all_4_imus", "strategy_a_observed_only", "quality_only", "4-IMU A (Observed)", "#64748b", "dash"),
        ("Clean Natural FoG-STAR", "stage1_random_forest_all_4_imus", "strategy_b_short_gap_interp", "confidence_only", "4-IMU B (Bounded Interp)", "#2563eb", "dot"),
        ("Clean Natural FoG-STAR", "stage1_random_forest_all_4_imus", "strategy_d_trust_gate", "trust_2d", "4-IMU D (2D Trust Gate)", "#16a34a", "solid"),
        ("Clean Natural FoG-STAR", "stage1_logistic_regression_all_4_imus", "strategy_b_short_gap_interp", "confidence_only", "LogReg B (Linear Baseline)", "#dc2626", "dashdot"),
        ("Held-Out Empirical Replay (32.6% miss)", "stage2_synthetic_empirical_replay", "strategy_a_observed_only", "quality_only", "4-IMU A (Collapse 9.4% cov)", "#64748b", "dash"),
        ("Held-Out Empirical Replay (32.6% miss)", "stage2_synthetic_empirical_replay", "strategy_b_short_gap_interp", "confidence_only", "4-IMU B (Degraded F1=0.452)", "#2563eb", "dot"),
        ("Held-Out Empirical Replay (32.6% miss)", "stage2_synthetic_empirical_replay", "strategy_d_trust_gate", "trust_2d", "4-IMU D (60.4% cov)", "#d97706", "solid"),
        ("Held-Out Empirical Replay (32.6% miss)", "stage2_hierarchical_synthetic_empirical_replay", "strategy_cd_fallback_plus_trust_gate", "trust_2d", "Hier C+D (80.1% cov, 0 SensLoss)", "#0f766e", "solid"),
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.09,
        subplot_titles=(
            "A. Clean / Natural FoG-STAR (22-Subject LOSO)",
            "B. Held-Out Empirical Multi-Node Replay (32.59% Missingness)",
        ),
    )

    loaded: dict[str, pd.DataFrame] = {}
    for panel, rid, strat, mode, label, color, dash in specs:
        if rid not in loaded:
            loaded[rid] = pd.read_csv(f"results/runs/{rid}/window_predictions.csv")
        df_s = loaded[rid][loaded[rid]["handling_strategy"] == strat]
        q_col = (
            df_s["tier_quality_score"].to_numpy(dtype=float)
            if strat.startswith("strategy_c") and "tier_quality_score" in df_s.columns
            else df_s["sensor_quality_score"].to_numpy(dtype=float)
        )
        rc_df, aurc = compute_risk_coverage_curve(
            y_true=df_s["y_fog"].to_numpy(),
            probs=df_s["unmasked_probability"].to_numpy(dtype=float),
            quality_scores=q_col,
            quality_states=df_s["sensor_quality_state"].to_numpy(),
            decision_threshold=df_s["decision_threshold"].to_numpy(dtype=float),
            ranking_mode=mode,
            quality_gate_reject_mask=df_s["dropout_abstained"].to_numpy(dtype=bool),
            raw_missing_fraction=df_s["raw_missing_fraction"].to_numpy(dtype=float),
        )
        col_idx = 1 if panel.startswith("Clean") else 2
        fig.add_trace(
            go.Scatter(
                x=rc_df["coverage"] * 100.0,
                y=rc_df["risk"] * 100.0,
                mode="lines+markers",
                name=f"{label} (AURC={aurc:.4f})",
                line={"color": color, "width": 2.3, "dash": dash},
                marker={"size": 5},
                legendgroup=f"col{col_idx}",
            ),
            row=1,
            col=col_idx,
        )

    fig.update_xaxes(title_text="Prediction Coverage (%)", range=[5, 102], row=1, col=1)
    fig.update_xaxes(title_text="Prediction Coverage (%)", range=[5, 102], row=1, col=2)
    fig.update_yaxes(title_text="Selective Window Error (%)", range=[0, 38], row=1, col=1)
    fig.update_yaxes(title_text="Selective Window Error (%)", range=[0, 38], row=1, col=2)
    fig.update_layout(
        title=dict(text="<b>Figure 2. Selective Risk–Coverage Curves (AURC) Across Natural and Empirical Replay Regimes</b>", x=0.02, y=0.97, font={"size": 15}),
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "size": 11, "color": "#0f172a"},
        margin=dict(l=60, r=25, t=75, b=130),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, font={"size": 10}),
    )
    return fig


def build_fig3_ble_failure_anatomy() -> go.Figure:
    """Figure 3: Cross-node Phi correlation matrix & within-node missingness asymmetry from data_audit.json."""
    audit = json.loads(Path("results/data_audit.json").read_text(encoding="utf-8"))
    sm = audit["missingness"]["stream_matrices"]
    phi = sm["cross_node_phi_correlation"]
    nodes = ["ankleL", "ankleR", "back", "wrist"]
    z = [[phi[r][c] for c in nodes] for r in nodes]
    text = [[f"{phi[r][c]:.3f}" for c in nodes] for r in nodes]

    within = sm["within_node_stats"]
    acc_miss = [within[n]["acc_missing_pct"] for n in nodes]
    gyro_miss = [within[n]["gyro_missing_pct"] for n in nodes]
    any_miss = [within[n]["any_channel_missing_pct"] for n in nodes]

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=(
            "A. Cross-Node BLE Failure Correlation (Phi Coefficient)",
            "B. Per-IMU Channel & Modality Missingness (% of 329,027 Samples)",
        ),
    )

    fig.add_trace(
        go.Heatmap(
            z=z,
            x=nodes,
            y=nodes,
            text=text,
            texttemplate="<b>%{text}</b>",
            textfont={"size": 12},
            zmin=-0.1,
            zmax=1.0,
            colorscale="Teal",
            colorbar={"title": "Phi", "x": 0.44, "len": 0.85},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Accelerometer Missing (%)", x=nodes, y=acc_miss, marker_color="#1d4ed8", text=[f"{v:.2f}%" for v in acc_miss], textposition="outside"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="Gyroscope Missing (%)", x=nodes, y=gyro_miss, marker_color="#0f766e", text=[f"{v:.2f}%" for v in gyro_miss], textposition="outside"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="Any Channel Missing (%)", x=nodes, y=any_miss, marker_color="#d97706", text=[f"{v:.2f}%" for v in any_miss], textposition="outside"),
        row=1,
        col=2,
    )

    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text="Missing Samples (%)", range=[0, 10.5], row=1, col=2)
    fig.update_layout(
        barmode="group",
        title=dict(text="<b>Figure 3. Empirical BLE Failure Anatomy of FoG-STAR (177 Contiguous NaN Runs: 10.52–77.62 s)</b>", x=0.02, y=0.97, font={"size": 15}),
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "size": 11, "color": "#0f172a"},
        margin=dict(l=60, r=25, t=75, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="right", x=1.0),
    )
    return fig


def build_fig4_outage_rescue_and_efficiency() -> go.Figure:
    """Figure 4: Empirical Replay Event Attribution (by Severity) + Single-Window CPU Latency Budget."""
    gt_4 = pd.read_csv("results/runs/stage2_synthetic_empirical_replay/gt_event_attribution.csv")
    gt_h = pd.read_csv("results/runs/stage2_hierarchical_synthetic_empirical_replay/gt_event_attribution.csv")
    d4 = gt_4[gt_4["strategy_name"] == "strategy_d_trust_gate"]
    dh = gt_h[gt_h["strategy_name"] == "strategy_cd_fallback_plus_trust_gate"]

    sevs = ["Akinesia", "Trembling", "Shuffling"]
    cats = []
    det_vals, err_vals, sl_vals = [], [], []
    for label, sub in [("4-IMU D", d4), ("Hier C+D", dh)]:
        for sv in sevs:
            ssub = sub[sub["severity_name"] == sv]
            cats.append(f"{sv}<br>({label})")
            det_vals.append(int((ssub["outcome"] == "DETECTED").sum()))
            err_vals.append(int((ssub["outcome"] == "MISSED_MODEL_ERROR").sum()))
            sl_vals.append(int((ssub["outcome"] == "UNCERTAIN_SENSOR_LOSS").sum()))

    ms_all = pd.read_csv("results/post_audit_all_metrics.csv")
    lat_runs = [
        ("LogReg (0.03 MB)", "stage1_logistic_regression_all_4_imus"),
        ("HistGB (0.29 MB)", "stage1_hist_gb_all_4_imus"),
        ("RF 4-IMU (5.50 MB)", "stage1_random_forest_all_4_imus"),
        ("Hier RF (43.68 MB)", "stage2_hierarchical_routing_rf"),
        ("Single-Gyro RF (8.31 MB)", "stage2_ref_ankleL_gyro_rf"),
    ]
    m_labels, inf_ms, feat_ms = [], [], []
    for lbl, rid in lat_runs:
        row = ms_all[ms_all["run_id"] == rid].iloc[0]
        m_labels.append(lbl)
        inf_ms.append(float(row["mean_numpy_inference_latency_ms"]))
        feat_ms.append(float(row["mean_feature_extraction_latency_ms"]))

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=(
            "A. Empirical Replay Attribution (101 GT Episodes)",
            "B. Single-Window CPU Latency Decomposition (24-ch vs 3-ch)",
        ),
    )

    fig.add_trace(go.Bar(name="Detected", x=cats, y=det_vals, marker_color="#16a34a", text=det_vals, textposition="inside"), row=1, col=1)
    fig.add_trace(go.Bar(name="Missed (Model Error)", x=cats, y=err_vals, marker_color="#dc2626", text=err_vals, textposition="inside"), row=1, col=1)
    fig.add_trace(go.Bar(name="Uncertain (Sensor Loss)", x=cats, y=sl_vals, marker_color="#64748b", text=sl_vals, textposition="inside"), row=1, col=1)

    fig.add_trace(
        go.Bar(name="Feature Extraction (ms)", x=m_labels, y=feat_ms, marker_color="#2563eb", text=[f"{v:.2f}" for v in feat_ms], textposition="inside"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="NumPy Classifier Inference (ms)", x=m_labels, y=inf_ms, marker_color="#f59e0b", text=[f"{v:.2f}" for v in inf_ms], textposition="inside"),
        row=1,
        col=2,
    )
    fig.add_hline(y=10.0, line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig.add_annotation(
        x="LogReg (0.03 MB)",
        y=10.1,
        ax="LogReg (0.03 MB)",
        ay=16.5,
        axref="x2",
        ayref="y2",
        xref="x2",
        yref="y2",
        text="<b>10 ms Target</b><br>(Not Met by 4-IMU E2E)",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#dc2626",
        font={"size": 10, "color": "#b91c1c"},
        bgcolor="rgba(255,255,255,0.92)",
        bordercolor="#fecaca",
        borderpad=3,
    )

    fig.update_yaxes(title_text="Ground-Truth FoG Episodes", range=[0, 42], row=1, col=1)
    fig.update_yaxes(title_text="Mean Single-Window CPU Latency (ms)", range=[0, 27], row=1, col=2)
    fig.update_layout(
        barmode="stack",
        title=dict(text="<b>Figure 4. Held-Out Multi-Node Rescue (0/101 Sensor Loss) & CPU Latency Bottleneck</b>", x=0.02, y=0.97, font={"size": 15}),
        template="plotly_white",
        font={"family": "Segoe UI, Arial, sans-serif", "size": 10.5, "color": "#0f172a"},
        margin=dict(l=60, r=25, t=75, b=115),
        legend=dict(orientation="h", yanchor="top", y=-0.21, xanchor="left", x=0, font={"size": 10}),
    )
    return fig


def _inline_md_to_html(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    # Render clean academic Unicode for common LaTeX tokens present in the frozen Markdown docs
    replacements = {
        r"$\phi$": "&phi;",
        r"$\phi": "&phi;",
        r"\le": "&le;",
        r"$\Delta$": "&Delta;",
        r"$\rho$": "&rho;",
        r"$n$": "<em>n</em>",
        r"$p$": "<em>p</em>",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Handle generic inline math spans cleanly (strip $ delimiters while preserving symbols)
    def _math_span(m: re.Match[str]) -> str:
        inner = m.group(1)
        inner = inner.replace(r"\phi", "&phi;").replace(r"\le", "&le;").replace(r"\rho", "&rho;")
        return f"<span class='math'>{inner}</span>"
    s = re.sub(r"\$([^$]+)\$", _math_span, s)
    return s


def _markdown_to_html_body(md_text: str, figure_inserts: dict[str, str] | None = None) -> str:
    """Convert headings, blockquotes, lists, and GitHub Markdown tables cleanly to print HTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    in_ul = in_ol = in_bq = in_table = False
    fig_map = figure_inserts or {}

    def close_blocks() -> None:
        nonlocal in_ul, in_ol, in_bq, in_table
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False
        if in_bq:
            out.append("</blockquote>")
            in_bq = False
        if in_table:
            out.append("</tbody></table></div>")
            in_table = False

    i = 0
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s:
            close_blocks()
            i += 1
            continue
        if s == "---":
            close_blocks()
            out.append("<hr/>")
            i += 1
            continue
        if s.startswith("# "):
            close_blocks()
            out.append(f"<h1>{_inline_md_to_html(s[2:])}</h1>")
        elif s.startswith("## "):
            close_blocks()
            title_txt = s[3:]
            out.append(f"<h2>{_inline_md_to_html(title_txt)}</h2>")
            for key, fig_html in fig_map.items():
                if key in title_txt:
                    out.append(fig_html)
        elif s.startswith("### "):
            close_blocks()
            title_txt = s[4:]
            out.append(f"<h3>{_inline_md_to_html(title_txt)}</h3>")
            for key, fig_html in fig_map.items():
                if key in title_txt:
                    out.append(fig_html)
        elif s.startswith("> "):
            if in_ul or in_ol or in_table:
                close_blocks()
            if not in_bq:
                out.append("<blockquote>")
                in_bq = True
            out.append(f"<div>{_inline_md_to_html(s[2:])}</div>")
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            close_blocks()
            headers = [c.strip() for c in s.strip("|").split("|")]
            aligns = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            is_wide = len(headers) >= 12
            tbl_cls = "wide-table" if is_wide else "std-table"
            out.append(f"<div class='table-wrap'><table class='{tbl_cls}'><thead><tr>")
            for idx, hcell in enumerate(headers):
                al = "right" if (idx < len(aligns) and aligns[idx].endswith(":")) else "left"
                out.append(f"<th style='text-align:{al}'>{_inline_md_to_html(hcell)}</th>")
            out.append("</tr></thead><tbody>")
            in_table = True
            i += 2
            continue
        elif in_table and s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            out.append("<tr>")
            for c in cells:
                out.append(f"<td>{_inline_md_to_html(c)}</td>")
            out.append("</tr>")
        elif s.startswith("- "):
            if in_ol or in_bq or in_table:
                close_blocks()
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md_to_html(s[2:])}</li>")
        elif re.match(r"^\d+\.\s+", s):
            if in_ul or in_bq or in_table:
                close_blocks()
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            stripped = re.sub(r"^\d+\.\s+", "", s)
            out.append(f"<li>{_inline_md_to_html(stripped)}</li>")
        else:
            close_blocks()
            out.append(f"<p>{_inline_md_to_html(s)}</p>")
        i += 1

    close_blocks()
    return "\n".join(out)


def build_pdfs(edge_exe: str) -> dict[str, int]:
    pdf_dir = Path("docs/pdf")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    # 1. Supervisor 1-page PDF (Letter Portrait, strict 1 page)
    sup_md = Path("docs/supervisor_one_pager.md").read_text(encoding="utf-8")
    sup_body = _markdown_to_html_body(sup_md)
    sup_css = """
        @page { size: letter portrait; margin: 0.52in; }
        body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 9.8pt; line-height: 1.4; color: #1e293b; margin: 0; }
        h1 { font-size: 14.5pt; color: #0f172a; margin: 0 0 6pt 0; border-bottom: 2px solid #1f4e78; padding-bottom: 4pt; }
        h2 { font-size: 11pt; color: #1f4e78; margin: 8pt 0 3pt 0; border-bottom: 1px solid #cbd5e1; padding-bottom: 2pt; }
        blockquote { margin: 0 0 7pt 0; padding: 5pt 8pt; background: #f8fafc; border-left: 3pt solid #1f4e78; font-size: 8.8pt; color: #334155; }
        ul, ol { margin: 2pt 0 6pt 0; padding-left: 16pt; }
        li { margin-bottom: 3pt; }
        code { font-family: Consolas, monospace; font-size: 8.4pt; background: #f1f5f9; padding: 0.5pt 2.5pt; border-radius: 2pt; }
        p { margin: 7pt 0 0 0; font-size: 8.6pt; color: #475569; border-top: 1px solid #e2e8f0; padding-top: 5pt; }
        .math { font-style: italic; }
    """
    sup_pdf = pdf_dir / "supervisor_one_pager.pdf"
    with tempfile.TemporaryDirectory() as tmpdir:
        html_p = Path(tmpdir) / "supervisor_one_pager.html"
        html_p.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{sup_css}</style></head><body>{sup_body}</body></html>", encoding="utf-8")
        subprocess.run([edge_exe, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={sup_pdf.resolve()}", html_p.as_uri()], check=True)
    counts["supervisor_one_pager.pdf"] = len(re.findall(rb"/Type\s*/Page\b", sup_pdf.read_bytes()))

    # 2. Full Research Report PDF (Landscape Letter so 17-column benchmark tables render unclipped alongside Figs 1-4)
    rep_md = Path("docs/research_report_draft.md").read_text(encoding="utf-8")
    figs_abs = {p.name: p.resolve().as_uri() for p in sorted(Path("docs/figures").glob("*.png"))}
    fig_inserts = {
        "1. Table 1": (
            "<figure><img src='" + figs_abs["fig3_ble_failure_anatomy.png"] + "'/>"
            "<figcaption><strong>Figure 3 (Embedded Audit Visualization):</strong> Cross-node BLE failure correlation and per-IMU missingness asymmetry across FoG-STAR.</figcaption></figure>"
        ),
        "2. Full 22-Subject": (
            "<figure><img src='" + figs_abs["fig2_risk_coverage_aurc.png"] + "'/>"
            "<figcaption><strong>Figure 2:</strong> Selective Risk–Coverage curves (AURC) comparing Clean Natural LOSO against Held-Out Empirical Replay.</figcaption></figure>"
        ),
        "3. Table 3": (
            "<figure><img src='" + figs_abs["fig4_outage_rescue_and_efficiency.png"] + "'/>"
            "<figcaption><strong>Figure 4:</strong> Severity-stratified episode attribution under Empirical Replay alongside single-window CPU latency breakdown.</figcaption></figure>"
        ),
        "7. Verified Methodological": (
            "<figure><img src='" + figs_abs["fig1_episode_replay_case_study.png"] + "'/>"
            "<figcaption><strong>Figure 1:</strong> Mechanistic Synchronized 3-Track Episode Replay on Subject 4, Session 1, Task 1 during a real natural 52.9 s back+wrist BLE outage overlapping Shuffling Episode #25.</figcaption></figure>"
        ),
    }
    rep_body = _markdown_to_html_body(rep_md, figure_inserts=fig_inserts)
    rep_css = """
        @page { size: letter landscape; margin: 0.48in; }
        body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 9pt; line-height: 1.4; color: #1e293b; margin: 0; }
        h1 { font-size: 16pt; color: #0f172a; margin: 0 0 6pt 0; border-bottom: 2px solid #1f4e78; padding-bottom: 4pt; }
        h2 { font-size: 12pt; color: #1f4e78; margin: 12pt 0 5pt 0; border-bottom: 1px solid #cbd5e1; padding-bottom: 2pt; page-break-after: avoid; }
        h3 { font-size: 10.2pt; color: #0f172a; margin: 9pt 0 4pt 0; page-break-after: avoid; }
        blockquote { margin: 0 0 8pt 0; padding: 6pt 9pt; background: #f8fafc; border-left: 3pt solid #1f4e78; font-size: 8.6pt; }
        p, li { margin-bottom: 4pt; }
        ul, ol { margin: 3pt 0 7pt 0; padding-left: 16pt; }
        code { font-family: Consolas, monospace; font-size: 7.8pt; background: #f1f5f9; padding: 0.5pt 2pt; border-radius: 2pt; }
        hr { border: none; border-top: 1px solid #e2e8f0; margin: 10pt 0; }
        .table-wrap { margin: 5pt 0 8pt 0; }
        table { width: 100%; border-collapse: collapse; table-layout: auto; }
        th, td { border: 1px solid #cbd5e1; padding: 2.5pt 4pt; vertical-align: top; }
        th { background: #eff6ff; color: #0f172a; font-weight: 600; }
        tr:nth-child(even) td { background: #f8fafc; }
        .std-table { font-size: 8pt; }
        .wide-table { font-size: 6.4pt; }
        .wide-table th, .wide-table td { padding: 2pt 2.5pt; }
        figure { margin: 8pt 0 10pt 0; page-break-inside: avoid; text-align: center; }
        figure img { max-width: 92%; max-height: 4.9in; border: 1px solid #cbd5e1; border-radius: 3pt; }
        figcaption { font-size: 8pt; color: #475569; margin-top: 3pt; text-align: left; }
        .math { font-style: italic; }
    """
    rep_pdf = pdf_dir / "research_report_v1.pdf"
    with tempfile.TemporaryDirectory() as tmpdir:
        html_p = Path(tmpdir) / "research_report_v1.html"
        html_p.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{rep_css}</style></head><body>{rep_body}</body></html>", encoding="utf-8")
        subprocess.run([edge_exe, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={rep_pdf.resolve()}", html_p.as_uri()], check=True)
    counts["research_report_v1.pdf"] = len(re.findall(rb"/Type\s*/Page\b", rep_pdf.read_bytes()))
    return counts


def main() -> None:
    edge_exe = _find_edge_browser()
    print(f"[INFO] Using headless renderer: {edge_exe}")

    fig_specs = [
        ("fig1_episode_replay_case_study.png", build_fig1_episode_replay_case_study, 1320, 820),
        ("fig2_risk_coverage_aurc.png", build_fig2_risk_coverage_aurc, 1320, 620),
        ("fig3_ble_failure_anatomy.png", build_fig3_ble_failure_anatomy, 1280, 560),
        ("fig4_outage_rescue_and_efficiency.png", build_fig4_outage_rescue_and_efficiency, 1320, 620),
    ]
    for fname, builder, w, h in fig_specs:
        out = Path("docs/figures") / fname
        fig = builder()
        _render_plotly_to_png(fig, out, edge_exe=edge_exe, width=w, height=h, scale=2)
        print(f"[OK] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")

    pdf_counts = build_pdfs(edge_exe)
    for pname, pages in pdf_counts.items():
        p = Path("docs/pdf") / pname
        print(f"[OK] Saved {p} ({p.stat().st_size / 1024:.1f} KB, pages={pages})")
    if pdf_counts.get("supervisor_one_pager.pdf") != 1:
        raise RuntimeError(f"Expected 1 page for supervisor_one_pager.pdf, got {pdf_counts}")


if __name__ == "__main__":
    main()
