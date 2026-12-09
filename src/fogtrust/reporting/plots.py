"""Reusable Plotly visualization builders for FoG-Trust dashboard and reports."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fogtrust.data.schema import SEVERITY_LABELS
from fogtrust.robustness.strategies import (
    PRED_ABSTAIN_AMBIGUOUS,
    PRED_ABSTAIN_DROPOUT,
    PRED_FOG,
)


def plot_sensor_signal_with_annotations(
    df_trial: pd.DataFrame,
    channels: Sequence[str],
    unit_scale_to_ms: float = 1000.0,
    title: str = "IMU Signal & Expert FoG Annotations",
    df_interpolated: pd.DataFrame | None = None,
    interp_mask_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Plot measured IMU channels with shaded ground-truth FoG episodes and NaN dropouts."""
    fig = go.Figure()
    t_sec = (df_trial["timestamp"].to_numpy(dtype=np.float64) * unit_scale_to_ms) / 1000.0
    t_rel = t_sec - t_sec[0] if len(t_sec) > 0 else t_sec

    # Downsample visually ONLY if ultra-long (> 15,000 pts) while preserving NaN gaps
    step = max(1, len(df_trial) // 12000)

    palette = ["#1f4e78", "#2b7a78", "#6b4c9a", "#b45309", "#334155", "#0f766e"]
    for idx, ch in enumerate(channels):
        if ch not in df_trial.columns:
            continue
        color = palette[idx % len(palette)]
        y_raw = df_trial[ch].to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scattergl(
                x=t_rel[::step],
                y=y_raw[::step],
                mode="lines",
                name=f"{ch} (measured)",
                line={"color": color, "width": 1.4},
                connectgaps=False,
            )
        )
        if df_interpolated is not None and interp_mask_df is not None and ch in interp_mask_df.columns:
            mask = interp_mask_df[ch].to_numpy(dtype=bool)
            if np.any(mask):
                fig.add_trace(
                    go.Scattergl(
                        x=t_rel[mask],
                        y=df_interpolated[ch].to_numpy(dtype=np.float64)[mask],
                        mode="markers",
                        name=f"{ch} (short-gap interpolated)",
                        marker={"color": "#d97706", "size": 5, "symbol": "circle-open"},
                    )
                )

    # Shade ground-truth FoG intervals
    if "fog" in df_trial.columns and len(t_rel) > 0:
        fog_arr = df_trial["fog"].to_numpy() == 1
        sev_arr = df_trial["fog_severity"].to_numpy() if "fog_severity" in df_trial.columns else None
        padded = np.concatenate(([False], fog_arr, [False]))
        ch_arr = np.diff(padded.astype(np.int8))
        starts = np.where(ch_arr == 1)[0]
        ends = np.where(ch_arr == -1)[0]
        for s_i, e_i in zip(starts, ends):
            sev_txt = "FoG"
            if sev_arr is not None:
                sv = sev_arr[s_i:e_i]
                sv = sv[np.isfinite(sv) & (sv > 0)]
                if len(sv) > 0:
                    vals, cnts = np.unique(sv.astype(int), return_counts=True)
                    sev_txt = f"FoG ({SEVERITY_LABELS.get(int(vals[np.argmax(cnts)]), '')})"
            fig.add_vrect(
                x0=float(t_rel[s_i]),
                x1=float(t_rel[e_i - 1]),
                fillcolor="rgba(220, 38, 38, 0.14)",
                line_width=0,
                annotation_text=sev_txt,
                annotation_position="top left",
            )

    # Shade missing intervals on primary channel (annotate only longer bursts to avoid overlap)
    if channels and channels[0] in df_trial.columns and len(t_rel) > 0:
        na_mask = df_trial[channels[0]].isna().to_numpy()
        padded = np.concatenate(([False], na_mask, [False]))
        ch_arr = np.diff(padded.astype(np.int8))
        ann_cnt = 0
        for s_i, e_i in zip(np.where(ch_arr == 1)[0], np.where(ch_arr == -1)[0]):
            x0, x1 = float(t_rel[s_i]), float(t_rel[e_i - 1])
            show_lbl = (x1 - x0) >= 2.0 and ann_cnt < 3
            if show_lbl:
                ann_cnt += 1
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(100, 116, 139, 0.22)",
                line_width=1,
                line_dash="dot",
                line_color="#64748b",
                annotation_text="BLE dropout" if show_lbl else None,
                annotation_position="bottom left",
            )

    fig.update_layout(
        title=dict(text=title, y=0.96),
        xaxis_title="Elapsed trial time (seconds)",
        yaxis_title="Sensor reading (acc g / gyro °/s)",
        template="plotly_white",
        height=430,
        margin=dict(l=55, r=20, t=75, b=80),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
    )
    return fig


def plot_three_track_episode_replay(
    df_trial: pd.DataFrame,
    trial_preds: pd.DataFrame,
    channel: str,
    unit_scale_to_ms: float = 1000.0,
    quality_threshold: float = 55.0,
    title: str = "Synchronized 3-Track Episode Replay",
) -> go.Figure:
    """Build synchronized 3-track replay: (1) signal+gaps, (2) quality, (3) annotations vs 3-state AI."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.42, 0.26, 0.32],
        subplot_titles=(
            f"Track 1: Raw Signal ({channel}) & BLE Dropouts",
            "Track 2: Window Sensor Quality Score (0–100) & Available IMUs",
            "Track 3: Ground-Truth FoG vs. Calibrated P(FoG) & 3-State Output",
        ),
    )

    if df_trial.empty:
        return fig

    t_ms_0 = float(df_trial["timestamp"].iloc[0]) * unit_scale_to_ms
    t_rel = ((df_trial["timestamp"].to_numpy(dtype=np.float64) * unit_scale_to_ms) - t_ms_0) / 1000.0
    step = max(1, len(df_trial) // 10000)

    if channel in df_trial.columns:
        fig.add_trace(
            go.Scattergl(
                x=t_rel[::step],
                y=df_trial[channel].to_numpy(dtype=np.float64)[::step],
                mode="lines",
                name=f"{channel}",
                line={"color": "#1f4e78", "width": 1.3},
                connectgaps=False,
            ),
            row=1,
            col=1,
        )

    # Window center times in relative seconds
    if not trial_preds.empty:
        w_mid_s = (
            (trial_preds["window_start_ms"].to_numpy() + trial_preds["window_end_ms"].to_numpy()) * 0.5
            - t_ms_0
        ) / 1000.0

        fig.add_trace(
            go.Scatter(
                x=w_mid_s,
                y=trial_preds["sensor_quality_score"].to_numpy(),
                mode="lines+markers",
                name="Quality Score",
                line={"color": "#0f766e", "width": 2.0},
                marker={"size": 4},
                customdata=trial_preds["available_imu_count"],
                hovertemplate="Time: %{x:.1f}s<br>Quality: %{y:.1f}<br>IMUs: %{customdata}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(
            y=quality_threshold,
            line_dash="dash",
            line_color="#b45309",
            annotation_text=f"Quality Gate ({quality_threshold:.0f})",
            row=2,
            col=1,
        )

        # Calibrated probabilities (NaN when SENSOR_DROPOUT)
        probs = trial_preds["predicted_probability"].to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=w_mid_s,
                y=probs,
                mode="lines",
                name="Calibrated P(FoG)",
                line={"color": "#2563eb", "width": 2.0},
                connectgaps=False,
            ),
            row=3,
            col=1,
        )

        # Overlay categorical 3-state prediction markers cleanly
        lbls = trial_preds["predicted_label"].to_numpy()
        fog_mask = lbls == PRED_FOG
        drop_mask = lbls == PRED_ABSTAIN_DROPOUT
        amb_mask = lbls == PRED_ABSTAIN_AMBIGUOUS

        if np.any(fog_mask):
            fig.add_trace(
                go.Scatter(
                    x=w_mid_s[fog_mask],
                    y=np.full(np.sum(fog_mask), 1.05),
                    mode="markers",
                    name="Predicted: FOG",
                    marker={"color": "#dc2626", "size": 7, "symbol": "square"},
                ),
                row=3,
                col=1,
            )
        if np.any(drop_mask):
            fig.add_trace(
                go.Scatter(
                    x=w_mid_s[drop_mask],
                    y=np.full(np.sum(drop_mask), 1.05),
                    mode="markers",
                    name="Abstained: SENSOR DROPOUT",
                    marker={"color": "#64748b", "size": 7, "symbol": "x"},
                ),
                row=3,
                col=1,
            )
        if np.any(amb_mask):
            fig.add_trace(
                go.Scatter(
                    x=w_mid_s[amb_mask],
                    y=np.full(np.sum(amb_mask), 1.05),
                    mode="markers",
                    name="Abstained: AMBIGUOUS MOTION",
                    marker={"color": "#d97706", "size": 7, "symbol": "diamond"},
                ),
                row=3,
                col=1,
            )

    # Ground-truth FoG shaded across all 3 tracks
    if "fog" in df_trial.columns:
        fog_arr = df_trial["fog"].to_numpy() == 1
        sev_arr = df_trial["fog_severity"].to_numpy() if "fog_severity" in df_trial.columns else None
        padded = np.concatenate(([False], fog_arr, [False]))
        ch_arr = np.diff(padded.astype(np.int8))
        for s_i, e_i in zip(np.where(ch_arr == 1)[0], np.where(ch_arr == -1)[0]):
            sev_txt = "GT FoG"
            if sev_arr is not None:
                sv = sev_arr[s_i:e_i]
                sv = sv[np.isfinite(sv) & (sv > 0)]
                if len(sv) > 0:
                    vals, cnts = np.unique(sv.astype(int), return_counts=True)
                    sev_txt = f"GT: {SEVERITY_LABELS.get(int(vals[np.argmax(cnts)]), 'FoG')}"
            fig.add_vrect(
                x0=float(t_rel[s_i]),
                x1=float(t_rel[e_i - 1]),
                fillcolor="rgba(220, 38, 38, 0.14)",
                line_width=0,
                annotation_text=sev_txt,
                annotation_position="top left",
                row=3,
                col=1,
            )
            fig.add_vrect(
                x0=float(t_rel[s_i]),
                x1=float(t_rel[e_i - 1]),
                fillcolor="rgba(220, 38, 38, 0.08)",
                line_width=0,
                row=1,
                col=1,
            )

    fig.update_yaxes(title_text="Signal", row=1, col=1)
    fig.update_yaxes(title_text="Quality", range=[0, 105], row=2, col=1)
    fig.update_yaxes(title_text="P(FoG) / State", range=[-0.05, 1.18], row=3, col=1)
    fig.update_xaxes(title_text="Elapsed trial time (seconds)", row=3, col=1)
    fig.update_layout(
        title=dict(text=title, y=0.98),
        template="plotly_white",
        height=780,
        margin=dict(l=55, r=20, t=80, b=115),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
    )
    return fig


def plot_risk_coverage_curves(
    rc_dict: dict[str, tuple[pd.DataFrame, float]],
    title: str = "Risk–Coverage Curve (AURC)",
) -> go.Figure:
    """Plot selective error risk against coverage percentage across strategies."""
    fig = go.Figure()
    for name, (rc_df, aurc) in rc_dict.items():
        if rc_df.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=rc_df["coverage"] * 100.0,
                y=rc_df["risk"] * 100.0,
                mode="lines+markers",
                name=f"{name} (AURC={aurc:.4f})",
            )
        )
    fig.update_layout(
        title=dict(text=title, y=0.95),
        xaxis_title="Prediction Coverage (%)",
        yaxis_title="Selective Window Error (%)",
        template="plotly_white",
        height=400,
        margin=dict(l=55, r=20, t=55, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="left", x=0),
    )
    return fig


def plot_confusion_matrix(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str = "Confusion Matrix (Covered Predictions)",
) -> go.Figure:
    """Render a clean confusion matrix heatmap."""
    z = [[tn, fp], [fn, tp]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted NO_FOG", "Predicted FOG"],
            y=["True NO_FOG", "True FOG"],
            text=[[str(tn), str(fp)], [str(fn), str(tp)]],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=320,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def plot_cross_node_correlation_heatmap(phi_matrix: dict[str, dict[str, float]]) -> go.Figure:
    """Render cross-node BLE missingness Phi correlation matrix."""
    nodes = list(phi_matrix.keys())
    z = [[phi_matrix[r][c] for c in nodes] for r in nodes]
    text = [[f"{phi_matrix[r][c]:.3f}" for c in nodes] for r in nodes]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=nodes,
            y=nodes,
            text=text,
            texttemplate="%{text}",
            zmin=-0.2,
            zmax=1.0,
            colorscale="Teal",
        )
    )
    fig.update_layout(
        title="Cross-Node BLE Failure Correlation (Phi Coefficient)",
        template="plotly_white",
        height=340,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig
