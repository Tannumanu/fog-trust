"""Interpretable window-level sensor quality scoring and categorical trust states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fogtrust.preprocessing.windowing import WindowDataset
from fogtrust.quality.availability import compute_window_availability

QUALITY_GOOD = "GOOD"
QUALITY_DEGRADED = "DEGRADED"
QUALITY_INSUFFICIENT = "INSUFFICIENT"


@dataclass(frozen=True)
class QualityConfig:
    """Configurable, auditable parameters for signal quality scoring."""

    minimum_usable_channels: int = 6
    channel_min_valid_fraction: float = 0.80
    good_score_threshold: float = 85.0
    insufficient_score_threshold: float = 55.0
    short_gap_limit_ms: float = 100.0


def _longest_nan_run_per_window(nan_mask_3d: np.ndarray) -> np.ndarray:
    """Return max contiguous NaN run length (samples) across channels per window."""
    n_win, w_len, n_ch = nan_mask_3d.shape
    if n_win == 0:
        return np.empty(0, dtype=np.int64)

    max_runs = np.zeros(n_win, dtype=np.int64)
    # Fast vectorized scan over time axis per window
    for w_i in range(n_win):
        m = nan_mask_3d[w_i]
        if not np.any(m):
            continue
        if np.all(m):
            max_runs[w_i] = w_len
            continue
        best = 0
        for c_j in range(n_ch):
            col = m[:, c_j]
            if not np.any(col):
                continue
            padded = np.concatenate(([False], col, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            run_max = int(np.max(ends - starts))
            if run_max > best:
                best = run_max
        max_runs[w_i] = best
    return max_runs


def score_windows(
    wdata: WindowDataset,
    qcfg: QualityConfig | None = None,
) -> pd.DataFrame:
    """Calculate interpretable quality metrics, 0–100 score, and categorical state per window."""
    cfg = qcfg or QualityConfig()
    n_win = len(wdata.metadata)
    if n_win == 0:
        return pd.DataFrame(
            columns=[
                "raw_missing_fraction",
                "missing_fraction",
                "interpolated_fraction",
                "longest_gap_samples",
                "longest_gap_ms",
                "usable_channel_count",
                "enough_usable_channels",
                "available_imu_count",
                "sensor_quality_score",
                "sensor_quality_state",
            ]
        )

    dt_ms = 1000.0 / wdata.spec.expected_hz
    window_ms = wdata.spec.window_samples * dt_ms

    effective_nan = ~np.isfinite(wdata.signal_tensor)
    raw_missing_frac = np.mean(wdata.raw_missing_mask_tensor, axis=(1, 2))
    effective_missing_frac = np.mean(effective_nan, axis=(1, 2))
    interp_frac = np.mean(wdata.interpolated_mask_tensor, axis=(1, 2))

    longest_gap_samples = _longest_nan_run_per_window(effective_nan)
    longest_gap_ms = longest_gap_samples * dt_ms

    avail_df = compute_window_availability(
        wdata.signal_tensor,
        wdata.sensor_columns,
        channel_min_valid_fraction=cfg.channel_min_valid_fraction,
    )
    usable_ch = avail_df["usable_channel_count"].to_numpy(dtype=np.float64)
    total_ch = np.maximum(1.0, avail_df["total_selected_channels"].to_numpy(dtype=np.float64))

    # Timestamp irregularity penalty
    irreg_counts = wdata.metadata["timestamp_irregularity_count"].to_numpy(dtype=np.float64)
    ts_reg_score = np.clip(1.0 - (irreg_counts / max(1.0, wdata.spec.window_samples - 1)), 0.0, 1.0)

    # Interpretable weighted components in [0, 1]
    completeness_sub = np.clip(1.0 - effective_missing_frac, 0.0, 1.0)
    channel_sub = np.clip(usable_ch / total_ch, 0.0, 1.0)
    continuity_sub = np.clip(1.0 - (longest_gap_ms / max(1.0, window_ms)), 0.0, 1.0)
    purity_sub = np.clip((1.0 - 0.5 * interp_frac) * ts_reg_score, 0.0, 1.0)

    raw_score = 100.0 * (
        0.45 * completeness_sub
        + 0.30 * channel_sub
        + 0.15 * continuity_sub
        + 0.10 * purity_sub
    )

    min_ch_required = min(cfg.minimum_usable_channels, len(wdata.sensor_columns))
    enough_channels = usable_ch >= min_ch_required

    states = np.full(n_win, QUALITY_DEGRADED, dtype=object)
    is_good = (
        (raw_score >= cfg.good_score_threshold)
        & enough_channels
        & (longest_gap_ms <= cfg.short_gap_limit_ms)
        & (effective_missing_frac == 0.0)
    )
    is_insufficient = (raw_score < cfg.insufficient_score_threshold) | (~enough_channels)
    states[is_good] = QUALITY_GOOD
    states[is_insufficient] = QUALITY_INSUFFICIENT

    result = avail_df.copy()
    result["enough_usable_channels"] = enough_channels.astype(bool)
    result["raw_missing_fraction"] = np.round(raw_missing_frac, 4)
    result["missing_fraction"] = np.round(effective_missing_frac, 4)
    result["interpolated_fraction"] = np.round(interp_frac, 4)
    result["longest_gap_samples"] = longest_gap_samples
    result["longest_gap_ms"] = np.round(longest_gap_ms, 2)
    result["sensor_quality_score"] = np.round(raw_score, 2)
    result["sensor_quality_state"] = states
    return result
