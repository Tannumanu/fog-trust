"""Trial-safe sliding window generation preserving metadata and avoiding boundary crossing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import EXPECTED_SENSOR_COLUMNS


@dataclass(frozen=True)
class WindowSpec:
    """Configuration for deterministic fixed-length sliding windows."""

    window_seconds: float = 2.0
    stride_seconds: float = 0.5
    expected_hz: float = 60.0
    fog_fraction_threshold: float = 0.25
    unit_scale_to_ms: float = 1000.0
    jump_factor: float = 1.5

    @property
    def window_samples(self) -> int:
        return max(1, int(round(self.window_seconds * self.expected_hz)))

    @property
    def stride_samples(self) -> int:
        return max(1, int(round(self.stride_seconds * self.expected_hz)))


@dataclass
class WindowDataset:
    """Container separating window sensor tensors from metadata and binary targets."""

    metadata: pd.DataFrame
    y: np.ndarray
    signal_tensor: np.ndarray  # shape: (n_windows, window_samples, n_channels)
    interpolated_mask_tensor: np.ndarray  # shape: (n_windows, window_samples, n_channels)
    raw_missing_mask_tensor: np.ndarray  # shape: (n_windows, window_samples, n_channels)
    sensor_columns: list[str]
    spec: WindowSpec


def _mode_int(values: np.ndarray, default: int = 0) -> int:
    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        return default
    uniq, counts = np.unique(valid.astype(np.int64), return_counts=True)
    return int(uniq[np.argmax(counts)])


def build_windows(
    df_signal: pd.DataFrame,
    sensor_columns: Sequence[str] = EXPECTED_SENSOR_COLUMNS,
    spec: WindowSpec | None = None,
    interpolated_mask_df: pd.DataFrame | None = None,
    raw_missing_mask_df: pd.DataFrame | None = None,
    group_cols: Sequence[str] = ("subjectID", "sessionID", "taskID"),
) -> WindowDataset:
    """Segment sensor recordings into non-crossing windows within contiguous trials.

    Never mixes samples across subject/session/task boundaries or large timestamp jumps.
    """
    cfg = spec or WindowSpec()
    w_len = cfg.window_samples
    stride = cfg.stride_samples
    cols = list(sensor_columns)
    expected_dt_ms = 1000.0 / cfg.expected_hz
    jump_limit_ms = expected_dt_ms * cfg.jump_factor

    if interpolated_mask_df is None:
        interp_df = pd.DataFrame(False, index=df_signal.index, columns=cols, dtype=bool)
    else:
        interp_df = interpolated_mask_df

    if raw_missing_mask_df is None:
        raw_miss_df = df_signal[cols].isna()
    else:
        raw_miss_df = raw_missing_mask_df

    meta_rows: list[dict[str, object]] = []
    signal_slices: list[np.ndarray] = []
    interp_slices: list[np.ndarray] = []
    raw_miss_slices: list[np.ndarray] = []

    window_counter = 0

    for keys, grp in df_signal.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        subj_id, sess_id, task_id = int(keys[0]), int(keys[1]), int(keys[2])

        # Ensure chronological order within each trial
        grp_sorted = grp.sort_values("timestamp", kind="mergesort")
        idx = grp_sorted.index

        ts = grp_sorted["timestamp"].to_numpy(dtype=np.float64)
        ts_ms = ts * cfg.unit_scale_to_ms
        fog_arr = grp_sorted["fog"].to_numpy(dtype=np.float64)
        sev_arr = (
            grp_sorted["fog_severity"].to_numpy(dtype=np.float64)
            if "fog_severity" in grp_sorted.columns
            else np.zeros(len(grp_sorted), dtype=np.float64)
        )
        act_arr = (
            grp_sorted["activity"].to_numpy(dtype=np.float64)
            if "activity" in grp_sorted.columns
            else np.zeros(len(grp_sorted), dtype=np.float64)
        )

        sig_arr = grp_sorted[cols].to_numpy(dtype=np.float64)
        int_arr = interp_df.loc[idx, cols].to_numpy(dtype=bool)
        raw_arr = raw_miss_df.loc[idx, cols].to_numpy(dtype=bool)

        # Split contiguous segments if any timestamp jump exceeds threshold
        if len(ts_ms) > 1:
            dt = np.diff(ts_ms)
            breaks = np.where((dt > jump_limit_ms) | (dt < 0))[0] + 1
            seg_bounds = np.concatenate(([0], breaks, [len(ts_ms)]))
        else:
            seg_bounds = np.array([0, len(ts_ms)])

        for seg_i in range(len(seg_bounds) - 1):
            seg_start = int(seg_bounds[seg_i])
            seg_end = int(seg_bounds[seg_i + 1])
            if (seg_end - seg_start) < w_len:
                continue

            for start in range(seg_start, seg_end - w_len + 1, stride):
                end = start + w_len
                fog_win = fog_arr[start:end]
                fog_frac = float(np.mean(fog_win == 1))
                y_label = 1 if fog_frac >= cfg.fog_fraction_threshold else 0

                if y_label == 1:
                    pos_sev = sev_arr[start:end][fog_win == 1]
                    pos_sev = pos_sev[pos_sev > 0]
                    dom_sev = _mode_int(pos_sev, default=0) if len(pos_sev) else 0
                else:
                    dom_sev = 0

                dom_act = _mode_int(act_arr[start:end], default=0)

                # Timestamp irregularity count inside window
                w_dt = np.diff(ts_ms[start:end])
                irreg_cnt = int(np.sum((w_dt > jump_limit_ms) | (w_dt <= 0))) if len(w_dt) else 0

                signal_slices.append(sig_arr[start:end])
                interp_slices.append(int_arr[start:end])
                raw_miss_slices.append(raw_arr[start:end])

                meta_rows.append(
                    {
                        "window_id": window_counter,
                        "subjectID": subj_id,
                        "sessionID": sess_id,
                        "taskID": task_id,
                        "window_start_timestamp": float(ts[start]),
                        "window_end_timestamp": float(ts[end - 1]),
                        "window_start_ms": float(ts_ms[start]),
                        "window_end_ms": float(ts_ms[end - 1]),
                        "fog_fraction": round(fog_frac, 4),
                        "y_fog": int(y_label),
                        "dominant_severity": dom_sev,
                        "dominant_activity": dom_act,
                        "timestamp_irregularity_count": irreg_cnt,
                    }
                )
                window_counter += 1

    if not meta_rows:
        empty_meta = pd.DataFrame(
            columns=[
                "window_id",
                "subjectID",
                "sessionID",
                "taskID",
                "window_start_timestamp",
                "window_end_timestamp",
                "window_start_ms",
                "window_end_ms",
                "fog_fraction",
                "y_fog",
                "dominant_severity",
                "dominant_activity",
                "timestamp_irregularity_count",
            ]
        )
        return WindowDataset(
            metadata=empty_meta,
            y=np.empty(0, dtype=np.int64),
            signal_tensor=np.empty((0, w_len, len(cols)), dtype=np.float64),
            interpolated_mask_tensor=np.empty((0, w_len, len(cols)), dtype=bool),
            raw_missing_mask_tensor=np.empty((0, w_len, len(cols)), dtype=bool),
            sensor_columns=cols,
            spec=cfg,
        )

    meta_df = pd.DataFrame.from_records(meta_rows)
    y_arr = meta_df["y_fog"].to_numpy(dtype=np.int64)
    return WindowDataset(
        metadata=meta_df,
        y=y_arr,
        signal_tensor=np.stack(signal_slices, axis=0),
        interpolated_mask_tensor=np.stack(interp_slices, axis=0),
        raw_missing_mask_tensor=np.stack(raw_miss_slices, axis=0),
        sensor_columns=cols,
        spec=cfg,
    )
