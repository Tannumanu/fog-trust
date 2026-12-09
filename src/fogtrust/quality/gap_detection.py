"""Timestamp continuity, NaN burst detection, and inter-sensor dropout analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import IMU_POSITIONS, IMU_SENSORS


@dataclass
class TimestampAuditResult:
    """Summary of timestamp intervals and anomalies within contiguous trials."""

    expected_hz: float
    expected_dt_ms: float
    detected_timestamp_unit: str
    unit_scale_to_ms: float
    total_intervals: int
    non_monotonic_count: int
    duplicate_count: int
    large_jump_count: int
    jump_threshold_ms: float
    min_dt_ms: float | None
    p05_dt_ms: float | None
    median_dt_ms: float | None
    mean_dt_ms: float | None
    p95_dt_ms: float | None
    max_dt_ms: float | None
    estimated_hz_from_median: float | None


def audit_timestamps(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("subjectID", "sessionID", "taskID"),
    timestamp_col: str = "timestamp",
    expected_hz: float = 60.0,
    jump_factor: float = 1.5,
    timestamp_unit: str = "auto",
) -> TimestampAuditResult:
    """Audit timestamp continuity separately within each recording trial."""
    expected_dt_ms = 1000.0 / expected_hz
    jump_threshold_ms = expected_dt_ms * jump_factor

    diffs: list[np.ndarray] = []
    for _, group in df.groupby(list(group_cols), sort=False):
        ts = group[timestamp_col].to_numpy(dtype=np.float64)
        if len(ts) > 1:
            diffs.append(np.diff(ts))

    if not diffs:
        return TimestampAuditResult(
            expected_hz=expected_hz,
            expected_dt_ms=round(expected_dt_ms, 4),
            detected_timestamp_unit="unknown",
            unit_scale_to_ms=1.0,
            total_intervals=0,
            non_monotonic_count=0,
            duplicate_count=0,
            large_jump_count=0,
            jump_threshold_ms=round(jump_threshold_ms, 4),
            min_dt_ms=None,
            p05_dt_ms=None,
            median_dt_ms=None,
            mean_dt_ms=None,
            p95_dt_ms=None,
            max_dt_ms=None,
            estimated_hz_from_median=None,
        )

    all_dt = np.concatenate(diffs)
    raw_valid = all_dt[np.isfinite(all_dt)]
    raw_positive = raw_valid[raw_valid > 0]
    raw_median = float(np.median(raw_positive)) if len(raw_positive) > 0 else None

    if timestamp_unit == "seconds":
        detected_unit, scale = "seconds", 1000.0
    elif timestamp_unit == "ms":
        detected_unit, scale = "milliseconds", 1.0
    else:
        # Auto-detect seconds vs milliseconds using expected_hz
        if raw_median is not None and abs(raw_median - (1.0 / expected_hz)) < abs(
            raw_median - expected_dt_ms
        ):
            detected_unit, scale = "seconds", 1000.0
        else:
            detected_unit, scale = "milliseconds", 1.0

    valid_dt = raw_valid * scale
    positive_dt = valid_dt[valid_dt > 0]
    median_dt = float(np.median(positive_dt)) if len(positive_dt) > 0 else None
    est_hz = (1000.0 / median_dt) if (median_dt and median_dt > 0) else None

    return TimestampAuditResult(
        expected_hz=expected_hz,
        expected_dt_ms=round(expected_dt_ms, 4),
        detected_timestamp_unit=detected_unit,
        unit_scale_to_ms=scale,
        total_intervals=int(len(valid_dt)),
        non_monotonic_count=int(np.sum(valid_dt < 0)),
        duplicate_count=int(np.sum(valid_dt == 0)),
        large_jump_count=int(np.sum(valid_dt > jump_threshold_ms)),
        jump_threshold_ms=round(jump_threshold_ms, 4),
        min_dt_ms=round(float(np.min(valid_dt)), 4) if len(valid_dt) else None,
        p05_dt_ms=round(float(np.percentile(valid_dt, 5)), 4) if len(valid_dt) else None,
        median_dt_ms=round(median_dt, 4) if median_dt is not None else None,
        mean_dt_ms=round(float(np.mean(valid_dt)), 4) if len(valid_dt) else None,
        p95_dt_ms=round(float(np.percentile(valid_dt, 95)), 4) if len(valid_dt) else None,
        max_dt_ms=round(float(np.max(valid_dt)), 4) if len(valid_dt) else None,
        estimated_hz_from_median=round(est_hz, 3) if est_hz is not None else None,
    )


def _extract_runs_from_bool_mask(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive-exclusive (start, end) index slices where mask is True."""
    if len(mask) == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def detect_missing_runs(
    df: pd.DataFrame,
    columns: Sequence[str],
    group_cols: Sequence[str] = ("subjectID", "sessionID", "taskID"),
    timestamp_col: str = "timestamp",
    label_col: str = "fog",
    expected_hz: float = 60.0,
    unit_scale_to_ms: float = 1.0,
) -> pd.DataFrame:
    """Detect contiguous NaN runs per channel/stream within each recording trial."""
    nominal_dt_ms = 1000.0 / expected_hz
    records: list[dict[str, Any]] = []

    for keys, group in df.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))
        ts = group[timestamp_col].to_numpy(dtype=np.float64) * unit_scale_to_ms
        fog_vals = group[label_col].to_numpy() if label_col in group.columns else None

        for col in columns:
            nan_mask = group[col].isna().to_numpy()
            runs = _extract_runs_from_bool_mask(nan_mask)
            for start_i, end_i in runs:
                length_samples = end_i - start_i
                nominal_duration_ms = length_samples * nominal_dt_ms
                start_ts = float(ts[start_i])
                end_ts = float(ts[end_i - 1])
                span_ms = (end_ts - start_ts) + nominal_dt_ms
                fog_overlap_samples = (
                    int(np.sum(fog_vals[start_i:end_i] == 1)) if fog_vals is not None else 0
                )
                parts = col.split("_")
                position = parts[0] if len(parts) >= 2 else col
                sensor_type = parts[1] if len(parts) >= 2 else "unknown"
                records.append(
                    {
                        **key_dict,
                        "channel": col,
                        "position": position,
                        "sensor_type": sensor_type,
                        "start_pos": start_i,
                        "end_pos": end_i,
                        "start_timestamp": start_ts,
                        "end_timestamp": end_ts,
                        "length_samples": length_samples,
                        "duration_ms": round(nominal_duration_ms, 3),
                        "timestamp_span_ms": round(span_ms, 3),
                        "overlaps_fog": fog_overlap_samples > 0,
                        "fog_overlap_samples": fog_overlap_samples,
                    }
                )

    if not records:
        return pd.DataFrame(
            columns=[
                *group_cols,
                "channel",
                "position",
                "sensor_type",
                "start_pos",
                "end_pos",
                "start_timestamp",
                "end_timestamp",
                "length_samples",
                "duration_ms",
                "timestamp_span_ms",
                "overlaps_fog",
                "fog_overlap_samples",
            ]
        )
    return pd.DataFrame.from_records(records)


def compute_stream_missingness_matrices(
    df: pd.DataFrame,
    positions: Sequence[str] = IMU_POSITIONS,
    sensors: Sequence[str] = IMU_SENSORS,
) -> dict[str, Any]:
    """Compute node/modality missingness, within-node coupling, and cross-node correlation."""
    # Check per-node & modality binary missing indicator: True if ANY axis in stream is NaN
    stream_masks: dict[str, np.ndarray] = {}
    node_any_masks: dict[str, np.ndarray] = {}
    node_all_masks: dict[str, np.ndarray] = {}
    within_node_stats: dict[str, dict[str, Any]] = {}

    for pos in positions:
        pos_cols = [
            f"{pos}_{sensor}_{axis}"
            for sensor in sensors
            for axis in ("x", "y", "z")
            if f"{pos}_{sensor}_{axis}" in df.columns
        ]
        if not pos_cols:
            continue

        pos_na = df[pos_cols].isna().to_numpy()
        any_na = np.any(pos_na, axis=1)
        all_na = np.all(pos_na, axis=1)
        partial_na = any_na & (~all_na)

        node_any_masks[pos] = any_na
        node_all_masks[pos] = all_na

        acc_cols = [f"{pos}_acc_{a}" for a in ("x", "y", "z") if f"{pos}_acc_{a}" in df.columns]
        gyro_cols = [f"{pos}_gyro_{a}" for a in ("x", "y", "z") if f"{pos}_gyro_{a}" in df.columns]

        acc_any = df[acc_cols].isna().any(axis=1).to_numpy() if acc_cols else np.zeros(len(df), bool)
        gyro_any = df[gyro_cols].isna().any(axis=1).to_numpy() if gyro_cols else np.zeros(len(df), bool)

        stream_masks[f"{pos}_acc"] = acc_any
        stream_masks[f"{pos}_gyro"] = gyro_any

        within_node_stats[pos] = {
            "any_channel_missing_pct": round(float(np.mean(any_na) * 100.0), 4),
            "all_channels_missing_pct": round(float(np.mean(all_na) * 100.0), 4),
            "partial_axis_missing_rows": int(np.sum(partial_na)),
            "acc_missing_pct": round(float(np.mean(acc_any) * 100.0), 4),
            "gyro_missing_pct": round(float(np.mean(gyro_any) * 100.0), 4),
            "acc_and_gyro_simultaneous_pct": round(float(np.mean(acc_any & gyro_any) * 100.0), 4),
        }

    # Cross-node Phi correlation matrix (using node_any_masks)
    node_names = list(node_any_masks.keys())
    phi_matrix: dict[str, dict[str, float]] = {}
    cond_prob_matrix: dict[str, dict[str, float]] = {}

    for a in node_names:
        phi_matrix[a] = {}
        cond_prob_matrix[a] = {}
        ma = node_any_masks[a].astype(np.float64)
        ma_sum = float(np.sum(ma))
        for b in node_names:
            mb = node_any_masks[b].astype(np.float64)
            if a == b:
                phi_matrix[a][b] = 1.0
                cond_prob_matrix[a][b] = 1.0 if ma_sum > 0 else 0.0
            else:
                std_a = float(np.std(ma))
                std_b = float(np.std(mb))
                if std_a == 0.0 or std_b == 0.0:
                    phi = 0.0
                else:
                    phi = float(np.corrcoef(ma, mb)[0, 1])
                phi_matrix[a][b] = round(phi, 4)
                both = float(np.sum((ma == 1) & (mb == 1)))
                cond_prob_matrix[a][b] = round(both / ma_sum, 4) if ma_sum > 0 else 0.0

    # Distribution of how many IMU nodes are missing simultaneously per sample
    if node_names:
        stacked = np.column_stack([node_any_masks[n] for n in node_names])
        missing_node_counts = np.sum(stacked, axis=1)
        counts_dist = {
            f"{k}_nodes_missing": {
                "samples": int(np.sum(missing_node_counts == k)),
                "pct": round(float(np.mean(missing_node_counts == k) * 100.0), 4),
            }
            for k in range(len(node_names) + 1)
        }
    else:
        counts_dist = {}

    return {
        "within_node_stats": within_node_stats,
        "cross_node_phi_correlation": phi_matrix,
        "conditional_p_col_missing_given_row_missing": cond_prob_matrix,
        "simultaneous_missing_nodes_distribution": counts_dist,
    }


def summarize_gap_distribution(gaps_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize gap run lengths in samples and milliseconds across buckets."""
    if gaps_df.empty:
        return {"total_gap_runs": 0}

    durations = gaps_df["duration_ms"].to_numpy(dtype=np.float64)
    samples = gaps_df["length_samples"].to_numpy(dtype=np.int64)

    buckets = {
        "le_50ms": int(np.sum(durations <= 50.0)),
        "50_to_100ms": int(np.sum((durations > 50.0) & (durations <= 100.0))),
        "100_to_250ms": int(np.sum((durations > 100.0) & (durations <= 250.0))),
        "250_to_500ms": int(np.sum((durations > 250.0) & (durations <= 500.0))),
        "500_to_1000ms": int(np.sum((durations > 500.0) & (durations <= 1000.0))),
        "gt_1000ms": int(np.sum(durations > 1000.0)),
    }

    return {
        "total_gap_runs": int(len(gaps_df)),
        "total_missing_samples_across_selected_streams": int(np.sum(samples)),
        "duration_ms_percentiles": {
            "min": round(float(np.min(durations)), 2),
            "p25": round(float(np.percentile(durations, 25)), 2),
            "p50": round(float(np.percentile(durations, 50)), 2),
            "p75": round(float(np.percentile(durations, 75)), 2),
            "p90": round(float(np.percentile(durations, 90)), 2),
            "p95": round(float(np.percentile(durations, 95)), 2),
            "p99": round(float(np.percentile(durations, 99)), 2),
            "max": round(float(np.max(durations)), 2),
        },
        "samples_percentiles": {
            "min": int(np.min(samples)),
            "p50": float(np.percentile(samples, 50)),
            "p95": float(np.percentile(samples, 95)),
            "max": int(np.max(samples)),
        },
        "duration_buckets": buckets,
        "pct_gaps_le_100ms": round(
            float(np.mean(durations <= 100.0) * 100.0), 2
        ),
        "pct_gaps_overlapped_fog": round(
            float(gaps_df["overlaps_fog"].mean() * 100.0), 2
        ),
    }
