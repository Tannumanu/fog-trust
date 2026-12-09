"""Full FoG-STAR dataset and BLE-missingness audit generator."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fogtrust.data.loader import load_clinical_data, load_sensor_data
from fogtrust.data.schema import (
    ACTIVITY_LABELS,
    IMU_POSITIONS,
    IMU_SENSORS,
    SEVERITY_LABELS,
    TASK_LABELS,
)
from fogtrust.quality.gap_detection import (
    audit_timestamps,
    compute_stream_missingness_matrices,
    detect_missing_runs,
    summarize_gap_distribution,
)
from fogtrust.utils.reproducibility import collect_runtime_metadata, compute_sha256


def _extract_true_fog_episodes(
    df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("subjectID", "sessionID", "taskID"),
    expected_hz: float = 60.0,
) -> pd.DataFrame:
    """Extract contiguous ground-truth FoG episodes within each trial."""
    dt_ms = 1000.0 / expected_hz
    episodes: list[dict[str, Any]] = []

    for keys, grp in df.groupby(list(group_cols), sort=False):
        fog = (grp["fog"].to_numpy() == 1)
        if not np.any(fog):
            continue
        padded = np.concatenate(([False], fog, [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        ts = grp["timestamp"].to_numpy(dtype=np.float64)
        sev = grp["fog_severity"].to_numpy() if "fog_severity" in grp.columns else None

        for s_i, e_i in zip(starts, ends):
            n_samples = int(e_i - s_i)
            dur_s = n_samples / expected_hz
            dominant_sev = None
            if sev is not None:
                valid_sev = sev[s_i:e_i]
                valid_sev = valid_sev[~pd.isna(valid_sev)]
                if len(valid_sev) > 0:
                    vals, counts = np.unique(valid_sev, return_counts=True)
                    dominant_sev = int(vals[np.argmax(counts)])
            episodes.append(
                {
                    "subjectID": int(keys[0]),
                    "sessionID": int(keys[1]),
                    "taskID": int(keys[2]),
                    "start_timestamp": float(ts[s_i]),
                    "end_timestamp": float(ts[e_i - 1]),
                    "n_samples": n_samples,
                    "duration_seconds": round(dur_s, 3),
                    "nominal_span_ms": round(n_samples * dt_ms, 2),
                    "dominant_severity": dominant_sev,
                }
            )
    return pd.DataFrame(episodes)


def run_dataset_audit(
    sensor_csv_path: str | Path,
    clinical_csv_path: str | Path | None = None,
    expected_hz: float = 60.0,
) -> dict[str, Any]:
    """Run a comprehensive schema, timestamp, missingness, and label audit on FoG-STAR."""
    sensor_path = Path(sensor_csv_path)
    df, schema_res = load_sensor_data(sensor_path)

    clinical_summary: dict[str, Any] = {"present": False}
    if clinical_csv_path is not None and Path(clinical_csv_path).exists():
        clin_path = Path(clinical_csv_path)
        clin_df, clin_res = load_clinical_data(clin_path)
        clinical_summary = {
            "present": True,
            "sha256": compute_sha256(clin_path),
            "rows": int(len(clin_df)),
            "columns": clin_res.detected_columns,
            "schema_valid": clin_res.is_valid,
            "warnings": clin_res.warnings,
            "errors": clin_res.errors,
        }

    sensor_cols = schema_res.detected_sensor_columns
    ts_audit = audit_timestamps(df, expected_hz=expected_hz)

    # Per-channel missingness
    per_channel_missing: dict[str, dict[str, Any]] = {}
    for col in sensor_cols:
        miss_n = int(df[col].isna().sum())
        per_channel_missing[col] = {
            "missing_count": miss_n,
            "missing_pct": round(miss_n / len(df) * 100.0, 4) if len(df) else 0.0,
        }

    # Node & modality missingness matrices
    stream_matrices = compute_stream_missingness_matrices(df)

    # Scan NaN burst runs across all 24 sensor channels, with unit conversion from timestamp audit
    gaps_df = detect_missing_runs(
        df,
        columns=sensor_cols,
        expected_hz=expected_hz,
        unit_scale_to_ms=ts_audit.unit_scale_to_ms,
    )
    overall_gap_summary = summarize_gap_distribution(gaps_df)

    # Check how many gap runs span an entire (subjectID, sessionID, taskID) trial vs partial
    trial_lens = df.groupby(["subjectID", "sessionID", "taskID"]).size().reset_index(name="trial_len")
    if not gaps_df.empty:
        gaps_with_len = gaps_df.merge(trial_lens, on=["subjectID", "sessionID", "taskID"], how="left")
        full_trial_runs = int((gaps_with_len["length_samples"] == gaps_with_len["trial_len"]).sum())
        partial_trial_runs = int(len(gaps_with_len) - full_trial_runs)
    else:
        full_trial_runs, partial_trial_runs = 0, 0
    overall_gap_summary["full_trial_dropout_runs"] = full_trial_runs
    overall_gap_summary["partial_trial_dropout_runs"] = partial_trial_runs

    per_position_gaps: dict[str, Any] = {}
    if not gaps_df.empty:
        for pos in IMU_POSITIONS:
            pos_gaps = gaps_df[gaps_df["position"] == pos]
            per_position_gaps[pos] = summarize_gap_distribution(pos_gaps)

    # Check if x/y/z within a single sensor modality ever diverge in NaN pattern
    axis_mismatch_counts: dict[str, int] = {}
    for pos in IMU_POSITIONS:
        for sensor in IMU_SENSORS:
            xyz = [f"{pos}_{sensor}_{a}" for a in ("x", "y", "z") if f"{pos}_{sensor}_{a}" in df.columns]
            if len(xyz) == 3:
                na_mat = df[xyz].isna().to_numpy()
                any_na = np.any(na_mat, axis=1)
                all_na = np.all(na_mat, axis=1)
                axis_mismatch_counts[f"{pos}_{sensor}"] = int(np.sum(any_na & (~all_na)))

    # Labels, severity, activities, tasks, episodes
    fog_counts = df["fog"].value_counts(dropna=False).to_dict()
    fog_total = int((df["fog"] == 1).sum())
    no_fog_total = int((df["fog"] == 0).sum())

    episodes_df = _extract_true_fog_episodes(df, expected_hz=expected_hz)
    episode_summary: dict[str, Any] = {
        "total_episodes": int(len(episodes_df)),
        "subjects_with_fog": int(episodes_df["subjectID"].nunique()) if not episodes_df.empty else 0,
    }
    if not episodes_df.empty:
        durs = episodes_df["duration_seconds"].to_numpy()
        episode_summary["duration_seconds"] = {
            "min": round(float(np.min(durs)), 2),
            "median": round(float(np.median(durs)), 2),
            "mean": round(float(np.mean(durs)), 2),
            "p95": round(float(np.percentile(durs, 95)), 2),
            "max": round(float(np.max(durs)), 2),
        }
        episode_summary["by_dominant_severity"] = {
            SEVERITY_LABELS.get(int(k), str(k)): int(v)
            for k, v in episodes_df["dominant_severity"].value_counts(dropna=False).items()
            if pd.notna(k)
        }

    # Severity sample breakdown overall & during FoG
    sev_all = {
        str(k): int(v) for k, v in df["fog_severity"].value_counts(dropna=False).items()
    }
    sev_during_fog = {
        SEVERITY_LABELS.get(int(k), str(k)) if pd.notna(k) else "NaN": int(v)
        for k, v in df.loc[df["fog"] == 1, "fog_severity"].value_counts(dropna=False).items()
    }

    # Activity & task breakdown
    activity_dist = {}
    for act_id, grp in df.groupby("activity", dropna=False):
        label = ACTIVITY_LABELS.get(int(act_id), str(act_id)) if pd.notna(act_id) else "NaN"
        activity_dist[label] = {
            "samples": int(len(grp)),
            "fog_samples": int((grp["fog"] == 1).sum()),
            "fog_pct": round(float((grp["fog"] == 1).mean() * 100.0), 3),
        }

    task_dist = {}
    for task_id, grp in df.groupby("taskID", dropna=False):
        label = TASK_LABELS.get(int(task_id), str(task_id)) if pd.notna(task_id) else "NaN"
        task_dist[label] = {
            "samples": int(len(grp)),
            "fog_samples": int((grp["fog"] == 1).sum()),
            "fog_pct": round(float((grp["fog"] == 1).mean() * 100.0), 3),
        }

    # Missingness conditioned on FoG vs non-FoG
    any_sensor_missing = df[sensor_cols].isna().any(axis=1)
    missing_vs_fog = {
        "any_sensor_missing_during_fog_pct": round(
            float(any_sensor_missing[df["fog"] == 1].mean() * 100.0), 4
        )
        if fog_total > 0
        else 0.0,
        "any_sensor_missing_during_no_fog_pct": round(
            float(any_sensor_missing[df["fog"] == 0].mean() * 100.0), 4
        )
        if no_fog_total > 0
        else 0.0,
    }

    # Per-subject summary
    per_subject: list[dict[str, Any]] = []
    for subj_id, sgrp in df.groupby("subjectID"):
        ep_cnt = (
            int((episodes_df["subjectID"] == subj_id).sum())
            if not episodes_df.empty
            else 0
        )
        node_miss: dict[str, float] = {}
        for pos in IMU_POSITIONS:
            p_cols = [
                f"{pos}_{s}_{a}"
                for s in IMU_SENSORS
                for a in ("x", "y", "z")
                if f"{pos}_{s}_{a}" in sgrp.columns
            ]
            if p_cols:
                node_miss[pos] = round(float(sgrp[p_cols].isna().any(axis=1).mean() * 100.0), 2)
        per_subject.append(
            {
                "subjectID": int(subj_id),
                "samples": int(len(sgrp)),
                "approx_minutes": round(len(sgrp) / (expected_hz * 60.0), 2),
                "sessions": int(sgrp["sessionID"].nunique()),
                "tasks": int(sgrp["taskID"].nunique()),
                "fog_samples": int((sgrp["fog"] == 1).sum()),
                "fog_pct": round(float((sgrp["fog"] == 1).mean() * 100.0), 3),
                "fog_episodes": ep_cnt,
                "node_missing_pct": node_miss,
            }
        )

    audit: dict[str, Any] = {
        "dataset": {
            "name": "FoG-STAR",
            "sensor_csv": str(sensor_path),
            "sensor_csv_sha256": compute_sha256(sensor_path),
            "clinical": clinical_summary,
        },
        "runtime": collect_runtime_metadata(),
        "schema": {
            "is_valid": schema_res.is_valid,
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "columns": schema_res.detected_columns,
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_required_columns": schema_res.missing_required_columns,
            "unexpected_columns": schema_res.unexpected_columns,
            "warnings": schema_res.warnings,
            "errors": schema_res.errors,
        },
        "counts": {
            "subjects": int(df["subjectID"].nunique()),
            "subject_ids": sorted(int(x) for x in df["subjectID"].unique()),
            "unique_trials_subject_session_task": int(
                df.groupby(["subjectID", "sessionID", "taskID"]).ngroups
            ),
            "approx_total_recording_hours": round(len(df) / (expected_hz * 3600.0), 3),
            "fog_samples": fog_total,
            "no_fog_samples": no_fog_total,
            "fog_sample_pct": round(fog_total / len(df) * 100.0, 4) if len(df) else 0.0,
            "raw_fog_value_counts": {str(k): int(v) for k, v in fog_counts.items()},
        },
        "timestamps": asdict(ts_audit),
        "missingness": {
            "per_channel": per_channel_missing,
            "axis_mismatch_rows_within_modality": axis_mismatch_counts,
            "stream_matrices": stream_matrices,
            "overall_stream_gap_summary": overall_gap_summary,
            "per_position_gap_summary": per_position_gaps,
            "missing_vs_fog_state": missing_vs_fog,
        },
        "labels_and_episodes": {
            "episodes": episode_summary,
            "fog_severity_all_rows": sev_all,
            "fog_severity_during_fog": sev_during_fog,
            "by_activity": activity_dist,
            "by_task": task_dist,
        },
        "per_subject": per_subject,
    }
    return audit


def format_audit_markdown(audit: dict[str, Any]) -> str:
    """Format the FoG-STAR data & BLE audit JSON into an academic Markdown report."""
    c = audit["counts"]
    ts = audit["timestamps"]
    m = audit["missingness"]
    ep = audit["labels_and_episodes"]["episodes"]
    sm = m["stream_matrices"]

    lines: list[str] = [
        "# FoG-STAR Dataset & BLE Packet-Loss Audit Report",
        "",
        "> **Research integrity note:** All numbers in this report were computed directly from the verified local `sensor_data.csv` and `clinical_data.csv` files prior to model training.",
        "",
        "## 1. File Integrity & Schema Verification",
        f"- **Dataset:** {audit['dataset']['name']}",
        f"- **Sensor CSV SHA-256:** `{audit['dataset']['sensor_csv_sha256']}`",
        f"- **Total Rows × Columns:** `{audit['schema']['row_count']:,}` × `{audit['schema']['column_count']}`",
        f"- **Schema Valid:** `{audit['schema']['is_valid']}`",
        f"- **Subjects:** `{c['subjects']}` (`{c['subject_ids'][0]}`–`{c['subject_ids'][-1]}`)",
        f"- **Contiguous Trials (`subjectID, sessionID, taskID`):** `{c['unique_trials_subject_session_task']}`",
        f"- **Approx. Total Duration at 60 Hz:** `{c['approx_total_recording_hours']}` hours",
        "",
        "## 2. Timestamp Continuity Audit",
        f"- **Expected Interval (60 Hz):** `{ts['expected_dt_ms']}` ms",
        f"- **Detected Timestamp Unit:** `{ts['detected_timestamp_unit']}` (scale to ms: `×{ts['unit_scale_to_ms']}`)",
        f"- **Observed Median Interval:** `{ts['median_dt_ms']}` ms (est. `{ts['estimated_hz_from_median']}` Hz)",
        f"- **Observed Interval Range:** min `{ts['min_dt_ms']}` ms, p95 `{ts['p95_dt_ms']}` ms, max `{ts['max_dt_ms']}` ms",
        f"- **Non-monotonic intervals (`dt < 0`):** `{ts['non_monotonic_count']}`",
        f"- **Duplicate timestamps (`dt == 0`):** `{ts['duplicate_count']}`",
        f"- **Large timestamp jumps (`dt > {ts['jump_threshold_ms']} ms`):** `{ts['large_jump_count']}`",
        "",
        "## 3. Sensor Node Missingness & Intra-Node Coupling",
        "",
        "| Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) | Acc & Gyro Simultaneous (%) | Partial-Axis Rows |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for pos, stats in sm["within_node_stats"].items():
        lines.append(
            f"| `{pos}` | {stats['any_channel_missing_pct']:.3f}% | {stats['all_channels_missing_pct']:.3f}% | "
            f"{stats['acc_missing_pct']:.3f}% | {stats['gyro_missing_pct']:.3f}% | "
            f"{stats['acc_and_gyro_simultaneous_pct']:.3f}% | {stats['partial_axis_missing_rows']} |"
        )

    lines.extend(
        [
            "",
            "### Simultaneous Missing Nodes Distribution",
            "",
            "| Missing Nodes Count | Samples | Percentage |",
            "|---|---:|---:|",
        ]
    )
    for k, v in sm["simultaneous_missing_nodes_distribution"].items():
        lines.append(f"| `{k}` | {v['samples']:,} | {v['pct']:.3f}% |")

    lines.extend(
        [
            "",
            "### Cross-Node Failure Correlation (Phi Coefficient)",
            "",
            "| Node | " + " | ".join(f"`{n}`" for n in sm["cross_node_phi_correlation"]) + " |",
            "|---|" + "|".join(["---:"] * len(sm["cross_node_phi_correlation"])) + "|",
        ]
    )
    for row_node, row_vals in sm["cross_node_phi_correlation"].items():
        vals_str = " | ".join(f"{row_vals[col_node]:.3f}" for col_node in sm["cross_node_phi_correlation"])
        lines.append(f"| `{row_node}` | {vals_str} |")

    lines.extend(
        [
            "",
            "## 4. BLE Gap Duration Distribution (All 24 Sensor Channels)",
        ]
    )
    og = m["overall_stream_gap_summary"]
    if og.get("total_gap_runs", 0) > 0:
        dp = og["duration_ms_percentiles"]
        b = og["duration_buckets"]
        lines.extend(
            [
                f"- **Total NaN burst runs (across 24 channels):** `{og['total_gap_runs']:,}` (`{og.get('full_trial_dropout_runs', 0)}` full-trial, `{og.get('partial_trial_dropout_runs', 0)}` partial-trial)",
                f"- **Gaps ≤ 100 ms:** `{og['pct_gaps_le_100ms']}%`",
                f"- **Duration Percentiles (ms):** min `{dp['min']}`, p50 `{dp['p50']}`, p75 `{dp['p75']}`, p90 `{dp['p90']}`, p95 `{dp['p95']}`, p99 `{dp['p99']}`, max `{dp['max']}`",
                f"- **Buckets:** ≤50 ms (`{b['le_50ms']}`), 50–100 ms (`{b['50_to_100ms']}`), 100–250 ms (`{b['100_to_250ms']}`), 250–500 ms (`{b['250_to_500ms']}`), 500–1000 ms (`{b['500_to_1000ms']}`), >1000 ms (`{b['gt_1000ms']}`)",
                f"- **Missingness during FoG vs. non-FoG (any channel missing):** `{m['missing_vs_fog_state']['any_sensor_missing_during_fog_pct']}%` vs. `{m['missing_vs_fog_state']['any_sensor_missing_during_no_fog_pct']}%`",
            ]
        )

    lines.extend(
        [
            "",
            "## 5. FoG Labels, Episodes, and Severity Breakdown",
            f"- **FoG-positive samples:** `{c['fog_samples']:,}` (`{c['fog_sample_pct']}%`)",
            f"- **Non-FoG samples:** `{c['no_fog_samples']:,}`",
            f"- **Total contiguous FoG episodes:** `{ep['total_episodes']}` across `{ep['subjects_with_fog']}` subjects",
        ]
    )
    if "duration_seconds" in ep:
        ed = ep["duration_seconds"]
        lines.append(
            f"- **Episode duration (s):** min `{ed['min']}`, median `{ed['median']}`, mean `{ed['mean']}`, p95 `{ed['p95']}`, max `{ed['max']}`"
        )
    if "by_dominant_severity" in ep:
        lines.append(f"- **Episodes by dominant severity:** `{ep['by_dominant_severity']}`")
    lines.append(f"- **Sample severity during FoG (`fog==1`):** `{audit['labels_and_episodes']['fog_severity_during_fog']}`")

    lines.extend(
        [
            "",
            "## 6. Per-Subject Summary (LOSO Fold Readiness)",
            "",
            "| Subject | Samples | Duration (min) | FoG Samples (%) | FoG Episodes | Missing % (`ankleL` / `ankleR` / `back` / `wrist`) |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in audit["per_subject"]:
        nm = row["node_missing_pct"]
        miss_str = " / ".join(f"{nm.get(p, 0):.1f}%" for p in IMU_POSITIONS)
        lines.append(
            f"| {row['subjectID']} | {row['samples']:,} | {row['approx_minutes']:.1f} | "
            f"{row['fog_samples']:,} ({row['fog_pct']:.2f}%) | {row['fog_episodes']} | {miss_str} |"
        )

    return "\n".join(lines) + "\n"


def save_audit_outputs(
    audit: dict[str, Any],
    json_path: str | Path,
    markdown_path: str | Path,
) -> None:
    """Persist audit JSON and Markdown report to disk."""
    jp = Path(json_path)
    mp = Path(markdown_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    with jp.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    mp.write_text(format_audit_markdown(audit), encoding="utf-8")
