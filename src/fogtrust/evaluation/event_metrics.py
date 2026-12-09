"""Three-state event reconstruction (NO_FOG / FOG / UNCERTAIN_GAP) and episode evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fogtrust.data.schema import SEVERITY_LABELS
from fogtrust.robustness.strategies import (
    PRED_FOG,
    REASON_SENSOR_DROPOUT,
)

STATE_NO_FOG = "NO_FOG"
STATE_FOG = "FOG"
STATE_UNCERTAIN = "UNCERTAIN_GAP"


@dataclass(frozen=True)
class EventEvalConfig:
    """Parameters governing episode reconstruction and ground-truth matching."""

    merge_gap_seconds: float = 1.0
    min_episode_seconds: float = 1.0
    max_uncertain_bridge_ms: float = 2000.0
    overlap_threshold: float = 0.1
    min_consecutive_fog_windows: int = 1


def extract_ground_truth_episodes(
    df_raw: pd.DataFrame,
    expected_hz: float = 60.0,
    unit_scale_to_ms: float = 1000.0,
) -> pd.DataFrame:
    """Extract contiguous annotated FoG episodes directly from raw sample labels."""
    episodes: list[dict[str, Any]] = []
    dt_ms = 1000.0 / expected_hz

    for keys, grp in df_raw.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        grp_s = grp.sort_values("timestamp", kind="mergesort")
        fog = grp_s["fog"].to_numpy() == 1
        if not np.any(fog):
            continue

        padded = np.concatenate(([False], fog, [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        ts_ms = grp_s["timestamp"].to_numpy(dtype=np.float64) * unit_scale_to_ms
        sev = grp_s["fog_severity"].to_numpy() if "fog_severity" in grp_s.columns else None
        act = grp_s["activity"].to_numpy() if "activity" in grp_s.columns else None

        for ep_idx, (s_i, e_i) in enumerate(zip(starts, ends)):
            dom_sev = 0
            if sev is not None:
                v = sev[s_i:e_i]
                v = v[np.isfinite(v) & (v > 0)]
                if len(v) > 0:
                    vals, cnts = np.unique(v.astype(int), return_counts=True)
                    dom_sev = int(vals[np.argmax(cnts)])
            dom_act = 0
            if act is not None:
                va = act[s_i:e_i]
                va = va[np.isfinite(va)]
                if len(va) > 0:
                    vals, cnts = np.unique(va.astype(int), return_counts=True)
                    dom_act = int(vals[np.argmax(cnts)])

            start_ms = float(ts_ms[s_i])
            end_ms = float(ts_ms[e_i - 1]) + dt_ms
            episodes.append(
                {
                    "gt_episode_id": len(episodes),
                    "subjectID": int(keys[0]),
                    "sessionID": int(keys[1]),
                    "taskID": int(keys[2]),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": round(end_ms - start_ms, 2),
                    "dominant_severity": dom_sev,
                    "severity_name": SEVERITY_LABELS.get(dom_sev, "Unknown"),
                    "dominant_activity": dom_act,
                }
            )

    if not episodes:
        return pd.DataFrame(
            columns=[
                "gt_episode_id",
                "subjectID",
                "sessionID",
                "taskID",
                "start_ms",
                "end_ms",
                "duration_ms",
                "dominant_severity",
                "severity_name",
                "dominant_activity",
            ]
        )
    return pd.DataFrame.from_records(episodes)


def reconstruct_three_state_events(
    predictions_df: pd.DataFrame,
    cfg: EventEvalConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct predicted FoG episodes and uncertain gaps without false splitting.

    If two FOG runs are separated by an UNCERTAIN_GAP <= max_uncertain_bridge_ms, they
    merge into ONE logical predicted episode while preserving the uncertain interval
    explicitly in uncertain_intervals rather than converting it into confirmed FOG.
    """
    ecfg = cfg or EventEvalConfig()
    merge_gap_ms = ecfg.merge_gap_seconds * 1000.0
    min_ep_ms = ecfg.min_episode_seconds * 1000.0

    pred_episodes: list[dict[str, Any]] = []
    uncertain_intervals: list[dict[str, Any]] = []

    req = {"subjectID", "sessionID", "taskID", "window_start_ms", "window_end_ms", "predicted_label"}
    if predictions_df.empty or not req.issubset(predictions_df.columns):
        return pd.DataFrame(), pd.DataFrame()

    for keys, grp in predictions_df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        subj, sess, task = int(keys[0]), int(keys[1]), int(keys[2])
        g = grp.sort_values("window_start_ms", kind="mergesort").reset_index(drop=True)

        # Map each window to 3-state machine
        states: list[str] = []
        reasons: list[str] = []
        for _, row in g.iterrows():
            if row["predicted_label"] == PRED_FOG:
                states.append(STATE_FOG)
                reasons.append("NONE")
            elif bool(row.get("is_abstained", False)):
                states.append(STATE_UNCERTAIN)
                reasons.append(str(row.get("abstention_reason", REASON_SENSOR_DROPOUT)))
            else:
                states.append(STATE_NO_FOG)
                reasons.append("NONE")

        # Collapse contiguous runs of same state
        has_act_col = "dominant_activity" in g.columns
        runs: list[dict[str, Any]] = []
        for idx, st in enumerate(states):
            ws = float(g.loc[idx, "window_start_ms"])
            we = float(g.loc[idx, "window_end_ms"])
            act_val = (
                int(g.loc[idx, "dominant_activity"])
                if has_act_col and pd.notna(g.loc[idx, "dominant_activity"])
                else -1
            )
            if (
                not runs
                or runs[-1]["state"] != st
                or ws > (runs[-1]["end_ms"] + 1e-6)
            ):
                runs.append(
                    {
                        "state": st,
                        "start_ms": ws,
                        "end_ms": we,
                        "reasons": [reasons[idx]],
                        "n_windows": 1,
                        "window_spans": [(ws, we)],
                        "activities": [act_val] if act_val >= 0 else [],
                    }
                )
            else:
                runs[-1]["end_ms"] = max(runs[-1]["end_ms"], we)
                runs[-1]["reasons"].append(reasons[idx])
                runs[-1]["n_windows"] += 1
                runs[-1]["window_spans"].append((ws, we))
                if act_val >= 0:
                    runs[-1]["activities"].append(act_val)

        # Record all UNCERTAIN_GAP intervals explicitly (before persistence demotion)
        for r in runs:
            if r["state"] == STATE_UNCERTAIN:
                is_dropout = any(rs == REASON_SENSOR_DROPOUT for rs in r["reasons"])
                uncertain_intervals.append(
                    {
                        "subjectID": subj,
                        "sessionID": sess,
                        "taskID": task,
                        "start_ms": r["start_ms"],
                        "end_ms": r["end_ms"],
                        "duration_ms": round(r["end_ms"] - r["start_ms"], 2),
                        "primary_reason": REASON_SENSOR_DROPOUT if is_dropout else "AMBIGUOUS_MOTION",
                    }
                )

        # Optional persistence filter: demote isolated short FOG runs (< min_consecutive_fog_windows)
        if ecfg.min_consecutive_fog_windows > 1:
            demoted: list[dict[str, Any]] = []
            for r in runs:
                rr = dict(r)
                if rr["state"] == STATE_FOG and rr["n_windows"] < ecfg.min_consecutive_fog_windows:
                    rr["state"] = STATE_NO_FOG
                    rr["reasons"] = ["NONE"] * len(rr["reasons"])
                if demoted and demoted[-1]["state"] == rr["state"] == STATE_NO_FOG:
                    demoted[-1]["end_ms"] = max(demoted[-1]["end_ms"], rr["end_ms"])
                    demoted[-1]["reasons"].extend(rr["reasons"])
                    demoted[-1]["n_windows"] += rr["n_windows"]
                    demoted[-1]["window_spans"].extend(rr["window_spans"])
                    demoted[-1]["activities"].extend(rr["activities"])
                else:
                    demoted.append(rr)
            runs = demoted

        # Reconstruct logical FOG episodes across short NO_FOG and bounded UNCERTAIN_GAP runs
        trial_eps: list[dict[str, Any]] = []
        i = 0
        while i < len(runs):
            if runs[i]["state"] != STATE_FOG:
                i += 1
                continue

            cur_start = runs[i]["start_ms"]
            cur_end = runs[i]["end_ms"]
            confirmed_ms = runs[i]["end_ms"] - runs[i]["start_ms"]
            bridged_uncertain_ms = 0.0
            n_bridged_gaps = 0
            ep_activities = list(runs[i]["activities"])
            j = i + 1

            while j < len(runs):
                if runs[j]["state"] == STATE_FOG:
                    if (runs[j]["start_ms"] - cur_end) <= merge_gap_ms:
                        cur_end = max(cur_end, runs[j]["end_ms"])
                        confirmed_ms += runs[j]["end_ms"] - runs[j]["start_ms"]
                        ep_activities.extend(runs[j]["activities"])
                        j += 1
                        continue
                    break

                # Scan across one or more consecutive non-FOG runs (e.g., NO_FOG + UNCERTAIN_GAP)
                k = j
                no_fog_ms = 0.0
                unc_ms = 0.0
                unc_cnt = 0
                while k < len(runs) and runs[k]["state"] != STATE_FOG:
                    rdur = runs[k]["end_ms"] - runs[k]["start_ms"]
                    if runs[k]["state"] == STATE_NO_FOG:
                        no_fog_ms += rdur
                    else:
                        unc_ms += rdur
                        unc_cnt += 1
                    k += 1

                if k < len(runs) and runs[k]["state"] == STATE_FOG:
                    total_bridge_span = runs[k]["start_ms"] - cur_end
                    unlabelled_gap = max(0.0, total_bridge_span - no_fog_ms - unc_ms)
                    can_bridge = (
                        total_bridge_span <= merge_gap_ms
                        if unc_cnt == 0
                        else (unc_ms <= ecfg.max_uncertain_bridge_ms and (no_fog_ms + unlabelled_gap) <= merge_gap_ms)
                    )
                    if can_bridge:
                        cur_end = max(cur_end, runs[k]["end_ms"])
                        confirmed_ms += runs[k]["end_ms"] - runs[k]["start_ms"]
                        bridged_uncertain_ms += unc_ms
                        n_bridged_gaps += unc_cnt
                        ep_activities.extend(runs[k]["activities"])
                        j = k + 1
                        continue
                break

            if confirmed_ms >= min_ep_ms:
                dom_act = -1
                if ep_activities:
                    vals, cnts = np.unique(np.asarray(ep_activities, dtype=int), return_counts=True)
                    dom_act = int(vals[np.argmax(cnts)])
                trial_eps.append(
                    {
                        "pred_episode_id": len(pred_episodes) + len(trial_eps),
                        "subjectID": subj,
                        "sessionID": sess,
                        "taskID": task,
                        "start_ms": cur_start,
                        "end_ms": cur_end,
                        "duration_ms": round(cur_end - cur_start, 2),
                        "confirmed_fog_ms": round(confirmed_ms, 2),
                        "bridged_uncertain_ms": round(bridged_uncertain_ms, 2),
                        "bridged_uncertain_gap_count": n_bridged_gaps,
                        "dominant_activity": dom_act,
                    }
                )
            i = j

        pred_episodes.extend(trial_eps)

    pred_df = pd.DataFrame.from_records(pred_episodes) if pred_episodes else pd.DataFrame(
        columns=[
            "pred_episode_id",
            "subjectID",
            "sessionID",
            "taskID",
            "start_ms",
            "end_ms",
            "duration_ms",
            "confirmed_fog_ms",
            "bridged_uncertain_ms",
            "bridged_uncertain_gap_count",
            "dominant_activity",
        ]
    )
    unc_df = pd.DataFrame.from_records(uncertain_intervals) if uncertain_intervals else pd.DataFrame(
        columns=[
            "subjectID",
            "sessionID",
            "taskID",
            "start_ms",
            "end_ms",
            "duration_ms",
            "primary_reason",
        ]
    )
    return pred_df, unc_df


def evaluate_events(
    gt_episodes_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    total_recording_hours: float,
    cfg: EventEvalConfig | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Match predicted 3-state episodes to ground-truth episodes with failure attribution."""
    ecfg = cfg or EventEvalConfig()
    pred_df, unc_df = reconstruct_three_state_events(predictions_df, cfg=ecfg)

    # Calculate covered hours (non-abstained span approx)
    if not predictions_df.empty and "is_abstained" in predictions_df.columns:
        covered_frac = float(np.mean(~predictions_df["is_abstained"].to_numpy(dtype=bool)))
    else:
        covered_frac = 1.0
    covered_hours = max(1e-6, total_recording_hours * covered_frac)
    total_hours = max(1e-6, total_recording_hours)

    # Precompute causal FOG alert trigger windows (window_start_ms, window_end_ms) per trial
    # Respecting min_consecutive_fog_windows persistence requirement
    trigger_windows_by_trial: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    if not predictions_df.empty and {"subjectID", "sessionID", "taskID", "window_start_ms", "window_end_ms", "predicted_label"}.issubset(predictions_df.columns):
        k_req = max(1, int(ecfg.min_consecutive_fog_windows))
        for keys, grp in predictions_df.groupby(["subjectID", "sessionID", "taskID"], sort=False):
            g_sorted = grp.sort_values("window_start_ms", kind="mergesort").reset_index(drop=True)
            t_key = (int(keys[0]), int(keys[1]), int(keys[2]))
            trig_list: list[tuple[float, float]] = []
            run_buf: list[tuple[float, float]] = []
            for _, wrow in g_sorted.iterrows():
                ws_t = float(wrow["window_start_ms"])
                we_t = float(wrow["window_end_ms"])
                if wrow["predicted_label"] == PRED_FOG:
                    if run_buf and ws_t > (run_buf[-1][1] + 1e-6):
                        if len(run_buf) >= k_req:
                            trig_list.extend(run_buf[k_req - 1 :])
                        run_buf = []
                    run_buf.append((ws_t, we_t))
                else:
                    if len(run_buf) >= k_req:
                        trig_list.extend(run_buf[k_req - 1 :])
                    run_buf = []
            if len(run_buf) >= k_req:
                trig_list.extend(run_buf[k_req - 1 :])
            trigger_windows_by_trial[t_key] = trig_list

    matched_pred_ids: set[int] = set()
    gt_outcomes: list[dict[str, Any]] = []

    for _, gt in gt_episodes_df.iterrows():
        subj, sess, task = int(gt["subjectID"]), int(gt["sessionID"]), int(gt["taskID"])
        gs, ge = float(gt["start_ms"]), float(gt["end_ms"])
        gdur = max(1.0, ge - gs)

        trial_preds = pred_df[
            (pred_df["subjectID"] == subj)
            & (pred_df["sessionID"] == sess)
            & (pred_df["taskID"] == task)
        ] if not pred_df.empty else pd.DataFrame()

        # Always compute true dropout overlap fraction regardless of DETECTED vs missed outcome
        trial_unc = unc_df[
            (unc_df["subjectID"] == subj)
            & (unc_df["sessionID"] == sess)
            & (unc_df["taskID"] == task)
            & (unc_df["primary_reason"] == REASON_SENSOR_DROPOUT)
        ] if not unc_df.empty else pd.DataFrame()

        dropout_ov = 0.0
        for _, ur in trial_unc.iterrows():
            dropout_ov += max(0.0, min(ge, float(ur["end_ms"])) - max(gs, float(ur["start_ms"])))
        dropout_frac = min(1.0, dropout_ov / gdur)

        best_overlap = 0.0
        best_pred_row = None
        for _, pr in trial_preds.iterrows():
            ov = max(0.0, min(ge, float(pr["end_ms"])) - max(gs, float(pr["start_ms"])))
            if ov > best_overlap:
                best_overlap = ov
                best_pred_row = pr

        overlap_frac = best_overlap / gdur
        if best_pred_row is not None and (overlap_frac >= ecfg.overlap_threshold or best_overlap >= 500.0):
            # Mark all overlapping predicted episodes as TP-matched so double-counting doesn't inflate FP
            for _, pr in trial_preds.iterrows():
                ov = max(0.0, min(ge, float(pr["end_ms"])) - max(gs, float(pr["start_ms"])))
                if ov > 0:
                    matched_pred_ids.add(int(pr["pred_episode_id"]))

            # Causal detection delay: earliest overlapping trigger window's window_end_ms - gt_start_ms
            trig_wins = trigger_windows_by_trial.get((subj, sess, task), [])
            overlapping_trigger_ends = [
                we for (ws, we) in trig_wins if min(ge, we) > max(gs, ws)
            ]
            if overlapping_trigger_ends:
                delay_ms = float(min(overlapping_trigger_ends)) - gs
            else:
                delay_ms = float(best_pred_row["end_ms"]) - gs

            gt_outcomes.append(
                {
                    **gt.to_dict(),
                    "outcome": "DETECTED",
                    "overlap_fraction": round(overlap_frac, 3),
                    "detection_delay_ms": round(delay_ms, 1),
                    "dropout_overlap_fraction": round(dropout_frac, 3),
                }
            )
            continue

        outcome = "UNCERTAIN_SENSOR_LOSS" if dropout_frac >= 0.50 else "MISSED_MODEL_ERROR"
        gt_outcomes.append(
            {
                **gt.to_dict(),
                "outcome": outcome,
                "overlap_fraction": round(overlap_frac, 3),
                "detection_delay_ms": np.nan,
                "dropout_overlap_fraction": round(dropout_frac, 3),
            }
        )

    if gt_outcomes:
        gt_eval_df = pd.DataFrame.from_records(gt_outcomes)
    else:
        gt_eval_df = gt_episodes_df.copy()
        for col_name in ("outcome", "overlap_fraction", "detection_delay_ms", "dropout_overlap_fraction"):
            gt_eval_df[col_name] = pd.Series(dtype=object if col_name == "outcome" else float)

    if not pred_df.empty:
        pred_df = pred_df.copy()
        pred_df["is_matched_tp"] = pred_df["pred_episode_id"].isin(matched_pred_ids)
    else:
        pred_df["is_matched_tp"] = pd.Series(dtype=bool)

    n_gt = int(len(gt_eval_df))
    n_detected = int((gt_eval_df["outcome"] == "DETECTED").sum()) if n_gt > 0 else 0
    n_missed_model = int((gt_eval_df["outcome"] == "MISSED_MODEL_ERROR").sum()) if n_gt > 0 else 0
    n_uncertain_loss = int((gt_eval_df["outcome"] == "UNCERTAIN_SENSOR_LOSS").sum()) if n_gt > 0 else 0

    n_pred = int(len(pred_df))
    n_pred_tp = int(pred_df["is_matched_tp"].sum()) if n_pred > 0 else 0
    n_fp = n_pred - n_pred_tp

    if n_gt > 0:
        delays = gt_eval_df.loc[gt_eval_df["outcome"] == "DETECTED", "detection_delay_ms"].dropna()
        med_delay = round(float(np.median(delays)), 1) if len(delays) > 0 else None
    else:
        med_delay = None

    # Severity breakdown across Shuffling / Trembling / Akinesia
    by_severity: dict[str, dict[str, Any]] = {}
    if n_gt > 0 and "severity_name" in gt_eval_df.columns:
        for sev_name, sgrp in gt_eval_df.groupby("severity_name"):
            tot = int(len(sgrp))
            det = int((sgrp["outcome"] == "DETECTED").sum())
            mod_err = int((sgrp["outcome"] == "MISSED_MODEL_ERROR").sum())
            sens_loss = int((sgrp["outcome"] == "UNCERTAIN_SENSOR_LOSS").sum())
            by_severity[str(sev_name)] = {
                "total": tot,
                "detected": det,
                "missed_model_error": mod_err,
                "uncertain_sensor_loss": sens_loss,
                "event_recall": round(det / tot, 4) if tot > 0 else None,
            }

    evaluable_gt = n_detected + n_missed_model
    # Activity-level FP breakdown across predicted episodes and windows when dominant_activity exists
    false_events_by_activity: dict[str, int] = {}
    if not pred_df.empty and "dominant_activity" in pred_df.columns:
        fp_eps = pred_df[~pred_df["is_matched_tp"]]
        for act_id, agrp in fp_eps.groupby("dominant_activity"):
            if int(act_id) >= 0:
                false_events_by_activity[str(int(act_id))] = int(len(agrp))

    summary: dict[str, Any] = {
        "total_gt_episodes": n_gt,
        "detected_event_count": n_detected,
        "missed_model_error_count": n_missed_model,
        "uncertain_sensor_loss_count": n_uncertain_loss,
        "predicted_event_count": n_pred,
        "matched_predicted_event_count": n_pred_tp,
        "false_event_count": n_fp,
        "event_recall": round(n_detected / n_gt, 4) if n_gt > 0 else None,
        "event_recall_on_observed_episodes": (
            round(n_detected / evaluable_gt, 4) if evaluable_gt > 0 else None
        ),
        "event_precision": round(n_pred_tp / n_pred, 4) if n_pred > 0 else None,
        "false_alerts_per_total_hour": round(n_fp / total_hours, 2),
        "false_alerts_per_covered_hour": round(n_fp / covered_hours, 2),
        "median_detection_delay_ms": med_delay,
        "by_severity": by_severity,
        "false_events_by_activity": false_events_by_activity,
    }
    return summary, gt_eval_df, pred_df
