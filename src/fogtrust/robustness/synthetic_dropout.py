"""Empirical BLE dropout replay and Markov/burst synthetic stress-test simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import IMU_POSITIONS, IMU_SENSORS


@dataclass(frozen=True)
class SyntheticDropoutSpec:
    """Configuration for controlled synthetic BLE packet-loss stress tests."""

    method: str = "markov_burst"  # 'markov_burst' or 'empirical_replay'
    mean_burst_ms: float = 250.0
    target_dropout_rate: float = 0.15
    correlate_ankleL_back: bool = True
    ankleL_back_co_drop_prob: float = 0.80
    expected_hz: float = 60.0
    seed: int = 42


def _extract_observed_trial_masks(
    df_source: pd.DataFrame,
    positions: Sequence[str] = IMU_POSITIONS,
) -> list[np.ndarray]:
    """Extract binary node-missingness masks per trial that actually contain dropouts."""
    masks: list[np.ndarray] = []
    for _, grp in df_source.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        node_cols = [f"{p}_acc_x" for p in positions if f"{p}_acc_x" in grp.columns]
        if not node_cols:
            continue
        m = grp[node_cols].isna().to_numpy(dtype=bool)
        if np.any(m):
            masks.append(m)
    return masks


def apply_empirical_dropout_replay(
    df_target: pd.DataFrame,
    df_mask_pool: pd.DataFrame,
    positions: Sequence[str] = IMU_POSITIONS,
    seed: int = 42,
    scale_burst_len: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Method A: Replay observed dropout mask templates from `df_mask_pool` onto `df_target`.

    To prevent leakage, `df_mask_pool` should contain training participants only when
    corrupting held-out evaluation folds.
    """
    rng = np.random.default_rng(seed)
    out = df_target.copy()
    mask_templates = _extract_observed_trial_masks(df_mask_pool, positions=positions)
    if not mask_templates:
        return out, {
            "is_synthetic": True,
            "method": "empirical_replay",
            "applied_burst_count": 0,
            "seed": seed,
        }

    total_bursts = 0
    for _, grp in out.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        idx = grp.index
        n = len(idx)
        tpl = mask_templates[int(rng.integers(0, len(mask_templates)))]
        # Tile or slice observed mask template with a random circular shift
        if len(tpl) >= n:
            start_off = int(rng.integers(0, len(tpl) - n + 1))
            sampled_mask = tpl[start_off : start_off + n]
        else:
            reps = (n // len(tpl)) + 1
            sampled_mask = np.tile(tpl, (reps, 1))[:n]

        if scale_burst_len is not None and scale_burst_len < 1.0:
            # Optional thinning while keeping template position structure
            keep = rng.random(sampled_mask.shape) < scale_burst_len
            sampled_mask = sampled_mask & keep

        for p_idx, pos in enumerate(positions):
            if p_idx >= sampled_mask.shape[1]:
                continue
            drop_rows = sampled_mask[:, p_idx]
            if not np.any(drop_rows):
                continue
            total_bursts += 1
            pos_cols = [
                f"{pos}_{s}_{a}"
                for s in IMU_SENSORS
                for a in ("x", "y", "z")
                if f"{pos}_{s}_{a}" in out.columns
            ]
            if pos_cols:
                out.loc[idx[drop_rows], pos_cols] = np.nan

    return out, {
        "is_synthetic": True,
        "method": "empirical_replay",
        "applied_node_trial_masks": total_bursts,
        "seed": seed,
    }


def apply_markov_burst_dropout(
    df_target: pd.DataFrame,
    spec: SyntheticDropoutSpec,
    positions: Sequence[str] = IMU_POSITIONS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Method B: Simulate two-state Markov BLE burst packet drops on `df_target`.

    Models correlated burst outages (rather than independent single-sample deletion),
    optionally preserving FoG-STAR's empirical ankleL–back co-failure coupling.
    """
    rng = np.random.default_rng(spec.seed)
    out = df_target.copy()

    mean_burst_samples = max(1.0, (spec.mean_burst_ms / 1000.0) * spec.expected_hz)
    # Two-state Markov chain: p_10 = 1 / E[burst_len], p_01 chosen to match steady-state dropout_rate
    p_10 = min(1.0, 1.0 / mean_burst_samples)
    rate = float(np.clip(spec.target_dropout_rate, 0.0, 0.90))
    p_01 = (rate * p_10) / max(1e-6, 1.0 - rate) if rate > 0 else 0.0
    p_01 = min(1.0, p_01)

    total_burst_events = 0
    total_dropped_node_samples = 0
    pos_list = list(positions)

    for _, grp in out.groupby(["subjectID", "sessionID", "taskID"], sort=False):
        idx = grp.index
        n = len(idx)
        node_drops: dict[str, np.ndarray] = {}

        for pos in pos_list:
            state = 0
            mask = np.zeros(n, dtype=bool)
            rand_vals = rng.random(n)
            for t in range(n):
                if state == 0:
                    if rand_vals[t] < p_01:
                        state = 1
                        total_burst_events += 1
                else:
                    if rand_vals[t] < p_10:
                        state = 0
                mask[t] = (state == 1)
            node_drops[pos] = mask

        # Apply empirical ankleL -> back co-failure coupling if requested
        if spec.correlate_ankleL_back and "ankleL" in node_drops and "back" in node_drops:
            if rng.random() < spec.ankleL_back_co_drop_prob:
                node_drops["back"] = node_drops["back"] | node_drops["ankleL"]

        for pos, mask in node_drops.items():
            if not np.any(mask):
                continue
            total_dropped_node_samples += int(np.sum(mask))
            pos_cols = [
                f"{pos}_{s}_{a}"
                for s in IMU_SENSORS
                for a in ("x", "y", "z")
                if f"{pos}_{s}_{a}" in out.columns
            ]
            if pos_cols:
                out.loc[idx[mask], pos_cols] = np.nan

    return out, {
        "is_synthetic": True,
        "method": "markov_burst",
        "mean_burst_ms": spec.mean_burst_ms,
        "target_dropout_rate": spec.target_dropout_rate,
        "correlate_ankleL_back": spec.correlate_ankleL_back,
        "total_burst_events": total_burst_events,
        "total_dropped_node_samples": total_dropped_node_samples,
        "seed": spec.seed,
    }
