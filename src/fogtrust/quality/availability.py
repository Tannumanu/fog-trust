"""Per-window channel and IMU-node availability diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import IMU_POSITIONS


def compute_window_availability(
    signal_tensor: np.ndarray,
    sensor_columns: Sequence[str],
    channel_min_valid_fraction: float = 0.80,
) -> pd.DataFrame:
    """Compute per-channel and per-IMU-node availability indicators for each window.

    Returns a DataFrame aligned with windows containing usable channel count and
    binary node availability flags (e.g., node_ankleL_available).
    """
    n_win, w_len, n_ch = signal_tensor.shape
    cols = list(sensor_columns)
    finite_mask = np.isfinite(signal_tensor)  # (n_win, w_len, n_ch)
    channel_valid_frac = np.mean(finite_mask, axis=1)  # (n_win, n_ch)
    channel_usable = channel_valid_frac >= channel_min_valid_fraction

    data: dict[str, np.ndarray] = {
        "usable_channel_count": np.sum(channel_usable, axis=1).astype(np.int64),
        "total_selected_channels": np.full(n_win, n_ch, dtype=np.int64),
    }

    # Group channels by IMU position
    col_to_idx = {c: i for i, c in enumerate(cols)}
    avail_pos_counts = np.zeros(n_win, dtype=np.int64)
    active_pos_total = 0

    for pos in IMU_POSITIONS:
        pos_indices = [col_to_idx[c] for c in cols if c.startswith(f"{pos}_")]
        if not pos_indices:
            continue
        active_pos_total += 1
        # A node is considered available if at least half of its selected channels are usable
        pos_usable_cnt = np.sum(channel_usable[:, pos_indices], axis=1)
        pos_avail = pos_usable_cnt >= max(1, (len(pos_indices) + 1) // 2)
        data[f"node_{pos}_available"] = pos_avail.astype(bool)
        avail_pos_counts += pos_avail.astype(np.int64)

    data["available_imu_count"] = avail_pos_counts
    data["total_selected_imus"] = np.full(n_win, active_pos_total, dtype=np.int64)
    return pd.DataFrame(data)
