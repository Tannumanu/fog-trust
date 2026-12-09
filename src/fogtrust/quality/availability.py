"""Per-window channel, modality, and IMU-node availability diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import IMU_POSITIONS, IMU_SENSORS


def compute_window_availability(
    signal_tensor: np.ndarray,
    sensor_columns: Sequence[str],
    channel_min_valid_fraction: float = 0.80,
) -> pd.DataFrame:
    """Compute per-channel, per-modality, and per-IMU-node availability for each window.

    A node is marked available only when ALL present axes of each selected sensor
    modality (acc / gyro) satisfy `channel_min_valid_fraction`, preventing partial-axis
    or single-modality dropouts from masquerading as intact IMU nodes.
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

    col_to_idx = {c: i for i, c in enumerate(cols)}
    avail_pos_counts = np.zeros(n_win, dtype=np.int64)
    active_pos_total = 0

    for pos in IMU_POSITIONS:
        pos_indices = [col_to_idx[c] for c in cols if c.startswith(f"{pos}_")]
        if not pos_indices:
            continue
        active_pos_total += 1
        pos_avail = np.ones(n_win, dtype=bool)
        for sensor in IMU_SENSORS:
            mod_indices = [col_to_idx[c] for c in cols if c.startswith(f"{pos}_{sensor}_")]
            if not mod_indices:
                continue
            mod_ok = np.all(channel_usable[:, mod_indices], axis=1)
            data[f"node_{pos}_{sensor}_available"] = mod_ok.astype(bool)
            pos_avail = pos_avail & mod_ok

        data[f"node_{pos}_available"] = pos_avail.astype(bool)
        avail_pos_counts += pos_avail.astype(np.int64)

    data["available_imu_count"] = avail_pos_counts
    data["total_selected_imus"] = np.full(n_win, active_pos_total, dtype=np.int64)
    return pd.DataFrame(data)
