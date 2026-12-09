"""Bounded short-gap interpolation with explicit reconstruction masks."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from fogtrust.quality.gap_detection import _extract_runs_from_bool_mask


def bounded_short_gap_interpolate(
    df: pd.DataFrame,
    sensor_columns: Sequence[str],
    short_gap_limit_ms: float = 100.0,
    expected_hz: float = 60.0,
    group_cols: Sequence[str] = ("subjectID", "sessionID", "taskID"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linearly interpolate only interior NaN runs <= short_gap_limit_ms within each trial.

    Long gaps (> short_gap_limit_ms) and leading/trailing gaps at trial boundaries remain NaN.
    Returns (interpolated_df, interpolated_mask_df) where mask is True strictly for
    samples reconstructed by interpolation.
    """
    max_gap_samples = max(0, int(round(short_gap_limit_ms * expected_hz / 1000.0)))
    out_df = df.copy()
    mask_df = pd.DataFrame(
        False,
        index=df.index,
        columns=list(sensor_columns),
        dtype=bool,
    )

    if max_gap_samples == 0 or len(df) == 0:
        return out_df, mask_df

    cols = list(sensor_columns)
    for _, grp in df.groupby(list(group_cols), sort=False):
        idx = grp.index
        n = len(idx)
        if n < 3:
            continue

        block = grp[cols].to_numpy(dtype=np.float64, copy=True)
        block_mask = np.zeros((n, len(cols)), dtype=bool)

        for col_j in range(len(cols)):
            arr = block[:, col_j]
            na_mask = ~np.isfinite(arr)
            if not np.any(na_mask):
                continue

            runs = _extract_runs_from_bool_mask(na_mask)
            for start_i, end_i in runs:
                run_len = end_i - start_i
                # Strictly interior to trial AND bounded by max_gap_samples
                if start_i > 0 and end_i < n and run_len <= max_gap_samples:
                    left_val = arr[start_i - 1]
                    right_val = arr[end_i]
                    if np.isfinite(left_val) and np.isfinite(right_val):
                        interp_vals = np.linspace(
                            left_val, right_val, run_len + 2, dtype=np.float64
                        )[1:-1]
                        arr[start_i:end_i] = interp_vals
                        block_mask[start_i:end_i, col_j] = True

        out_df.loc[idx, cols] = block
        mask_df.loc[idx, cols] = block_mask

    return out_df, mask_df
