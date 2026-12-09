"""Lightweight, interpretable time-domain, spectral, and quality-aware window features."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd

from fogtrust.data.schema import IMU_POSITIONS, IMU_SENSORS
from fogtrust.preprocessing.windowing import WindowDataset
from fogtrust.quality.quality_score import QualityConfig, score_windows

FORBIDDEN_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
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
        "fog",
        "fog_severity",
        "dominant_severity",
        "dominant_activity",
        "activity",
        "timestamp",
    }
)


def _compute_freeze_features_1d(
    mag_matrix: np.ndarray,
    fs: float,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Freeze Index (3–8 Hz / 0.5–3 Hz power) for (n_win, w_len) magnitude signals.

    Windows with fewer than 75% valid observations emit NaN rather than spurious 0.0.
    """
    n_win, w_len = mag_matrix.shape
    freeze_idx = np.full(n_win, np.nan, dtype=np.float64)
    freeze_pwr = np.full(n_win, np.nan, dtype=np.float64)
    loco_pwr = np.full(n_win, np.nan, dtype=np.float64)

    if w_len < 16:
        return freeze_idx, freeze_pwr, loco_pwr

    freqs = np.fft.rfftfreq(w_len, d=1.0 / fs)
    loco_mask = (freqs >= 0.5) & (freqs < 3.0)
    freeze_mask = (freqs >= 3.0) & (freqs <= 8.0)
    hann = np.hanning(w_len)

    # Identify windows with >= 75% valid points in magnitude signal
    valid_frac = np.mean(valid_mask, axis=1)
    eligible = np.where(valid_frac >= 0.75)[0]
    if len(eligible) == 0:
        return freeze_idx, freeze_pwr, loco_pwr

    # Batch FFT for fully valid eligible windows (vast majority)
    fully_valid_eligible = eligible[valid_frac[eligible] == 1.0]
    if len(fully_valid_eligible) > 0:
        sigs = mag_matrix[fully_valid_eligible]
        sigs = sigs - np.mean(sigs, axis=1, keepdims=True)
        specs = np.abs(np.fft.rfft(sigs * hann[None, :], axis=1)) ** 2
        l_ps = np.sum(specs[:, loco_mask], axis=1)
        f_ps = np.sum(specs[:, freeze_mask], axis=1)
        loco_pwr[fully_valid_eligible] = l_ps
        freeze_pwr[fully_valid_eligible] = f_ps
        freeze_idx[fully_valid_eligible] = f_ps / (l_ps + 1e-8)

    partial_eligible = eligible[valid_frac[eligible] < 1.0]
    if len(partial_eligible) > 0:
        idx_all = np.arange(w_len, dtype=np.float64)
        for i in partial_eligible:
            sig = mag_matrix[i].copy()
            v = valid_mask[i]
            sig = np.interp(idx_all, idx_all[v], sig[v])
            sig = sig - np.mean(sig)
            spec = np.abs(np.fft.rfft(sig * hann)) ** 2
            l_p = float(np.sum(spec[loco_mask]))
            f_p = float(np.sum(spec[freeze_mask]))
            loco_pwr[i] = l_p
            freeze_pwr[i] = f_p
            freeze_idx[i] = f_p / (l_p + 1e-8)

    return freeze_idx, freeze_pwr, loco_pwr


def extract_window_features(
    wdata: WindowDataset,
    quality_df: pd.DataFrame | None = None,
    qcfg: QualityConfig | None = None,
    include_spectral: bool = True,
    fill_unavailable: float | None = None,
    min_valid_samples_per_channel: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract interpretable time-domain, Freeze Index, and missingness features per window.

    Returns (X_df, quality_df). Metadata columns and target labels are never added to X_df.
    When fill_unavailable is None, channels with fewer than `min_valid_samples_per_channel`
    valid observations emit NaN for signal statistics (to be imputed strictly inside each
    training fold) while keeping availability and missing-fraction features finite.
    """
    n_win, w_len, n_ch = wdata.signal_tensor.shape
    q_df = quality_df if quality_df is not None else score_windows(wdata, qcfg=qcfg)

    if n_win == 0:
        return pd.DataFrame(), q_df

    sig = wdata.signal_tensor  # (n_win, w_len, n_ch)
    finite_mask = np.isfinite(sig)
    valid_counts = np.sum(finite_mask, axis=1)  # (n_win, n_ch)
    ch_missing_frac = 1.0 - (valid_counts / float(w_len))
    ch_interp_frac = np.mean(wdata.interpolated_mask_tensor, axis=1)
    ch_unavailable = valid_counts < min_valid_samples_per_channel

    features: dict[str, np.ndarray] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ch_mean = np.nanmean(sig, axis=1)
        ch_std = np.nanstd(sig, axis=1)
        ch_min = np.nanmin(sig, axis=1)
        ch_max = np.nanmax(sig, axis=1)
        ch_range = ch_max - ch_min
        ch_energy = np.nanmean(sig**2, axis=1)
        ch_rms = np.sqrt(np.maximum(0.0, ch_energy))

        # Fast C-level quantile path for fully finite windows; nanquantile ONLY on partial-NaN windows
        win_has_nan = np.any(~finite_mask, axis=1)  # (n_win, n_ch)
        ch_median = np.full((n_win, n_ch), np.nan, dtype=np.float64)
        ch_iqr = np.full((n_win, n_ch), np.nan, dtype=np.float64)

        all_clean_wins = ~np.any(win_has_nan, axis=1)
        if np.any(all_clean_wins):
            qs_clean = np.quantile(sig[all_clean_wins], [0.25, 0.50, 0.75], axis=1)
            ch_median[all_clean_wins] = qs_clean[1]
            ch_iqr[all_clean_wins] = qs_clean[2] - qs_clean[0]

        partial_wins = np.where(~all_clean_wins)[0]
        if len(partial_wins) > 0:
            sub_sig = sig[partial_wins]
            sub_has_nan = win_has_nan[partial_wins]
            # Fast quantile on channels without NaNs inside partial windows
            clean_cells = ~sub_has_nan
            if np.any(clean_cells):
                r_idx, c_idx = np.where(clean_cells)
                qs_cell = np.quantile(sub_sig[r_idx, :, c_idx], [0.25, 0.50, 0.75], axis=1)
                ch_median[partial_wins[r_idx], c_idx] = qs_cell[1]
                ch_iqr[partial_wins[r_idx], c_idx] = qs_cell[2] - qs_cell[0]
            # Vectorized nanquantile only for the tiny subset of partially-NaN (window, channel) pairs
            nan_cells = sub_has_nan & (valid_counts[partial_wins] > 0)
            if np.any(nan_cells):
                r_idx, c_idx = np.where(nan_cells)
                qs_nan = np.nanquantile(sub_sig[r_idx, :, c_idx], [0.25, 0.50, 0.75], axis=1)
                ch_median[partial_wins[r_idx], c_idx] = qs_nan[1]
                ch_iqr[partial_wins[r_idx], c_idx] = qs_nan[2] - qs_nan[0]

        # Mean absolute first difference over adjacent finite pairs
        diffs = np.abs(np.diff(sig, axis=1))
        ch_madiff = np.nanmean(diffs, axis=1)

        # Zero-crossing rate around channel mean
        centered = sig - ch_mean[:, None, :]
        signs = np.sign(centered)
        pair_valid = finite_mask[:, 1:, :] & finite_mask[:, :-1, :]
        crossings = ((signs[:, 1:, :] * signs[:, :-1, :]) < 0) & pair_valid
        pair_counts = np.maximum(1, np.sum(pair_valid, axis=1))
        ch_zcr = np.sum(crossings, axis=1) / pair_counts

    stat_arrays = {
        "mean": ch_mean,
        "std": ch_std,
        "min": ch_min,
        "max": ch_max,
        "range": ch_range,
        "rms": ch_rms,
        "energy": ch_energy,
        "median": ch_median,
        "iqr": ch_iqr,
        "madiff": ch_madiff,
        "zcr": ch_zcr,
    }

    for c_j, col_name in enumerate(wdata.sensor_columns):
        unavail = ch_unavailable[:, c_j]
        for stat_name, arr in stat_arrays.items():
            vals = arr[:, c_j].astype(np.float64, copy=True)
            vals[~np.isfinite(vals)] = np.nan
            if np.any(unavail):
                vals[unavail] = np.nan if fill_unavailable is None else float(fill_unavailable)
            if fill_unavailable is not None:
                vals = np.nan_to_num(vals, nan=float(fill_unavailable))
            features[f"{col_name}_{stat_name}"] = vals

        features[f"{col_name}_missing_frac"] = ch_missing_frac[:, c_j]
        features[f"{col_name}_interp_frac"] = ch_interp_frac[:, c_j]
        features[f"{col_name}_is_unavailable"] = unavail.astype(np.float64)

    # Tri-axial vector magnitude & Freeze Index per position + sensor type
    col_to_idx: dict[str, int] = {c: i for i, c in enumerate(wdata.sensor_columns)}
    for pos in IMU_POSITIONS:
        for sensor in IMU_SENSORS:
            xyz_cols = [f"{pos}_{sensor}_{ax}" for ax in ("x", "y", "z")]
            if not all(c in col_to_idx for c in xyz_cols):
                continue
            idxs = [col_to_idx[c] for c in xyz_cols]
            tri = sig[:, :, idxs]  # (n_win, w_len, 3)
            tri_valid = np.all(np.isfinite(tri), axis=2)  # (n_win, w_len)
            tri_mag = np.full((n_win, w_len), np.nan, dtype=np.float64)
            tri_mag[tri_valid] = np.sqrt(np.sum(tri[tri_valid] ** 2, axis=1))

            mag_cnt = np.sum(tri_valid, axis=1)
            mag_unavail = mag_cnt < min_valid_samples_per_channel

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                vm_mean = np.nanmean(tri_mag, axis=1)
                vm_std = np.nanstd(tri_mag, axis=1)
                vm_rms = np.sqrt(np.maximum(0.0, np.nanmean(tri_mag**2, axis=1)))
                vm_max = np.nanmax(tri_mag, axis=1)

            for sname, varr in (
                ("vm_mean", vm_mean),
                ("vm_std", vm_std),
                ("vm_rms", vm_rms),
                ("vm_max", vm_max),
            ):
                out_v = varr.astype(np.float64, copy=True)
                if np.any(mag_unavail):
                    out_v[mag_unavail] = np.nan if fill_unavailable is None else float(fill_unavailable)
                if fill_unavailable is not None:
                    out_v = np.nan_to_num(out_v, nan=float(fill_unavailable))
                features[f"{pos}_{sensor}_{sname}"] = out_v

            if include_spectral:
                fi, fpwr, lpwr = _compute_freeze_features_1d(
                    tri_mag, fs=wdata.spec.expected_hz, valid_mask=tri_valid
                )
                if fill_unavailable is not None:
                    fi = np.nan_to_num(fi, nan=float(fill_unavailable))
                    fpwr = np.nan_to_num(fpwr, nan=float(fill_unavailable))
                    lpwr = np.nan_to_num(lpwr, nan=float(fill_unavailable))
                features[f"{pos}_{sensor}_freeze_index"] = fi
                features[f"{pos}_{sensor}_freeze_power"] = fpwr
                features[f"{pos}_{sensor}_loco_power"] = lpwr

    # Window-level global missingness/availability features (all strictly finite)
    features["win_raw_missing_fraction"] = q_df["raw_missing_fraction"].to_numpy(dtype=np.float64)
    features["win_missing_fraction"] = q_df["missing_fraction"].to_numpy(dtype=np.float64)
    features["win_interpolated_fraction"] = q_df["interpolated_fraction"].to_numpy(dtype=np.float64)
    features["win_longest_gap_ms"] = q_df["longest_gap_ms"].to_numpy(dtype=np.float64)
    features["win_usable_channel_count"] = q_df["usable_channel_count"].to_numpy(dtype=np.float64)
    features["win_available_imu_count"] = q_df["available_imu_count"].to_numpy(dtype=np.float64)

    for col in q_df.columns:
        if col.startswith("node_") and col.endswith("_available"):
            features[f"win_{col}"] = q_df[col].to_numpy(dtype=np.float64)

    X_df = pd.DataFrame(features)
    assert not any(c in FORBIDDEN_METADATA_COLUMNS for c in X_df.columns), (
        "Metadata or label leaked into feature matrix!"
    )
    return X_df, q_df
