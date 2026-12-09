"""Inference, calibrated probabilities, serialized model size, and CPU latency profiling."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from fogtrust.features.extract import extract_window_features
from fogtrust.models.train import FittedFoldModel, _extract_pos_prob, _prob_to_logit
from fogtrust.preprocessing.windowing import WindowDataset
from fogtrust.quality.quality_score import QualityConfig, score_windows


def _get_peak_rss_mb() -> float | None:
    """Return peak process resident set size (MB) across Windows or POSIX."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        return round(float(usage) / div, 2)
    except Exception:
        return None


def predict_raw_and_calibrated_probabilities(
    fitted: FittedFoldModel,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return both raw uncalibrated and Platt-calibrated positive-class probabilities."""
    raw_p = _extract_pos_prob(fitted.estimator, X[fitted.feature_names])
    if fitted.calibrator is None:
        return raw_p, raw_p.copy()
    cal_p = fitted.calibrator.predict_proba(_prob_to_logit(raw_p))[:, 1].astype(np.float64)
    return raw_p, cal_p


def predict_calibrated_probabilities(
    fitted: FittedFoldModel,
    X: pd.DataFrame,
) -> np.ndarray:
    """Return calibrated positive-class FoG probabilities for X."""
    _, cal_p = predict_raw_and_calibrated_probabilities(fitted, X)
    return cal_p


def profile_model_efficiency(
    fitted: FittedFoldModel,
    X_sample: pd.DataFrame,
    n_warmup: int = 20,
    n_repeats: int = 200,
    sample_window_dataset: WindowDataset | None = None,
    quality_cfg: QualityConfig | None = None,
) -> dict[str, Any]:
    """Measure serialized size, DataFrame/NumPy inference latency, feature extraction latency, and peak RSS."""
    X_ordered = X_sample[fitted.feature_names]
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "fold_model.joblib"
        joblib.dump(
            {"estimator": fitted.estimator, "calibrator": fitted.calibrator},
            model_path,
            compress=0,
        )
        size_bytes = model_path.stat().st_size

    # Set n_jobs=1 temporarily for single-window CPU latency to avoid thread-pool dispatch bias
    est_single = fitted.estimator
    if hasattr(est_single, "named_steps") and "clf" in est_single.named_steps:
        clf = est_single.named_steps["clf"]
        if hasattr(clf, "n_jobs"):
            prev_jobs = clf.n_jobs
            clf.n_jobs = 1
        else:
            prev_jobs = None
    else:
        prev_jobs = None

    feat_mean_ms: float | None = None
    feat_p95_ms: float | None = None
    if sample_window_dataset is not None and len(sample_window_dataset.metadata) > 0:
        one_w = WindowDataset(
            signal_tensor=sample_window_dataset.signal_tensor[:1],
            interpolated_mask_tensor=sample_window_dataset.interpolated_mask_tensor[:1],
            raw_missing_mask_tensor=sample_window_dataset.raw_missing_mask_tensor[:1],
            y=sample_window_dataset.y[:1],
            metadata=sample_window_dataset.metadata.iloc[:1].reset_index(drop=True),
            sensor_columns=sample_window_dataset.sensor_columns,
            spec=sample_window_dataset.spec,
        )
        qcfg_use = quality_cfg or QualityConfig()
        for _ in range(5):
            q_one = score_windows(one_w, qcfg=qcfg_use)
            _ = extract_window_features(one_w, quality_df=q_one, qcfg=qcfg_use, fill_unavailable=None)
        f_lat = np.empty(min(50, n_repeats), dtype=np.float64)
        for idx_f in range(len(f_lat)):
            tf0 = time.perf_counter()
            q_one = score_windows(one_w, qcfg=qcfg_use)
            _ = extract_window_features(one_w, quality_df=q_one, qcfg=qcfg_use, fill_unavailable=None)
            f_lat[idx_f] = (time.perf_counter() - tf0) * 1000.0
        feat_mean_ms = round(float(np.mean(f_lat)), 4)
        feat_p95_ms = round(float(np.percentile(f_lat, 95)), 4)

    try:
        n_avail = len(X_ordered)
        if n_avail == 0:
            return {
                "model_size_bytes": size_bytes,
                "model_size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
                "mean_inference_latency_ms": None,
                "p95_inference_latency_ms": None,
                "mean_numpy_inference_latency_ms": None,
                "p95_numpy_inference_latency_ms": None,
                "mean_feature_extraction_latency_ms": feat_mean_ms,
                "p95_feature_extraction_latency_ms": feat_p95_ms,
                "end_to_end_single_window_latency_ms": None,
                "batch_throughput_windows_per_sec": None,
                "peak_rss_mb": _get_peak_rss_mb(),
            }

        # Warm-up DataFrame & NumPy paths
        X_np = X_ordered.to_numpy(dtype=np.float64)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            for i in range(min(n_warmup, max(1, n_avail))):
                row_df = X_ordered.iloc[[i % n_avail]]
                _ = predict_calibrated_probabilities(fitted, row_df)
                raw_r = _extract_pos_prob(fitted.estimator, X_np[i % n_avail : (i % n_avail) + 1])
                if fitted.calibrator is not None:
                    _ = fitted.calibrator.predict_proba(_prob_to_logit(raw_r))[:, 1]

            latencies_ms = np.empty(n_repeats, dtype=np.float64)
            np_latencies_ms = np.empty(n_repeats, dtype=np.float64)
            for i in range(n_repeats):
                row_df = X_ordered.iloc[[i % n_avail]]
                t0 = time.perf_counter()
                _ = predict_calibrated_probabilities(fitted, row_df)
                latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

                row_np = X_np[i % n_avail : (i % n_avail) + 1]
                tn0 = time.perf_counter()
                raw_r = _extract_pos_prob(fitted.estimator, row_np)
                if fitted.calibrator is not None:
                    _ = fitted.calibrator.predict_proba(_prob_to_logit(raw_r))[:, 1]
                np_latencies_ms[i] = (time.perf_counter() - tn0) * 1000.0

        # Batch throughput measurement
        t_b0 = time.perf_counter()
        _ = predict_calibrated_probabilities(fitted, X_ordered)
        batch_sec = max(1e-9, time.perf_counter() - t_b0)
        throughput = float(len(X_ordered) / batch_sec)
    finally:
        if prev_jobs is not None:
            est_single.named_steps["clf"].n_jobs = prev_jobs

    np_mean_ms = round(float(np.mean(np_latencies_ms)), 4)
    e2e_ms = round(feat_mean_ms + np_mean_ms, 4) if feat_mean_ms is not None else np_mean_ms

    return {
        "model_size_bytes": int(size_bytes),
        "model_size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "mean_inference_latency_ms": round(float(np.mean(latencies_ms)), 4),
        "p95_inference_latency_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "mean_numpy_inference_latency_ms": np_mean_ms,
        "p95_numpy_inference_latency_ms": round(float(np.percentile(np_latencies_ms, 95)), 4),
        "mean_feature_extraction_latency_ms": feat_mean_ms,
        "p95_feature_extraction_latency_ms": feat_p95_ms,
        "end_to_end_single_window_latency_ms": e2e_ms,
        "batch_throughput_windows_per_sec": round(throughput, 1),
        "peak_rss_mb": _get_peak_rss_mb(),
    }
