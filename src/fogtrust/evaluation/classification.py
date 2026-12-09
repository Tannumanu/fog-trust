"""Window-level classification metrics with safe handling of single-class folds and abstention."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width 10-bin Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return round(float(ece), 4)


def _safe_prob_calibration_metrics(
    yt: np.ndarray,
    prob_arr: np.ndarray | None,
    covered: np.ndarray,
) -> tuple[float | None, float | None]:
    if prob_arr is None or len(yt) == 0:
        return None, None
    p_cov = np.asarray(prob_arr[covered], dtype=np.float64)
    if not np.all(np.isfinite(p_cov)):
        return None, None
    p_clip = np.clip(p_cov, 0.0, 1.0)
    brier = round(float(brier_score_loss(yt, p_clip)), 4)
    ece = _compute_ece(yt, p_clip, n_bins=10)
    return brier, ece


def compute_window_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    is_abstained: np.ndarray | None = None,
    y_raw_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute selective (covered) and full-universe window metrics safely.

    Single-class edge cases emit None (rendered as N/A) with an explanatory note.
    """
    n_total = int(len(y_true))
    if is_abstained is None:
        abstained = (y_pred == -1)
    else:
        abstained = np.asarray(is_abstained, dtype=bool)

    covered = ~abstained
    n_covered = int(np.sum(covered))
    n_abstained = int(np.sum(abstained))
    coverage_pct = round((n_covered / n_total) * 100.0, 2) if n_total > 0 else 0.0

    pos_total = int(np.sum(y_true == 1))
    neg_total = int(np.sum(y_true == 0))

    if n_covered == 0:
        return {
            "total_windows": n_total,
            "covered_windows": 0,
            "abstained_windows": n_abstained,
            "coverage_percent": 0.0,
            "positive_windows_total": pos_total,
            "negative_windows_total": neg_total,
            "positive_windows_covered": 0,
            "negative_windows_covered": 0,
            "precision": None,
            "recall": None,
            "specificity": None,
            "f1": None,
            "balanced_accuracy": None,
            "selective_error": None,
            "pr_auc": None,
            "auroc": None,
            "brier_score": None,
            "ece": None,
            "raw_brier_score": None,
            "raw_ece": None,
            "full_universe_recall": 0.0 if pos_total > 0 else None,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "note": "All windows abstained; selective metrics unavailable.",
        }

    yt = y_true[covered].astype(int)
    yp = y_pred[covered].astype(int)
    pos_cov = int(np.sum(yt == 1))
    neg_cov = int(np.sum(yt == 0))

    brier_score, ece = _safe_prob_calibration_metrics(yt, y_prob, covered)
    raw_brier_score, raw_ece = _safe_prob_calibration_metrics(yt, y_raw_prob, covered)

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None
    selective_error = round(float(np.mean(yt != yp)), 4)

    # Full-universe recall treats abstained positive windows as not detected
    full_universe_recall = round(tp / pos_total, 4) if pos_total > 0 else None

    if pos_cov == 0 or neg_cov == 0:
        note = (
            "Held-out set contains only one target class on covered windows; "
            "precision/recall/F1/AUC marked N/A."
        )
        return {
            "total_windows": n_total,
            "covered_windows": n_covered,
            "abstained_windows": n_abstained,
            "coverage_percent": coverage_pct,
            "positive_windows_total": pos_total,
            "negative_windows_total": neg_total,
            "positive_windows_covered": pos_cov,
            "negative_windows_covered": neg_cov,
            "precision": None,
            "recall": None,
            "specificity": specificity,
            "f1": None,
            "balanced_accuracy": None,
            "selective_error": selective_error,
            "pr_auc": None,
            "auroc": None,
            "brier_score": brier_score,
            "ece": ece,
            "raw_brier_score": raw_brier_score,
            "raw_ece": raw_ece,
            "full_universe_recall": full_universe_recall,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "note": note,
        }

    precision = round(float(precision_score(yt, yp, zero_division=0)), 4)
    recall = round(float(recall_score(yt, yp, zero_division=0)), 4)
    f1 = round(float(f1_score(yt, yp, zero_division=0)), 4)
    bal_acc = round(float(balanced_accuracy_score(yt, yp)), 4)

    pr_auc: float | None = None
    auroc: float | None = None
    if y_prob is not None:
        p_cov = y_prob[covered]
        valid_p = np.isfinite(p_cov)
        if np.all(valid_p) and len(np.unique(yt)) == 2:
            pr_auc = round(float(average_precision_score(yt, p_cov)), 4)
            auroc = round(float(roc_auc_score(yt, p_cov)), 4)

    return {
        "total_windows": n_total,
        "covered_windows": n_covered,
        "abstained_windows": n_abstained,
        "coverage_percent": coverage_pct,
        "positive_windows_total": pos_total,
        "negative_windows_total": neg_total,
        "positive_windows_covered": pos_cov,
        "negative_windows_covered": neg_cov,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "selective_error": selective_error,
        "pr_auc": pr_auc,
        "auroc": auroc,
        "brier_score": brier_score,
        "ece": ece,
        "raw_brier_score": raw_brier_score,
        "raw_ece": raw_ece,
        "full_universe_recall": full_universe_recall,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "note": "",
    }
