"""Risk-Coverage curves (AURC), participant bootstrap CIs, and paired Wilcoxon tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from fogtrust.quality.quality_score import QUALITY_INSUFFICIENT


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    quality_scores: np.ndarray,
    quality_states: np.ndarray | None = None,
    decision_threshold: float = 0.5,
    n_points: int = 20,
) -> tuple[pd.DataFrame, float]:
    """Compute Risk–Coverage curve and Area Under Risk–Coverage Curve (AURC).

    Ranks each window by a combined 2D trust score (normalized quality * confidence),
    forcing windows in INSUFFICIENT quality state to rank last (lowest trust).
    """
    n = len(y_true)
    if n == 0:
        return pd.DataFrame(columns=["coverage", "risk", "covered_count"]), 0.0

    q_norm = np.clip(quality_scores / 100.0, 0.0, 1.0)
    valid_p = np.isfinite(probs)
    conf = np.zeros(n, dtype=np.float64)
    conf[valid_p] = np.abs(probs[valid_p] - decision_threshold)
    # Normalize confidence into [0, 1] relative to max possible margin from decision_threshold
    max_margin = max(decision_threshold, 1.0 - decision_threshold, 1e-6)
    conf_norm = np.clip(conf / max_margin, 0.0, 1.0)

    trust_score = 0.5 * q_norm + 0.5 * conf_norm
    if quality_states is not None:
        insuff = np.asarray(quality_states) == QUALITY_INSUFFICIENT
        trust_score[insuff] = -1.0 + q_norm[insuff]  # rank below all usable windows

    y_pred = np.zeros(n, dtype=int)
    y_pred[valid_p] = (probs[valid_p] >= decision_threshold).astype(int)
    errors = (y_pred != y_true).astype(np.float64)
    errors[~valid_p] = 1.0  # missing probability counts as error if forced to answer

    order = np.argsort(-trust_score, kind="mergesort")
    sorted_err = errors[order]

    coverages = np.linspace(0.10, 1.00, n_points)
    rows = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        risk = float(np.mean(sorted_err[:k]))
        rows.append(
            {
                "coverage": round(k / n, 4),
                "risk": round(risk, 4),
                "covered_count": k,
            }
        )

    rc_df = pd.DataFrame(rows)
    aurc = float(np.trapezoid(rc_df["risk"].to_numpy(), rc_df["coverage"].to_numpy()))
    # Normalize AURC by coverage span (0.90) so scale is comparable across runs
    norm_aurc = round(aurc / max(1e-6, float(rc_df["coverage"].iloc[-1] - rc_df["coverage"].iloc[0])), 4)
    return rc_df, norm_aurc


def participant_bootstrap_ci(
    fold_df: pd.DataFrame,
    metric_col: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute participant-level 95% bootstrap confidence interval across subjects."""
    if fold_df.empty or metric_col not in fold_df.columns:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_subjects": 0}

    vals = fold_df[metric_col].dropna().to_numpy(dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_subjects": 0}
    if n == 1:
        v = round(float(vals[0]), 4)
        return {"mean": v, "ci_low": v, "ci_high": v, "n_subjects": 1}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.choice(vals, size=n, replace=True)
        boot_means[b] = float(np.mean(sample))

    return {
        "mean": round(float(np.mean(vals)), 4),
        "ci_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "n_subjects": n,
    }


def paired_wilcoxon_comparison(
    fold_df_a: pd.DataFrame,
    fold_df_b: pd.DataFrame,
    metric_col: str,
) -> dict[str, Any]:
    """Compare two strategies paired by subjectID via Wilcoxon signed-rank test."""
    if fold_df_a.empty or fold_df_b.empty:
        return {"n_paired": 0, "statistic": None, "p_value": None, "median_diff_b_minus_a": None}

    merged = fold_df_a[["subjectID", metric_col]].merge(
        fold_df_b[["subjectID", metric_col]],
        on="subjectID",
        suffixes=("_a", "_b"),
    ).dropna()

    n = len(merged)
    if n < 5:
        return {"n_paired": n, "statistic": None, "p_value": None, "median_diff_b_minus_a": None}

    a_vals = merged[f"{metric_col}_a"].to_numpy(dtype=np.float64)
    b_vals = merged[f"{metric_col}_b"].to_numpy(dtype=np.float64)
    diffs = b_vals - a_vals
    if np.allclose(diffs, 0.0):
        return {"n_paired": n, "statistic": 0.0, "p_value": 1.0, "median_diff_b_minus_a": 0.0}

    stat, pval = wilcoxon(a_vals, b_vals, zero_method="wilcox")
    return {
        "n_paired": n,
        "statistic": round(float(stat), 4),
        "p_value": round(float(pval), 4),
        "median_diff_b_minus_a": round(float(np.median(diffs)), 4),
    }
