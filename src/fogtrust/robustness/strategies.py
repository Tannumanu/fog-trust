"""Missing-data handling strategies including the 2D Quality x Confidence Trust Gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fogtrust.quality.quality_score import QUALITY_INSUFFICIENT

PRED_FOG = "FOG"
PRED_NO_FOG = "NO_FOG"
PRED_ABSTAIN_DROPOUT = "ABSTAINED — SENSOR DROPOUT"
PRED_ABSTAIN_AMBIGUOUS = "ABSTAINED — AMBIGUOUS MOTION"

REASON_NONE = "NONE"
REASON_SENSOR_DROPOUT = "SENSOR_DROPOUT"
REASON_AMBIGUOUS_MOTION = "AMBIGUOUS_MOTION"


@dataclass(frozen=True)
class StrategySpec:
    """Configuration for a Stage 1 / Stage 2 missing-data strategy."""

    name: str
    description: str
    use_short_gap_interpolation: bool = True
    require_raw_completeness: bool = False
    enable_quality_gate: bool = False
    enable_confidence_gate: bool = False
    quality_threshold_override: float | None = None
    confidence_margin_override: float | None = None
    ranking_mode: str = "trust_2d"


STRATEGY_A_OBSERVED_ONLY = StrategySpec(
    name="strategy_a_observed_only",
    description="Observed-data baseline: abstains with SENSOR_DROPOUT whenever any channel in the window has missingness or INSUFFICIENT quality.",
    use_short_gap_interpolation=False,
    require_raw_completeness=True,
    enable_quality_gate=True,
    enable_confidence_gate=False,
    ranking_mode="quality_only",
)

STRATEGY_B_SHORT_GAP_INTERP = StrategySpec(
    name="strategy_b_short_gap_interp",
    description="Bounded short-gap linear interpolation (<= short_gap_limit_ms) with missingness masks and fold-fitted imputation; abstains only when all channels are absent.",
    use_short_gap_interpolation=True,
    require_raw_completeness=False,
    enable_quality_gate=False,
    enable_confidence_gate=False,
    ranking_mode="confidence_only",
)

STRATEGY_D_TRUST_GATE = StrategySpec(
    name="strategy_d_trust_gate",
    description="Two-dimensional Trust Gate: Signal Quality Gate (ABSTAINED — SENSOR DROPOUT) x Calibrated Confidence Gate (ABSTAINED — AMBIGUOUS MOTION).",
    use_short_gap_interpolation=True,
    require_raw_completeness=False,
    enable_quality_gate=True,
    enable_confidence_gate=True,
    ranking_mode="trust_2d",
)


def apply_strategy_predictions(
    probs: np.ndarray,
    quality_df: pd.DataFrame,
    strategy: StrategySpec,
    decision_threshold: float,
    quality_threshold: float,
    confidence_margin: float,
) -> pd.DataFrame:
    """Apply a missing-data handling strategy to calibrated probabilities and quality scores."""
    n = len(probs)
    q_scores = quality_df["sensor_quality_score"].to_numpy(dtype=np.float64)
    q_states = quality_df["sensor_quality_state"].to_numpy(dtype=object)
    raw_miss = quality_df["raw_missing_fraction"].to_numpy(dtype=np.float64)
    usable_ch = quality_df["usable_channel_count"].to_numpy(dtype=np.int64)

    q_thr = (
        strategy.quality_threshold_override
        if strategy.quality_threshold_override is not None
        else quality_threshold
    )
    c_margin = (
        strategy.confidence_margin_override
        if strategy.confidence_margin_override is not None
        else confidence_margin
    )

    labels = np.empty(n, dtype=object)
    reasons = np.full(n, REASON_NONE, dtype=object)
    unmasked_probs = probs.astype(np.float64, copy=True)
    out_probs = probs.astype(np.float64, copy=True)
    y_pred_binary = np.full(n, -1, dtype=np.int64)  # -1 marks abstention

    # Baseline check: if zero channels are usable or probability is invalid/unrouted
    zero_signal = usable_ch == 0
    invalid_prob = ~np.isfinite(probs)
    has_min_ch = (
        quality_df["enough_usable_channels"].to_numpy(dtype=bool)
        if "enough_usable_channels" in quality_df.columns
        else ~zero_signal
    )

    if strategy.require_raw_completeness:
        dropout_mask = (
            (raw_miss > 0.0)
            | (q_states == QUALITY_INSUFFICIENT)
            | (~has_min_ch)
            | zero_signal
            | invalid_prob
        )
    elif strategy.enable_quality_gate:
        # Respect tunable fold-calibrated quality threshold without hardcoded 55.0 override
        dropout_mask = (q_scores < q_thr) | (~has_min_ch) | zero_signal | invalid_prob
    else:
        dropout_mask = zero_signal | invalid_prob

    if strategy.enable_confidence_gate:
        ambiguous_mask = (~dropout_mask) & (np.abs(probs - decision_threshold) < c_margin)
    else:
        ambiguous_mask = np.zeros(n, dtype=bool)

    trusted_mask = (~dropout_mask) & (~ambiguous_mask)
    pos_mask = trusted_mask & (probs >= decision_threshold)
    neg_mask = trusted_mask & (probs < decision_threshold)

    labels[pos_mask] = PRED_FOG
    y_pred_binary[pos_mask] = 1

    labels[neg_mask] = PRED_NO_FOG
    y_pred_binary[neg_mask] = 0

    labels[dropout_mask] = PRED_ABSTAIN_DROPOUT
    reasons[dropout_mask] = REASON_SENSOR_DROPOUT
    out_probs[dropout_mask] = np.nan

    labels[ambiguous_mask] = PRED_ABSTAIN_AMBIGUOUS
    reasons[ambiguous_mask] = REASON_AMBIGUOUS_MOTION

    return pd.DataFrame(
        {
            "predicted_label": labels,
            "y_pred": y_pred_binary,
            "predicted_probability": out_probs,
            "unmasked_probability": unmasked_probs,
            "decision_threshold": np.full(n, float(decision_threshold), dtype=np.float64),
            "quality_threshold": np.full(n, float(q_thr), dtype=np.float64),
            "confidence_margin": np.full(n, float(c_margin), dtype=np.float64),
            "dropout_abstained": dropout_mask.astype(bool),
            "abstention_reason": reasons,
            "is_abstained": (~trusted_mask),
            "handling_strategy": strategy.name,
        }
    )
