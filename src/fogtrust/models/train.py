"""Fold-isolated model training, grouped sigmoid calibration, and threshold tuning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from fogtrust.models.baseline import ModelConfig, build_estimator


@dataclass
class FittedFoldModel:
    """Trained pipeline plus fold-tuned Platt sigmoid calibrator and thresholds."""

    estimator: Any
    calibrator: LogisticRegression | None
    decision_threshold: float
    confidence_margin: float
    quality_abstention_threshold: float
    train_duration_seconds: float
    feature_names: list[str]
    is_single_class_train: bool = False


def _extract_pos_prob(estimator: Any, X: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Extract positive-class probability safely even if estimator sees 1 class."""
    probs = estimator.predict_proba(X)
    if probs.shape[1] == 1:
        classes = getattr(estimator, "classes_", [0])
        return np.ones(len(X), dtype=np.float64) if classes[0] == 1 else np.zeros(len(X), dtype=np.float64)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else 1
    return probs[:, pos_idx].astype(np.float64)


def _prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


def _tune_decision_threshold(y_true: np.ndarray, p_cal: np.ndarray) -> float:
    """Tune binary probability threshold on inner-OOF calibrated probabilities via F1."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 29):
        preds = (p_cal >= thr).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def _tune_confidence_margin(
    y_true: np.ndarray,
    p_cal: np.ndarray,
    decision_thr: float,
    min_coverage: float = 0.75,
) -> float:
    """Select an inner-fold confidence margin balancing selective risk and coverage."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    margins = np.abs(p_cal - decision_thr)
    base_bal = float(balanced_accuracy_score(y_true, (p_cal >= decision_thr).astype(int)))
    best_margin = 0.0
    best_bal = base_bal
    for candidate in (0.0, 0.03, 0.05, 0.08, 0.12, 0.16):
        keep = margins >= candidate
        cov = float(np.mean(keep))
        if cov < min_coverage or np.sum(keep) < 10:
            continue
        yk = y_true[keep]
        if len(np.unique(yk)) < 2:
            continue
        pk = (p_cal[keep] >= decision_thr).astype(int)
        bal = float(balanced_accuracy_score(yk, pk))
        if bal > best_bal + 0.005:
            best_bal = bal
            best_margin = float(candidate)
    return best_margin


def fit_fold_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    model_cfg: ModelConfig,
    quality_scores_train: np.ndarray | None = None,
    default_quality_threshold: float = 55.0,
    enable_calibration: bool = True,
    tune_thresholds: bool = True,
) -> FittedFoldModel:
    """Fit estimator, grouped inner Platt sigmoid calibrator, and thresholds on training data only."""
    t0 = time.perf_counter()
    feature_names = list(X_train.columns)
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        base_est = build_estimator(model_cfg)
        base_est.fit(X_train, y_train)
        return FittedFoldModel(
            estimator=base_est,
            calibrator=None,
            decision_threshold=0.5,
            confidence_margin=0.0,
            quality_abstention_threshold=default_quality_threshold,
            train_duration_seconds=time.perf_counter() - t0,
            feature_names=feature_names,
            is_single_class_train=True,
        )

    base_est = build_estimator(model_cfg)
    calibrator: LogisticRegression | None = None
    decision_thr = 0.5
    conf_margin = 0.05
    q_thr = default_quality_threshold

    if model_cfg.name.lower() != "dummy" and (enable_calibration or tune_thresholds):
        # Count distinct subjects that contain positive labels so StratifiedGroupKFold succeeds cleanly
        pos_subjects = len(np.unique(groups_train[y_train == 1]))
        n_groups = len(np.unique(groups_train))
        n_splits = min(model_cfg.inner_cv_splits, pos_subjects, n_groups)

        if n_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            oof_raw = np.full(len(y_train), np.nan, dtype=np.float64)
            for tr_idx, val_idx in sgkf.split(X_train, y_train, groups_train):
                if len(np.unique(y_train[tr_idx])) < 2:
                    continue
                inner_est = clone(base_est)
                inner_est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                oof_raw[val_idx] = _extract_pos_prob(inner_est, X_train.iloc[val_idx])

            valid_oof = np.isfinite(oof_raw)
            if np.sum(valid_oof) >= 20 and len(np.unique(y_train[valid_oof])) == 2:
                y_oof = y_train[valid_oof]
                p_oof = oof_raw[valid_oof]
                if enable_calibration:
                    calibrator = LogisticRegression(C=1.0, solver="lbfgs", random_state=model_cfg.random_state)
                    calibrator.fit(_prob_to_logit(p_oof), y_oof)
                    p_cal_oof = calibrator.predict_proba(_prob_to_logit(p_oof))[:, 1]
                else:
                    p_cal_oof = p_oof

                if tune_thresholds:
                    decision_thr = _tune_decision_threshold(y_oof, p_cal_oof)
                    conf_margin = _tune_confidence_margin(y_oof, p_cal_oof, decision_thr)

                    # Tune quality abstention threshold on training OOF only if quality variation exists
                    if quality_scores_train is not None:
                        q_oof = quality_scores_train[valid_oof]
                        if np.std(q_oof) > 1.0:
                            best_q = default_quality_threshold
                            best_bal = -1.0
                            for qc in (45.0, 55.0, 65.0, 75.0):
                                keep = q_oof >= qc
                                if np.mean(keep) < 0.70 or len(np.unique(y_oof[keep])) < 2:
                                    continue
                                bal = float(
                                    balanced_accuracy_score(
                                        y_oof[keep], (p_cal_oof[keep] >= decision_thr).astype(int)
                                    )
                                )
                                if bal > best_bal:
                                    best_bal = bal
                                    best_q = qc
                            q_thr = best_q

    # Fit final outer-fold estimator on all training data
    base_est.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    return FittedFoldModel(
        estimator=base_est,
        calibrator=calibrator,
        decision_threshold=decision_thr,
        confidence_margin=conf_margin,
        quality_abstention_threshold=q_thr,
        train_duration_seconds=round(train_sec, 4),
        feature_names=feature_names,
        is_single_class_train=False,
    )
