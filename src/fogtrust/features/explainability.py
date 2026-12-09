"""Leakage-free fold-averaged permutation feature importance for LOSO models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut

from fogtrust.models.baseline import ModelConfig
from fogtrust.models.train import fit_fold_model
from fogtrust.preprocessing.windowing import WindowDataset


def compute_loso_permutation_importance(
    wdata: WindowDataset,
    X_df: pd.DataFrame,
    model_cfg: ModelConfig,
    n_repeats: int = 5,
    scoring: str = "balanced_accuracy",
    top_k: int = 20,
) -> pd.DataFrame:
    """Compute permutation feature importance strictly on held-out LOSO subjects.

    Skips held-out subjects containing only one class (since balanced_accuracy / AP
    require both classes) and returns mean ± std importance across evaluable folds.
    """
    groups = wdata.metadata["subjectID"].to_numpy(dtype=np.int64)
    y = wdata.y
    logo = LeaveOneGroupOut()

    fold_importances: list[np.ndarray] = []
    evaluable_subjects: list[int] = []

    # Use single-threaded RF inside permutation_importance to avoid nested thread contention
    eval_cfg = ModelConfig(
        name=model_cfg.name,
        random_state=model_cfg.random_state,
        n_estimators=model_cfg.n_estimators,
        max_depth=model_cfg.max_depth,
        min_samples_leaf=model_cfg.min_samples_leaf,
        class_weight=model_cfg.class_weight,
        n_jobs=model_cfg.n_jobs,
    )

    for _, (train_idx, test_idx) in enumerate(logo.split(X_df, y, groups=groups)):
        y_test = y[test_idx]
        if len(np.unique(y_test)) < 2:
            continue

        fitted = fit_fold_model(
            X_train=X_df.iloc[train_idx],
            y_train=y[train_idx],
            groups_train=groups[train_idx],
            model_cfg=eval_cfg,
            enable_calibration=False,
            tune_thresholds=False,
        )
        # Transform test fold using fold-fitted imputer ONLY, then run fast parallel permutation on NumPy array
        est = fitted.estimator
        if hasattr(est, "named_steps") and "imputer" in est.named_steps and "clf" in est.named_steps:
            X_test_arr = est.named_steps["imputer"].transform(X_df.iloc[test_idx])
            if "scaler" in est.named_steps:
                X_test_arr = est.named_steps["scaler"].transform(X_test_arr)
            target_est = est.named_steps["clf"]
            if hasattr(target_est, "n_jobs"):
                target_est.n_jobs = 1
        else:
            X_test_arr = X_df.iloc[test_idx]
            target_est = est

        perm = permutation_importance(
            target_est,
            X_test_arr,
            y_test,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=model_cfg.random_state,
            n_jobs=1,
        )
        fold_importances.append(perm.importances_mean)
        evaluable_subjects.append(int(groups[test_idx[0]]))

    if not fold_importances:
        return pd.DataFrame(columns=["feature", "importance_mean", "importance_std", "evaluable_folds"])

    mat = np.vstack(fold_importances)  # (n_evaluable_folds, n_features)
    imp_df = pd.DataFrame(
        {
            "feature": list(X_df.columns),
            "importance_mean": np.round(np.mean(mat, axis=0), 6),
            "importance_std": np.round(np.std(mat, axis=0), 6),
            "evaluable_folds": len(evaluable_subjects),
        }
    )
    return imp_df.sort_values("importance_mean", ascending=False).head(top_k).reset_index(drop=True)
