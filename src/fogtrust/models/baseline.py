"""Lightweight baseline classifier definitions for FoG-Trust."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for supported Stage 1 baseline classifiers."""

    name: str = "random_forest"
    random_state: int = 42
    n_estimators: int = 300
    max_depth: int | None = 14
    min_samples_leaf: int = 2
    class_weight: str | None = "balanced_subsample"
    calibration_method: str = "sigmoid"
    inner_cv_splits: int = 5
    n_jobs: int = -1


def build_estimator(cfg: ModelConfig) -> Pipeline:
    """Construct a fresh, unfitted scikit-learn Pipeline for the specified baseline."""
    name = cfg.name.lower().strip()
    if name == "dummy":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        )
    if name == "logistic_regression":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=cfg.n_estimators,
                        max_depth=cfg.max_depth,
                        min_samples_leaf=cfg.min_samples_leaf,
                        class_weight=cfg.class_weight,
                        random_state=cfg.random_state,
                        n_jobs=cfg.n_jobs,
                    ),
                ),
            ]
        )
    if name in {"hist_gb", "hist_gradient_boosting"}:
        # Boosted trees operate cleanly with shallower depth (<=5), 15 leaves, and 64 bins (~4x faster)
        gb_depth = min(int(cfg.max_depth), 5) if cfg.max_depth is not None else 5
        gb_iters = min(int(cfg.n_estimators), 60)
        return Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=gb_iters,
                        max_depth=gb_depth,
                        max_leaf_nodes=15,
                        max_bins=64,
                        min_samples_leaf=max(cfg.min_samples_leaf, 20),
                        learning_rate=0.1,
                        early_stopping=False,
                        class_weight="balanced" if cfg.class_weight else None,
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported Stage 1 model name: {cfg.name!r}")
