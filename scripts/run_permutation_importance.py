"""Fast held-out LOSO permutation feature importance for the 4-IMU Random Forest."""

from __future__ import annotations

import time
from pathlib import Path

from fogtrust.data.loader import load_sensor_data
from fogtrust.data.schema import get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import prepare_windows_and_features
from fogtrust.features.explainability import compute_loso_permutation_importance
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.utils.config import load_config
from fogtrust.utils.reproducibility import set_global_seed


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config("configs/default.yaml")
    ds_cfg = cfg["dataset"]
    w_cfg = cfg["windowing"]
    q_cfg = cfg["quality"]
    m_cfg = cfg["model"]
    rep_cfg = cfg["reporting"]

    seed = int(m_cfg["random_state"])
    set_global_seed(seed)

    df_raw, schema_res = load_sensor_data(ds_cfg["sensor_csv"])
    assert schema_res.is_valid, schema_res.errors

    unit_scale = 1000.0 if ds_cfg.get("timestamp_unit", "seconds") == "seconds" else 1.0
    wspec = WindowSpec(
        window_seconds=float(w_cfg["window_seconds"]),
        stride_seconds=float(w_cfg["stride_seconds"]),
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        fog_fraction_threshold=float(w_cfg["fog_fraction_threshold"]),
        unit_scale_to_ms=unit_scale,
    )
    all_cols = get_sensor_columns_for_positions(df_raw.columns)
    wdata, X_df, _ = prepare_windows_and_features(
        df_raw,
        sensor_columns=all_cols,
        window_spec=wspec,
        quality_cfg=QualityConfig(
            minimum_usable_channels=6,
            short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"]),
        ),
    )
    print(f"Prepared {len(X_df):,} x {X_df.shape[1]} features in {time.perf_counter()-t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    imp_df = compute_loso_permutation_importance(
        wdata=wdata,
        X_df=X_df,
        model_cfg=ModelConfig(
            name="random_forest",
            random_state=seed,
            n_estimators=int(m_cfg["n_estimators"]),
            max_depth=m_cfg.get("max_depth"),
            min_samples_leaf=int(m_cfg.get("min_samples_leaf", 2)),
            class_weight=m_cfg.get("class_weight"),
            inner_cv_splits=int(m_cfg.get("inner_cv_splits", 5)),
            n_jobs=int(m_cfg.get("n_jobs", -1)),
        ),
        n_repeats=3,
        top_k=25,
    )
    print(f"Computed held-out LOSO permutation importance in {time.perf_counter()-t1:.1f}s", flush=True)

    out_root = Path(rep_cfg["results_dir"]) / "runs"
    stage1_rf_dir = out_root / "stage1_random_forest_all_4_imus"
    if stage1_rf_dir.exists():
        imp_df.to_csv(stage1_rf_dir / "permutation_importance.csv", index=False)
    imp_df.to_csv(Path(rep_cfg["results_dir"]) / "permutation_importance_all_4_imus.csv", index=False)
    print(imp_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
