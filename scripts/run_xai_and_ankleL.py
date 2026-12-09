"""Finish Stage 2: ankleL_only (6-channel) ablation and fast held-out permutation importance."""

from __future__ import annotations

from pathlib import Path

from fogtrust.data.loader import load_sensor_data
from fogtrust.data.schema import get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import (
    prepare_windows_and_features,
    run_loso_experiment,
)
from fogtrust.evaluation.event_metrics import EventEvalConfig
from fogtrust.features.explainability import compute_loso_permutation_importance
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.reporting.export import export_experiment_bundle
from fogtrust.utils.config import load_config
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed


def main() -> None:
    cfg = load_config("configs/default.yaml")
    ds_cfg = cfg["dataset"]
    w_cfg = cfg["windowing"]
    q_cfg = cfg["quality"]
    m_cfg = cfg["model"]
    ev_cfg = cfg["event_evaluation"]
    rep_cfg = cfg["reporting"]

    seed = int(m_cfg["random_state"])
    set_global_seed(seed)

    df_raw, schema_res = load_sensor_data(ds_cfg["sensor_csv"])
    assert schema_res.is_valid, schema_res.errors
    dataset_sha = compute_sha256(ds_cfg["sensor_csv"])

    unit_scale = 1000.0 if ds_cfg.get("timestamp_unit", "seconds") == "seconds" else 1.0
    wspec = WindowSpec(
        window_seconds=float(w_cfg["window_seconds"]),
        stride_seconds=float(w_cfg["stride_seconds"]),
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        fog_fraction_threshold=float(w_cfg["fog_fraction_threshold"]),
        unit_scale_to_ms=unit_scale,
    )
    ecfg = EventEvalConfig(
        merge_gap_seconds=float(ev_cfg["merge_gap_seconds"]),
        min_episode_seconds=float(ev_cfg["min_episode_seconds"]),
        max_uncertain_bridge_ms=float(ev_cfg["max_uncertain_bridge_ms"]),
        overlap_threshold=float(ev_cfg["overlap_threshold"]),
        min_consecutive_fog_windows=int(ev_cfg.get("min_consecutive_fog_windows", 1)),
    )
    rf_cfg = ModelConfig(
        name="random_forest",
        random_state=seed,
        n_estimators=int(m_cfg["n_estimators"]),
        max_depth=m_cfg.get("max_depth"),
        min_samples_leaf=int(m_cfg.get("min_samples_leaf", 2)),
        class_weight=m_cfg.get("class_weight"),
        calibration_method=str(m_cfg.get("calibration_method", "sigmoid")),
        inner_cv_splits=int(m_cfg.get("inner_cv_splits", 5)),
        n_jobs=int(m_cfg.get("n_jobs", -1)),
    )
    out_root = Path(rep_cfg["results_dir"]) / "runs"

    # 1. ankleL_only (6-channel acc+gyro ablation to complement ankleR, back, wrist)
    print("=== Running ankleL_only (6-ch) ablation ===", flush=True)
    ankleL_cols = get_sensor_columns_for_positions(df_raw.columns, positions=["ankleL"])
    exp_al = run_loso_experiment(
        df_raw=df_raw,
        sensor_columns=ankleL_cols,
        sensor_config_name="ankleL_only",
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=QualityConfig(minimum_usable_channels=6, short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"])),
        event_cfg=ecfg,
    )
    export_experiment_bundle(
        exp=exp_al,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_ablation_ankleL_rf",
    )
    for sname, pm in exp_al.pooled_metrics_by_strategy.items():
        em = exp_al.event_metrics_by_strategy[sname]
        print(
            f"  [ankleL/{sname}] cov={pm['coverage_percent']}% | F1={pm['f1']} PR-AUC={pm['pr_auc']} AURC={pm['aurc']} | "
            f"EvRec={em['event_recall']} FA/hr={em['false_alerts_per_total_hour']}",
            flush=True,
        )

    # 2. Fast held-out LOSO permutation feature importance on all_4_imus
    print("=== Computing held-out LOSO permutation feature importance ===", flush=True)
    all_cols = get_sensor_columns_for_positions(df_raw.columns)
    wdata, X_df, _ = prepare_windows_and_features(
        df_raw,
        sensor_columns=all_cols,
        window_spec=wspec,
        quality_cfg=QualityConfig(minimum_usable_channels=6, short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"])),
    )
    imp_df = compute_loso_permutation_importance(
        wdata=wdata,
        X_df=X_df,
        model_cfg=rf_cfg,
        n_repeats=2,
        top_k=25,
    )
    stage1_rf_dir = out_root / "stage1_random_forest_all_4_imus"
    if stage1_rf_dir.exists():
        imp_df.to_csv(stage1_rf_dir / "permutation_importance.csv", index=False)
    imp_df.to_csv(Path(rep_cfg["results_dir"]) / "permutation_importance_all_4_imus.csv", index=False)
    print("[OK] Saved permutation importance! Top 10 features:")
    print(imp_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
