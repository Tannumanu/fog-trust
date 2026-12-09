"""Run Stage 2 experiments: Hierarchical Routing, Single-Ankle Gyro Ref, Burst Stress Tests, & XAI."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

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
from fogtrust.robustness.hierarchical_routing import run_hierarchical_routing_loso
from fogtrust.robustness.synthetic_dropout import SyntheticDropoutSpec
from fogtrust.utils.config import load_config
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FoG-Trust Stage 2 research experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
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

    # 1. Stage 2 Upgrade 3: Hierarchical Sensor-Subset Routing (Strategy C & C+D)
    print("\n=== [1/5] Hierarchical Sensor-Subset Routing (Strategy C & C+D) ===", flush=True)
    hier_tier_cache: dict = {}
    hier_exp = run_hierarchical_routing_loso(
        df_raw=df_raw,
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=QualityConfig(minimum_usable_channels=int(q_cfg["minimum_usable_channels"]), short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"])),
        event_cfg=ecfg,
        progress_callback=lambda idx, tot, subj: print(f"  Fold {idx:02d}/{tot} (subj={subj})", flush=True),
        fold_tier_models_cache=hier_tier_cache,
    )
    hier_dir = export_experiment_bundle(
        exp=hier_exp,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_hierarchical_routing_rf",
    )
    print(f"[SAVED] {hier_dir}")
    for sname, pm in hier_exp.pooled_metrics_by_strategy.items():
        em = hier_exp.event_metrics_by_strategy[sname]
        print(
            f"  [{sname}] cov={pm['coverage_percent']}% | F1={pm['f1']} PR-AUC={pm['pr_auc']} AURC={pm['aurc']} | "
            f"EvRec={em['event_recall']} Det={em['detected_event_count']}/{em['total_gt_episodes']} "
            f"(ModErr={em['missed_model_error_count']}, SensLoss={em['uncertain_sensor_loss_count']}) "
            f"tiers={pm.get('fallback_tier_distribution')}"
        )

    # 2. Reference Benchmark: Single-Ankle Left Gyroscope under LOSO (protocol comparison)
    print("\n=== [2/5] Reference Protocol: Single-Ankle Left Gyroscope (LOSO) ===", flush=True)
    ref_cols = get_sensor_columns_for_positions(df_raw.columns, positions=["ankleL"], sensors=["gyro"])
    ref_exp = run_loso_experiment(
        df_raw=df_raw,
        sensor_columns=ref_cols,
        sensor_config_name="reference_ankleL_gyro",
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=QualityConfig(minimum_usable_channels=3, short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"])),
        event_cfg=ecfg,
    )
    ref_dir = export_experiment_bundle(
        exp=ref_exp,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_ref_ankleL_gyro_rf",
    )
    print(f"[SAVED] {ref_dir}")

    # 3. Sensor-Position Ablations (ankleL_only, ankleR_only, back_only, wrist_only)
    print("\n=== [3/5] Sensor-Position Ablations (ankleL, ankleR, back, wrist) ===", flush=True)
    for pos in ("ankleL", "ankleR", "back", "wrist"):
        p_cols = get_sensor_columns_for_positions(df_raw.columns, positions=[pos])
        p_exp = run_loso_experiment(
            df_raw=df_raw,
            sensor_columns=p_cols,
            sensor_config_name=f"{pos}_only",
            model_cfg=rf_cfg,
            window_spec=wspec,
            quality_cfg=QualityConfig(minimum_usable_channels=min(6, len(p_cols)), short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"])),
            event_cfg=ecfg,
        )
        export_experiment_bundle(
            exp=p_exp,
            output_dir=out_root,
            experiment_config=cfg,
            dataset_sha256=dataset_sha,
            seed=seed,
            run_id=f"stage2_ablation_{pos}_rf",
        )

    # 4. Controlled Test-Only Synthetic BLE Burst Stress Tests (4-IMU RF + Hierarchical Routing C & C+D)
    print("\n=== [4/5] Test-Only Synthetic BLE Stress Tests (Markov 100/250/500/1000ms & Empirical Replay) ===", flush=True)
    all_sensor_cols = get_sensor_columns_for_positions(df_raw.columns)
    qcfg_all = QualityConfig(minimum_usable_channels=int(q_cfg["minimum_usable_channels"]), short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"]))
    four_imu_bundle = prepare_windows_and_features(
        df_raw=df_raw,
        sensor_columns=all_sensor_cols,
        window_spec=wspec,
        quality_cfg=qcfg_all,
        use_short_gap_interp=True,
    )
    rf_4imu_cache: dict = {}
    for burst_ms in (100, 250, 500, 1000):
        print(f"  Running test-only Markov {burst_ms}ms...", flush=True)
        spec = SyntheticDropoutSpec(
            method="markov_burst",
            mean_burst_ms=float(burst_ms),
            target_dropout_rate=0.20,
            correlate_ankleL_back=True,
            ankleL_back_co_drop_prob=0.80,
            expected_hz=float(ds_cfg["expected_sampling_hz"]),
            seed=seed,
        )
        s_exp = run_loso_experiment(
            df_raw=df_raw,
            sensor_columns=all_sensor_cols,
            sensor_config_name=f"synthetic_markov_{burst_ms}ms",
            model_cfg=rf_cfg,
            window_spec=wspec,
            quality_cfg=qcfg_all,
            event_cfg=ecfg,
            precomputed_interp_bundle=four_imu_bundle,
            test_corruption_spec=spec,
            fold_models_cache=rf_4imu_cache,
        )
        export_experiment_bundle(
            exp=s_exp,
            output_dir=out_root,
            experiment_config=cfg,
            dataset_sha256=dataset_sha,
            seed=seed,
            run_id=f"stage2_synthetic_markov_{burst_ms}ms",
        )

    # Hierarchical Routing (Strategy C & C+D) under 500ms correlated Markov BLE burst stress test
    print("  Running test-only Hierarchical Markov 500ms...", flush=True)
    hier_markov_spec = SyntheticDropoutSpec(
        method="markov_burst",
        mean_burst_ms=500.0,
        target_dropout_rate=0.20,
        correlate_ankleL_back=True,
        ankleL_back_co_drop_prob=0.80,
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        seed=seed,
    )
    hier_markov_exp = run_hierarchical_routing_loso(
        df_raw=df_raw,
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=qcfg_all,
        event_cfg=ecfg,
        test_corruption_spec=hier_markov_spec,
        fold_tier_models_cache=hier_tier_cache,
    )
    export_experiment_bundle(
        exp=hier_markov_exp,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_hierarchical_synthetic_markov_500ms",
    )

    # Method A: Fold-isolated Empirical Dropout Replay stress test (4-IMU RF + Hierarchical Routing)
    print("  Running fold-isolated Empirical Replay (4-IMU & Hierarchical)...", flush=True)
    emp_spec = SyntheticDropoutSpec(
        method="empirical_replay",
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        seed=seed,
    )
    emp_exp = run_loso_experiment(
        df_raw=df_raw,
        sensor_columns=all_sensor_cols,
        sensor_config_name="synthetic_empirical_replay",
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=qcfg_all,
        event_cfg=ecfg,
        precomputed_interp_bundle=four_imu_bundle,
        test_corruption_spec=emp_spec,
        fold_models_cache=rf_4imu_cache,
    )
    export_experiment_bundle(
        exp=emp_exp,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_synthetic_empirical_replay",
    )

    hier_emp_exp = run_hierarchical_routing_loso(
        df_raw=df_raw,
        model_cfg=rf_cfg,
        window_spec=wspec,
        quality_cfg=qcfg_all,
        event_cfg=ecfg,
        test_corruption_spec=emp_spec,
        fold_tier_models_cache=hier_tier_cache,
    )
    export_experiment_bundle(
        exp=hier_emp_exp,
        output_dir=out_root,
        experiment_config=cfg,
        dataset_sha256=dataset_sha,
        seed=seed,
        run_id="stage2_hierarchical_synthetic_empirical_replay",
    )

    # 5. Compute held-out permutation importance with IDENTICAL unified RF config
    print("\n=== [5/5] Held-Out LOSO Permutation Importance ===", flush=True)
    wdata, X_df, _ = four_imu_bundle
    imp_df = compute_loso_permutation_importance(
        wdata=wdata,
        X_df=X_df,
        model_cfg=rf_cfg,
        n_repeats=3,
        top_k=25,
    )
    stage1_rf_dir = out_root / "stage1_random_forest_all_4_imus"
    if stage1_rf_dir.exists():
        imp_df.to_csv(stage1_rf_dir / "permutation_importance.csv", index=False)
    imp_df.to_csv(Path(rep_cfg["results_dir"]) / "permutation_importance_all_4_imus.csv", index=False)
    print("[OK] Stage 2 experiments and permutation importance complete!")


if __name__ == "__main__":
    main()
