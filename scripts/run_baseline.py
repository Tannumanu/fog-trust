"""CLI script to execute Stage 1 LOSO baselines on the real FoG-STAR dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from fogtrust.data.loader import load_sensor_data
from fogtrust.data.schema import get_sensor_columns_for_positions
from fogtrust.evaluation.cross_validation import (
    prepare_windows_and_features,
    run_loso_experiment,
)
from fogtrust.evaluation.event_metrics import EventEvalConfig
from fogtrust.models.baseline import ModelConfig
from fogtrust.preprocessing.windowing import WindowSpec
from fogtrust.quality.quality_score import QualityConfig
from fogtrust.reporting.export import export_experiment_bundle
from fogtrust.utils.config import load_config
from fogtrust.utils.reproducibility import compute_sha256, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FoG-Trust Stage 1 LOSO baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dummy", "logistic_regression", "random_forest", "hist_gb"],
        help="Baseline models to evaluate.",
    )
    parser.add_argument("--sensor-config", default="all_4_imus")
    parser.add_argument("--min-consecutive-fog", type=int, default=None)
    parser.add_argument("--fog-fraction-threshold", type=float, default=None)
    parser.add_argument("--overlap-threshold", type=float, default=None)
    parser.add_argument("--run-prefix", default="stage1")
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
    if not schema_res.is_valid:
        raise RuntimeError(f"Invalid dataset schema: {schema_res.errors}")

    dataset_sha = compute_sha256(ds_cfg["sensor_csv"])
    positions = cfg["sensor_configurations"][args.sensor_config]
    sensor_cols = get_sensor_columns_for_positions(df_raw.columns, positions=positions)

    unit_scale = 1000.0 if ds_cfg.get("timestamp_unit", "seconds") == "seconds" else 1.0
    fog_thr = (
        float(args.fog_fraction_threshold)
        if args.fog_fraction_threshold is not None
        else float(w_cfg["fog_fraction_threshold"])
    )
    ov_thr = (
        float(args.overlap_threshold)
        if args.overlap_threshold is not None
        else float(ev_cfg["overlap_threshold"])
    )
    min_consec = (
        int(args.min_consecutive_fog)
        if args.min_consecutive_fog is not None
        else int(ev_cfg.get("min_consecutive_fog_windows", 1))
    )
    wspec = WindowSpec(
        window_seconds=float(w_cfg["window_seconds"]),
        stride_seconds=float(w_cfg["stride_seconds"]),
        expected_hz=float(ds_cfg["expected_sampling_hz"]),
        fog_fraction_threshold=fog_thr,
        unit_scale_to_ms=unit_scale,
    )
    qcfg = QualityConfig(
        minimum_usable_channels=min(int(q_cfg["minimum_usable_channels"]), len(sensor_cols)),
        short_gap_limit_ms=float(q_cfg["short_gap_limit_ms"]),
    )
    ecfg = EventEvalConfig(
        merge_gap_seconds=float(ev_cfg["merge_gap_seconds"]),
        min_episode_seconds=float(ev_cfg["min_episode_seconds"]),
        max_uncertain_bridge_ms=float(ev_cfg["max_uncertain_bridge_ms"]),
        overlap_threshold=ov_thr,
        min_consecutive_fog_windows=min_consec,
    )

    out_root = Path(rep_cfg["results_dir"]) / "runs"

    print(f"Precomputing windows and features once for '{args.sensor_config}' ({len(sensor_cols)} channels)...", flush=True)
    interp_bundle = prepare_windows_and_features(
        df_raw=df_raw,
        sensor_columns=sensor_cols,
        window_spec=wspec,
        quality_cfg=qcfg,
        use_short_gap_interp=True,
    )
    print(f"[OK] Prepared {len(interp_bundle[1]):,} windows × {interp_bundle[1].shape[1]} features.", flush=True)

    for model_name in args.models:
        print(f"\n=== Running 22-Subject LOSO for model='{model_name}' ({args.sensor_config}) ===")
        model_cfg = ModelConfig(
            name=model_name,
            random_state=seed,
            n_estimators=int(m_cfg["n_estimators"]),
            max_depth=m_cfg.get("max_depth"),
            min_samples_leaf=int(m_cfg.get("min_samples_leaf", 2)),
            class_weight=m_cfg.get("class_weight"),
            calibration_method=str(m_cfg.get("calibration_method", "sigmoid")),
            inner_cv_splits=int(m_cfg.get("inner_cv_splits", 5)),
            n_jobs=int(m_cfg.get("n_jobs", -1)),
        )
        exp = run_loso_experiment(
            df_raw=df_raw,
            sensor_columns=sensor_cols,
            sensor_config_name=args.sensor_config,
            model_cfg=model_cfg,
            window_spec=wspec,
            quality_cfg=qcfg,
            event_cfg=ecfg,
            enable_calibration=(model_name != "dummy"),
            tune_thresholds=(model_name != "dummy"),
            progress_callback=lambda idx, tot, subj: print(
                f"  Fold {idx:02d}/{tot} (held-out subject={subj})", flush=True
            ),
            precomputed_interp_bundle=interp_bundle,
        )

        run_dir = export_experiment_bundle(
            exp=exp,
            output_dir=out_root,
            experiment_config=cfg,
            dataset_sha256=dataset_sha,
            seed=seed,
            run_id=f"{args.run_prefix}_{model_name}_{args.sensor_config}",
        )
        print(f"[SAVED] {run_dir}")
        for sname, pm in exp.pooled_metrics_by_strategy.items():
            em = exp.event_metrics_by_strategy[sname]
            print(
                f"  [{sname}] cov={pm['coverage_percent']}% | "
                f"P={pm['precision']} R={pm['recall']} Spec={pm['specificity']} "
                f"F1={pm['f1']} PR-AUC={pm['pr_auc']} AURC={pm['aurc']} | "
                f"EvRec={em['event_recall']} Det={em['detected_event_count']}/{em['total_gt_episodes']} "
                f"(ModErr={em['missed_model_error_count']}, SensLoss={em['uncertain_sensor_loss_count']}) "
                f"FA/hr={em['false_alerts_per_total_hour']}"
            )
        print(
            f"  [Efficiency] size={exp.efficiency_summary['model_size_mb']} MB | "
            f"mean_lat={exp.efficiency_summary['mean_inference_latency_ms']} ms | "
            f"p95_lat={exp.efficiency_summary['p95_inference_latency_ms']} ms"
        )


if __name__ == "__main__":
    main()
