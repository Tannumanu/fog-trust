# FoG-Trust — Experiment & Artifact Registry

**Purpose:** Reproducible ledger of every dataset audit, experiment run, and explainability output currently present in `results/`, including exact timestamps, true vs. logged hyperparameters, metrics, and scientific validity status.  
**Authoritative Dataset Checksum (`sensor_data.csv`):** `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`  
**Evaluation Universe:** `10,599` sliding windows (`2.0 s` / `0.5 s` stride; `2,336` FoG, `8,263` non-FoG), `22` subjects (`16` with FoG, `6` with 0 FoG), `101` GT episodes (`1.523` hours).

---

## 1. Non-Run Artifacts

| Artifact Path | Generated UTC | Seed / Params | Key Output / Provenance Note | Status |
|---|---|---|---|---|
| `results/data_audit.json` & `docs/data_audit_report.md` | `2026-12-08T16:36:18Z` | `expected_hz=60.0` | Verified `329,027 × 31` CSV, `seconds` timestamps, `177` macro `NaN` runs (`10.52–77.62 s`), `ankleL–back` $\phi=0.480$. Note: per-subject `node_missing_pct` only checks `acc_x`/`gyro_x`. | **VERIFIED** (minor partial-axis caveat) |
| `results/permutation_importance_all_4_imus.csv` & `results/runs/stage1_random_forest_all_4_imus/permutation_importance.csv` | `2026-12-09T03:29Z` (08:59 IST) | `seed=42`, `n_estimators=120`, `inner_cv=3`, `n_repeats=2` (`run_xai_and_ankleL.py`) | Top features across 16 evaluable folds: `ankleR_gyro_z_rms` (`0.0131`), `ankleL_gyro_z_energy` (`0.0114`), `ankleR_gyro_z_std` (`0.0112`), `ankleR_acc_freeze_index` (`0.0097`). **Provenance Warning:** Saved inside `stage1_random_forest_all_4_imus/` (`300` trees) even though computed with `120` trees. | **PROVISIONAL** (hyperparameter mismatch with Stage 1 RF) |
| `docs/research_report_draft.md` & `docs/supervisor_one_pager.md` | `2026-12-09T03:29:31Z` (08:59 IST) | Auto-compiled by `scripts/generate_research_summary.py` | Summarizes 14 run folders, Wilcoxon tests, and top-12 permutation features. **Audit Warning:** Reflects pre-fix outputs (identical `AURC`, `300` vs `120` tree mixing, confounded synthetic stress results). | **SUPERSEDED BY AUDIT** (re-compile after P0/P1 fixes) |

---

## 2. Executed LOSO Experiment Runs (`results/runs/`)

> **Important Provenance Warning Across All Stage 2 Runs:** `run_stage2_experiments.py` and `run_xai_and_ankleL.py` hardcoded `n_estimators=120, inner_cv_splits=3`, whereas `export_experiment_bundle` dumped `configs/default.yaml` (`n_estimators: 300`) into `run_metadata.json`. True tree counts are visible via `model_size_mb` (`4.37–7.01 MB` vs `10.83 MB` in Stage 1).  
> **Important AURC Warning:** In all runs below, `aurc` is identical across Strategies A, B, and D (or C and C+D) due to a bug in `cross_validation.py` L350–356. **Do not cite AURC values as comparative strategy evidence.**

### Table 2A — Run Provenance & Computational Efficiency

| Run ID | Timestamp (UTC) | Model | Sensor Config (`ch`) | Actual Trees / `inner_cv` | Logged Config Trees | Size (MB) | Mean Lat (ms) | p95 Lat (ms) | Condition | Validity Tag |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `stage1_dummy_all_4_imus` | `2026-12-08T16:54:17Z` | `dummy` | `all_4_imus` (`24`) | N/A | `300` | `0.013` | `8.18` | `10.32` | Natural | **VALID** (AURC bug only) |
| `stage1_logistic_regression_all_4_imus` | `2026-12-08T16:59:50Z` | `logistic_regression` | `all_4_imus` (`24`) | `inner_cv=5` | `300` | `0.026` | `7.92` | `9.95` | Natural | **PROVISIONAL** (AURC & `q_thr` dead at `45`) |
| `stage1_random_forest_all_4_imus` | `2026-12-08T17:15:06Z` | `random_forest` | `all_4_imus` (`24`) | `300` / `5` | `300` | `10.826` | `54.15` | `69.17` | Natural | **PROVISIONAL** (AURC, `q_thr=45` dead, FI `0.0` bug) |
| `stage2_hierarchical_routing_rf` | `2026-12-08T17:36:00Z` | `random_forest` | `hierarchical_4_imu_tiers` (`24`) | `120` / `3` | `300` | `4.370` | `34.44` | `46.15` | Natural | **PROVISIONAL** (Tier 1 size only, median-imputed train, AURC) |
| `stage2_ref_ankleL_gyro_rf` | `2026-12-08T17:39:14Z` | `random_forest` | `reference_ankleL_gyro` (`3`) | `120` / `3` | `300` | `6.662` | `28.50` | `41.40` | Natural | **PROVISIONAL** (`120` vs `300` trees, AURC) |
| `stage2_ablation_ankleR_rf` | `2026-12-08T17:42:25Z` | `random_forest` | `ankleR_only` (`6`) | `120` / `3` | `300` | `5.417` | `27.48` | `37.08` | Natural | **PROVISIONAL** (`120` vs `300` trees, AURC) |
| `stage2_ablation_back_rf` | `2026-12-08T17:45:42Z` | `random_forest` | `back_only` (`6`) | `120` / `3` | `300` | `5.757` | `31.55` | `48.64` | Natural | **PROVISIONAL** (`120` vs `300` trees, AURC) |
| `stage2_ablation_wrist_rf` | `2026-12-08T17:48:51Z` | `random_forest` | `wrist_only` (`6`) | `120` / `3` | `300` | `7.005` | `24.02` | `32.70` | Natural | **PROVISIONAL** (`120` vs `300` trees, AURC) |
| `stage2_ablation_ankleL_rf` | `2026-12-09T03:20:29Z` | `random_forest` | `ankleL_only` (`6`) | `120` / `3` | `300` | `5.383` | `18.97` | `25.79` | Natural | **PROVISIONAL** (`120` vs `300` trees, AURC) |
| `stage2_synthetic_markov_100ms` | `2026-12-08T18:02:28Z` | `random_forest` | `synthetic_markov_100ms` (`24`) | `120` / `3` | `300` | `4.521` | `38.12` | `49.65` | Synthetic (`100ms`, `20%`, co-drop `0.8`) | **CONFOUNDED** (Global train+test corruption) |
| `stage2_synthetic_markov_250ms` | `2026-12-08T18:12:51Z` | `random_forest` | `synthetic_markov_250ms` (`24`) | `120` / `3` | `300` | `4.686` | `25.83` | `30.90` | Synthetic (`250ms`, `20%`, co-drop `0.8`) | **CONFOUNDED** (Global train+test corruption) |
| `stage2_synthetic_markov_500ms` | `2026-12-08T18:22:02Z` | `random_forest` | `synthetic_markov_500ms` (`24`) | `120` / `3` | `300` | `4.861` | `27.12` | `37.33` | Synthetic (`500ms`, `20%`, co-drop `0.8`) | **CONFOUNDED** (Global train+test corruption) |
| `stage2_synthetic_markov_1000ms` | `2026-12-08T18:30:57Z` | `random_forest` | `synthetic_markov_1000ms` (`24`) | `120` / `3` | `300` | `4.932` | `28.39` | `39.58` | Synthetic (`1000ms`, `20%`, co-drop `0.8`) | **CONFOUNDED** (Global train+test corruption) |
| `stage2_synthetic_empirical_replay` | `2026-12-08T18:34:38Z` | `random_forest` | `synthetic_empirical_replay` (`24`) | `120` / `3` | `300` | `4.640` | `24.08` | `29.29` | Synthetic (Empirical replay, `155` masks) | **CONFOUNDED** (Global train+test + self-mask leak) |

---

### Table 2B — Strategy Metrics Summary (`metrics_summary.csv` — Exact Saved Values)

| Run ID | Strategy | Cov (%) | Win P | Win R | Spec | Win F1 | PR-AUC | AUROC | AURC* | EvRec (Det/101) | ModErr / SensLoss | FA/hr (Total) | Delay (ms)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_dummy_all_4_imus` | `strategy_a_observed_only` | `84.80` | `0.000` | `0.000` | `1.000` | `0.000` | `0.213` | `0.500` | `0.292` | `0.000` (`0`) | `78 / 23` | `0.00` | `N/A` |
| `stage1_dummy_all_4_imus` | `strategy_b_short_gap_interp` | `100.00` | `0.000` | `0.000` | `1.000` | `0.000` | `0.220` | `0.500` | `0.292` | `0.000` (`0`) | `101 / 0` | `0.00` | `N/A` |
| `stage1_dummy_all_4_imus` | `strategy_d_trust_gate` | `96.52` | `0.000` | `0.000` | `1.000` | `0.000` | `0.225` | `0.500` | `0.292` | `0.000` (`0`) | `96 / 5` | `0.00` | `N/A` |
| `stage1_logistic_regression_all_4_imus` | `strategy_a_observed_only` | `84.80` | `0.406` | `0.860` | `0.659` | `0.552` | `0.399` | `0.789` | `0.302` | `0.713` (`72`) | `6 / 23` | `218.61` | `-1933.3` |
| `stage1_logistic_regression_all_4_imus` | `strategy_b_short_gap_interp` | `100.00` | `0.419` | `0.834` | `0.674` | `0.558` | `0.417` | `0.794` | `0.302` | `0.931` (`94`) | `7 / 0` | `248.15` | `-1700.0` |
| `stage1_logistic_regression_all_4_imus` | `strategy_d_trust_gate` | `72.66` | `0.447` | `0.924` | `0.688` | `0.602` | `0.411` | `0.800` | `0.302` | `0.762` (`77`) | `9 / 15` | `164.12` | `-1500.0` |
| `stage1_random_forest_all_4_imus` | `strategy_a_observed_only` | `84.80` | `0.592` | `0.659` | `0.877` | `0.624` | `0.635` | `0.874` | `0.099` | `0.663` (`67`) | `11 / 23` | `115.54` | `-1500.0` |
| `stage1_random_forest_all_4_imus` | `strategy_b_short_gap_interp` | `100.00` | `0.594` | `0.661` | `0.873` | `0.626` | `0.645` | `0.863` | `0.099` | `0.871` (`88`) | `13 / 0` | `137.86` | `-1350.0` |
| `stage1_random_forest_all_4_imus` | `strategy_d_trust_gate` | `78.55` | `0.709` | `0.711` | `0.919` | `0.710` | `0.687` | `0.898` | `0.099` | `0.772` (`78`) | `18 / 5` | `70.90` | `-1000.0` |
| `stage2_hierarchical_routing_rf` | `strategy_c_hierarchical_fallback` | `100.00` | `0.570` | `0.676` | `0.856` | `0.618` | `0.660` | `0.869` | `0.117` | `0.861` (`87`) | `14 / 0` | `145.74` | `-1200.0` |
| `stage2_hierarchical_routing_rf` | `strategy_cd_fallback_plus_trust_gate` | `82.79` | `0.673` | `0.727` | `0.901` | `0.699` | `0.702` | `0.899` | `0.117` | `0.802` (`81`) | `20 / 0` | `86.66` | `-1000.0` |
| `stage2_ref_ankleL_gyro_rf` | `strategy_a_observed_only` | `96.93` | `0.512` | `0.768` | `0.791` | `0.614` | `0.554` | `0.829` | `0.166` | `0.891` (`90`) | `5 / 6` | `239.62` | `-950.0` |
| `stage2_ref_ankleL_gyro_rf` | `strategy_b_short_gap_interp` | `96.94` | `0.512` | `0.768` | `0.791` | `0.614` | `0.554` | `0.829` | `0.166` | `0.891` (`90`) | `5 / 6` | `239.62` | `-950.0` |
| `stage2_ref_ankleL_gyro_rf` | `strategy_d_trust_gate` | `78.70` | `0.570` | `0.823` | `0.839` | `0.674` | `0.579` | `0.850` | `0.166` | `0.822` (`83`) | `12 / 6` | `152.30` | `-600.0` |
| `stage2_ablation_ankleR_rf` | `strategy_a_observed_only` | `96.45` | `0.597` | `0.795` | `0.841` | `0.682` | `0.669` | `0.876` | `0.136` | `0.901` (`91`) | `10 / 0` | `170.69` | `-1100.0` |
| `stage2_ablation_ankleR_rf` | `strategy_b_short_gap_interp` | `97.14` | `0.597` | `0.795` | `0.842` | `0.682` | `0.669` | `0.877` | `0.136` | `0.901` (`91`) | `10 / 0` | `170.69` | `-1100.0` |
| `stage2_ablation_ankleR_rf` | `strategy_d_trust_gate` | `76.97` | `0.671` | `0.868` | `0.882` | `0.757` | `0.705` | `0.897` | `0.136` | `0.782` (`79`) | `22 / 0` | `100.44` | `-500.0` |
| `stage2_ablation_ankleL_rf` | `strategy_b_short_gap_interp` | `96.94` | `0.437` | `0.653` | `0.760` | `0.524` | `0.415` | `0.759` | `0.227` | `0.842` (`85`) | `10 / 6` | `213.36` | `-1200.0` |
| `stage2_ablation_ankleL_rf` | `strategy_d_trust_gate` | `79.64` | `0.484` | `0.698` | `0.788` | `0.572` | `0.430` | `0.780` | `0.227` | `0.762` (`77`) | `18 / 6` | `137.86` | `-1000.0` |
| `stage2_ablation_back_rf` | `strategy_b_short_gap_interp` | `92.72` | `0.452` | `0.740` | `0.745` | `0.561` | `0.493` | `0.809` | `0.191` | `0.782` (`79`) | `7 / 15` | `215.98` | `-2000.0` |
| `stage2_ablation_back_rf` | `strategy_d_trust_gate` | `72.75` | `0.494` | `0.797` | `0.788` | `0.610` | `0.505` | `0.837` | `0.191` | `0.703` (`71`) | `12 / 18` | `139.17` | `-1200.0` |
| `stage2_ablation_wrist_rf` | `strategy_b_short_gap_interp` | `96.88` | `0.400` | `0.757` | `0.675` | `0.524` | `0.401` | `0.758` | `0.201` | `0.822` (`83`) | `15 / 3` | `261.28` | `-1600.0` |
| `stage2_ablation_wrist_rf` | `strategy_d_trust_gate` | `75.49` | `0.457` | `0.819` | `0.729` | `0.587` | `0.437` | `0.802` | `0.201` | `0.753` (`76`) | `19 / 6` | `173.31` | `-1300.0` |
| `stage2_synthetic_markov_100ms` | `strategy_a_observed_only` | `0.00` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `0.130` | `0.000` (`0`) | `0 / 101` | `0.00` | `N/A` |
| `stage2_synthetic_markov_100ms` | `strategy_b_short_gap_interp` | `98.57` | `0.568` | `0.675` | `0.855` | `0.617` | `0.640` | `0.855` | `0.123` | `0.881` (`89`) | `12 / 0` | `148.36` | `-1400.0` |
| `stage2_synthetic_markov_100ms` | `strategy_d_trust_gate` | `65.76` | `0.676` | `0.719` | `0.906` | `0.697` | `0.706` | `0.901` | `0.123` | `0.654` (`66`) | `12 / 23` | `71.56` | `-600.0` |
| `stage2_synthetic_markov_250ms` | `strategy_b_short_gap_interp` | `93.44` | `0.549` | `0.683` | `0.839` | `0.608` | `0.646` | `0.857` | `0.136` | `0.861` (`87`) | `12 / 2` | `171.34` | `-1100.0` |
| `stage2_synthetic_markov_250ms` | `strategy_d_trust_gate` | `65.65` | `0.653` | `0.755` | `0.897` | `0.700` | `0.694` | `0.897` | `0.136` | `0.743` (`75`) | `11 / 15` | `84.69` | `-600.0` |
| `stage2_synthetic_markov_500ms` | `strategy_b_short_gap_interp` | `94.15` | `0.531` | `0.667` | `0.833` | `0.592` | `0.641` | `0.849` | `0.144` | `0.861` (`87`) | `13 / 1` | `189.72` | `-1300.0` |
| `stage2_synthetic_markov_500ms` | `strategy_d_trust_gate` | `61.96` | `0.646` | `0.697` | `0.890` | `0.670` | `0.702` | `0.891` | `0.144` | `0.733` (`74`) | `12 / 15` | `79.43` | `500.0` |
| `stage2_synthetic_markov_1000ms` | `strategy_b_short_gap_interp` | `95.60` | `0.544` | `0.703` | `0.834` | `0.613` | `0.636` | `0.863` | `0.155` | `0.852` (`86`) | `13 / 2` | `200.88` | `-1200.0` |
| `stage2_synthetic_markov_1000ms` | `strategy_d_trust_gate` | `58.08` | `0.658` | `0.756` | `0.892` | `0.704` | `0.676` | `0.900` | `0.155` | `0.733` (`74`) | `10 / 17` | `91.25` | `458.4` |
| `stage2_synthetic_empirical_replay` | `strategy_a_observed_only` | `10.16` | `0.552` | `0.748` | `0.824` | `0.635` | `0.627` | `0.831` | `0.174` | `0.109` (`11`) | `0 / 90` | `23.63` | `-1683.3` |
| `stage2_synthetic_empirical_replay` | `strategy_b_short_gap_interp` | `100.00` | `0.491` | `0.693` | `0.797` | `0.575` | `0.527` | `0.807` | `0.174` | `0.842` (`85`) | `16 / 0` | `173.97` | `-1700.0` |
| `stage2_synthetic_empirical_replay` | `strategy_d_trust_gate` | `52.79` | `0.617` | `0.674` | `0.869` | `0.644` | `0.620` | `0.825` | `0.174` | `0.465` (`47`) | `12 / 42` | `52.52` | `-1600.0` |

*\*AURC values are currently identical across strategies within a run due to the `cross_validation.py` bug; Delay values reflect `window_start_ms - gt_start_ms` rather than causal `window_end_ms`.*

---

## 3. Required Future / Re-Run Experiments (Pending Developer Implementation)

1. **`EXP-FIX-01`:** Re-run Stage 1 & Stage 2 under **unified YAML config** after fixing P0 bugs (`AURC`, `q_thr=45`, Freeze Index `NaN`, partial-axis masks).
2. **`EXP-STRESS-ISOLATED`:** Re-run Markov (`100, 250, 500, 1000 ms`) & Empirical Replay with **clean training folds** and **held-out-excluded mask pool**, evaluating Strategies A, B, D, **C, and C+D**.
3. **`EXP-EVENT-HYSTERESIS`:** Evaluate temporal persistence (`min_consecutive_fog_windows=2, 3`) and causal latency (`window_end_ms`) to test whether `FA/hr` can be lowered cleanly.
4. **`EXP-CALIBRATION`:** Evaluate raw vs. Platt-calibrated Brier Score and Expected Calibration Error (ECE).
5. **`EXP-EDGE-FAST`:** Benchmark NumPy-only single-window inference + feature extraction latency, plus native-`NaN` `HistGradientBoostingClassifier` and pruned RF (`< 10 ms` check).
6. **`EXP-SENSITIVITY`:** Run `fog_fraction_threshold` sensitivity (`0.10`, `0.25`, `0.50`) and event-matching overlap sensitivity (`0.1`, `0.3`, `0.5`).
