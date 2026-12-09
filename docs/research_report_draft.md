# FoG-Trust: Experimental Research Report

> **Research Prototype Notice:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`). It is not a medical device, diagnostic tool, or patient-safety service.

## Abstract

Wearable Freezing-of-Gait (FoG) monitoring systems operating over Bluetooth Low Energy (BLE) experience packet drops and prolonged sensor disconnections. Standard classifiers either emit unflagged predictions despite absent input streams or discard corrupted windows, masking failure rates via survivorship bias. We present **FoG-Trust**, a quality-aware evaluation workbench built on the **FoG-STAR** dataset ($n = 22$ participants with Parkinson's disease, `329,027` synchronized 60 Hz samples across 4 IMUs, `101` expert-annotated FoG episodes). Auditing the released CSV reveals that timestamps are recorded in seconds (not milliseconds as stated in summary documentation) and that all `177` natural `NaN` runs are multi-second macro-outages (`10.5 s` to `77.6 s`), with strong co-failure between `ankleL` and `back` ($\phi = 0.480$) while `wrist` fails nearly independently ($\phi = -0.041$). Under strict 22-subject Leave-One-Subject-Out (LOSO) evaluation on a fixed test universe, we compare observed-only filtering, bounded short-gap recovery, hierarchical sensor-subset routing, and a two-dimensional Trust Gate (`Signal Quality` $\times$ `Grouped-Calibrated Confidence`) using 3-state event attribution (*Detected*, *Missed — Model Error*, and *Uncertain — Sensor Loss*) alongside Risk–Coverage analysis (AURC).

---

## 1. Table 1 — Empirical BLE Failure Audit of FoG-STAR

- **Dataset SHA-256:** `888875133fef386a...`
- **Cohort:** `22` subjects (`16` with FoG episodes, `6` with 0 FoG), `106` trials (`1.523` hours at `60.0` Hz).
- **Episodes by Severity:** Akinesia `36`, Trembling `35`, Shuffling `30`.
- **Missingness vs. FoG State:** `17.69%` during FoG vs. `14.66%` during non-FoG (`40.68%` of `NaN` runs overlap active FoG).

| IMU Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) |
|---|---:|---:|---:|---:|
| `ankleL` | 3.111% | 3.111% | 3.111% | 3.111% |
| `ankleR` | 3.578% | 2.884% | 3.578% | 3.578% |
| `back` | 8.619% | 7.331% | 7.739% | 8.211% |
| `wrist` | 4.900% | 3.103% | 3.485% | 4.900% |

## 2. Table 2 — Full 22-Subject LOSO Benchmark Matrix (Fixed Test Universe)

| Run ID | Model | Sensors | Strategy | Coverage (%) | Window F1 | Window PR-AUC | AURC | Event Recall | Detected / GT | Missed (Model) | Uncertain (Sensor) | FA / hr | Size (MB) | Mean Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `strategy_a_observed_only` | 84.8 | 0.000 | 0.213 | 0.292 | 0.000 | 0/101 | 78 | 23 | 0.00 | 0.01 | 8.18 |
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `strategy_b_short_gap_interp` | 100.0 | 0.000 | 0.220 | 0.292 | 0.000 | 0/101 | 101 | 0 | 0.00 | 0.01 | 8.18 |
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `strategy_d_trust_gate` | 96.5 | 0.000 | 0.225 | 0.292 | 0.000 | 0/101 | 96 | 5 | 0.00 | 0.01 | 8.18 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `strategy_a_observed_only` | 84.8 | 0.551 | 0.399 | 0.302 | 0.713 | 72/101 | 6 | 23 | 218.61 | 0.03 | 7.92 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `strategy_b_short_gap_interp` | 100.0 | 0.558 | 0.417 | 0.302 | 0.931 | 94/101 | 7 | 0 | 248.15 | 0.03 | 7.92 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `strategy_d_trust_gate` | 72.7 | 0.602 | 0.411 | 0.302 | 0.762 | 77/101 | 9 | 15 | 164.12 | 0.03 | 7.92 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `strategy_a_observed_only` | 84.8 | 0.624 | 0.634 | 0.099 | 0.663 | 67/101 | 11 | 23 | 115.54 | 10.83 | 54.15 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `strategy_b_short_gap_interp` | 100.0 | 0.626 | 0.645 | 0.099 | 0.871 | 88/101 | 13 | 0 | 137.86 | 10.83 | 54.15 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `strategy_d_trust_gate` | 78.5 | 0.710 | 0.687 | 0.099 | 0.772 | 78/101 | 18 | 5 | 70.90 | 10.83 | 54.15 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `strategy_a_observed_only` | 96.9 | 0.524 | 0.415 | 0.227 | 0.842 | 85/101 | 10 | 6 | 213.36 | 5.38 | 18.97 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `strategy_b_short_gap_interp` | 96.9 | 0.524 | 0.415 | 0.227 | 0.842 | 85/101 | 10 | 6 | 213.36 | 5.38 | 18.97 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `strategy_d_trust_gate` | 79.6 | 0.572 | 0.430 | 0.227 | 0.762 | 77/101 | 18 | 6 | 137.86 | 5.38 | 18.97 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `strategy_a_observed_only` | 96.5 | 0.682 | 0.669 | 0.136 | 0.901 | 91/101 | 10 | 0 | 170.69 | 5.42 | 27.48 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `strategy_b_short_gap_interp` | 97.1 | 0.682 | 0.669 | 0.136 | 0.901 | 91/101 | 10 | 0 | 170.69 | 5.42 | 27.48 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `strategy_d_trust_gate` | 77.0 | 0.757 | 0.705 | 0.136 | 0.782 | 79/101 | 22 | 0 | 100.44 | 5.42 | 27.48 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `strategy_a_observed_only` | 91.4 | 0.558 | 0.484 | 0.191 | 0.752 | 76/101 | 7 | 18 | 215.98 | 5.76 | 31.55 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `strategy_b_short_gap_interp` | 92.7 | 0.561 | 0.493 | 0.191 | 0.782 | 79/101 | 7 | 15 | 215.98 | 5.76 | 31.55 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `strategy_d_trust_gate` | 72.8 | 0.610 | 0.504 | 0.191 | 0.703 | 71/101 | 12 | 18 | 139.17 | 5.76 | 31.55 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `strategy_a_observed_only` | 95.1 | 0.517 | 0.397 | 0.201 | 0.792 | 80/101 | 15 | 6 | 260.62 | 7.01 | 24.02 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `strategy_b_short_gap_interp` | 96.9 | 0.523 | 0.401 | 0.201 | 0.822 | 83/101 | 15 | 3 | 261.28 | 7.01 | 24.02 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `strategy_d_trust_gate` | 75.5 | 0.587 | 0.437 | 0.201 | 0.752 | 76/101 | 19 | 6 | 173.31 | 7.01 | 24.02 |
| `stage2_hierarchical_routing_rf` | `random_forest` | `hierarchical_4_imu_tiers` | `strategy_c_hierarchical_fallback` | 100.0 | 0.618 | 0.660 | 0.117 | 0.861 | 87/101 | 14 | 0 | 145.74 | 4.37 | 34.44 |
| `stage2_hierarchical_routing_rf` | `random_forest` | `hierarchical_4_imu_tiers` | `strategy_cd_fallback_plus_trust_gate` | 82.8 | 0.699 | 0.702 | 0.117 | 0.802 | 81/101 | 20 | 0 | 86.66 | 4.37 | 34.44 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `strategy_a_observed_only` | 96.9 | 0.614 | 0.554 | 0.166 | 0.891 | 90/101 | 5 | 6 | 239.62 | 6.66 | 28.50 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `strategy_b_short_gap_interp` | 96.9 | 0.614 | 0.554 | 0.166 | 0.891 | 90/101 | 5 | 6 | 239.62 | 6.66 | 28.50 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `strategy_d_trust_gate` | 78.7 | 0.674 | 0.579 | 0.166 | 0.822 | 83/101 | 12 | 6 | 152.30 | 6.66 | 28.50 |
| `stage2_synthetic_empirical_replay` | `random_forest` | `synthetic_empirical_replay` | `strategy_a_observed_only` | 10.2 | 0.635 | 0.627 | 0.173 | 0.109 | 11/101 | 0 | 90 | 23.63 | 4.64 | 24.08 |
| `stage2_synthetic_empirical_replay` | `random_forest` | `synthetic_empirical_replay` | `strategy_b_short_gap_interp` | 100.0 | 0.575 | 0.527 | 0.173 | 0.842 | 85/101 | 16 | 0 | 173.97 | 4.64 | 24.08 |
| `stage2_synthetic_empirical_replay` | `random_forest` | `synthetic_empirical_replay` | `strategy_d_trust_gate` | 52.8 | 0.644 | 0.620 | 0.173 | 0.465 | 47/101 | 12 | 42 | 52.52 | 4.64 | 24.08 |
| `stage2_synthetic_markov_1000ms` | `random_forest` | `synthetic_markov_1000ms` | `strategy_a_observed_only` | 4.3 | 0.564 | 0.488 | 0.158 | 0.238 | 24/101 | 0 | 77 | 20.35 | 4.93 | 28.39 |
| `stage2_synthetic_markov_1000ms` | `random_forest` | `synthetic_markov_1000ms` | `strategy_b_short_gap_interp` | 95.6 | 0.613 | 0.636 | 0.155 | 0.852 | 86/101 | 13 | 2 | 200.88 | 4.93 | 28.39 |
| `stage2_synthetic_markov_1000ms` | `random_forest` | `synthetic_markov_1000ms` | `strategy_d_trust_gate` | 58.1 | 0.704 | 0.676 | 0.155 | 0.733 | 74/101 | 10 | 17 | 91.25 | 4.93 | 28.39 |
| `stage2_synthetic_markov_100ms` | `random_forest` | `synthetic_markov_100ms` | `strategy_a_observed_only` | 0.0 | N/A | N/A | 0.130 | 0.000 | 0/101 | 0 | 101 | 0.00 | 4.52 | 38.12 |
| `stage2_synthetic_markov_100ms` | `random_forest` | `synthetic_markov_100ms` | `strategy_b_short_gap_interp` | 98.6 | 0.617 | 0.640 | 0.123 | 0.881 | 89/101 | 12 | 0 | 148.36 | 4.52 | 38.12 |
| `stage2_synthetic_markov_100ms` | `random_forest` | `synthetic_markov_100ms` | `strategy_d_trust_gate` | 65.8 | 0.697 | 0.706 | 0.123 | 0.653 | 66/101 | 12 | 23 | 71.56 | 4.52 | 38.12 |
| `stage2_synthetic_markov_250ms` | `random_forest` | `synthetic_markov_250ms` | `strategy_a_observed_only` | 0.0 | 0.000 | 0.500 | 0.138 | 0.000 | 0/101 | 0 | 101 | 0.66 | 4.69 | 25.82 |
| `stage2_synthetic_markov_250ms` | `random_forest` | `synthetic_markov_250ms` | `strategy_b_short_gap_interp` | 93.4 | 0.608 | 0.646 | 0.136 | 0.861 | 87/101 | 12 | 2 | 171.34 | 4.69 | 25.82 |
| `stage2_synthetic_markov_250ms` | `random_forest` | `synthetic_markov_250ms` | `strategy_d_trust_gate` | 65.7 | 0.700 | 0.694 | 0.136 | 0.743 | 75/101 | 11 | 15 | 84.69 | 4.69 | 25.82 |
| `stage2_synthetic_markov_500ms` | `random_forest` | `synthetic_markov_500ms` | `strategy_a_observed_only` | 0.6 | 0.593 | 0.459 | 0.145 | 0.099 | 10/101 | 0 | 91 | 5.91 | 4.86 | 27.12 |
| `stage2_synthetic_markov_500ms` | `random_forest` | `synthetic_markov_500ms` | `strategy_b_short_gap_interp` | 94.2 | 0.592 | 0.641 | 0.144 | 0.861 | 87/101 | 13 | 1 | 189.72 | 4.86 | 27.12 |
| `stage2_synthetic_markov_500ms` | `random_forest` | `synthetic_markov_500ms` | `strategy_d_trust_gate` | 62.0 | 0.670 | 0.702 | 0.144 | 0.733 | 74/101 | 12 | 15 | 79.43 | 4.86 | 27.12 |

## 3. Table 3 — Episode Failure Attribution by FoG Severity

| Pipeline | Strategy | Severity | GT Episodes | Detected | Missed (Model Error) | Uncertain (Sensor Loss) | Event Recall |
|---|---|---|---:|---:|---:|---:|---:|
| All 4 IMUs RF | `strategy_a_observed_only` | Akinesia | 36 | 31 | 0 | 5 | 0.861 |
| All 4 IMUs RF | `strategy_a_observed_only` | Shuffling | 30 | 10 | 7 | 13 | 0.333 |
| All 4 IMUs RF | `strategy_a_observed_only` | Trembling | 35 | 26 | 4 | 5 | 0.743 |
| All 4 IMUs RF | `strategy_b_short_gap_interp` | Akinesia | 36 | 35 | 1 | 0 | 0.972 |
| All 4 IMUs RF | `strategy_b_short_gap_interp` | Shuffling | 30 | 22 | 8 | 0 | 0.733 |
| All 4 IMUs RF | `strategy_b_short_gap_interp` | Trembling | 35 | 31 | 4 | 0 | 0.886 |
| All 4 IMUs RF | `strategy_d_trust_gate` | Akinesia | 36 | 35 | 1 | 0 | 0.972 |
| All 4 IMUs RF | `strategy_d_trust_gate` | Shuffling | 30 | 16 | 9 | 5 | 0.533 |
| All 4 IMUs RF | `strategy_d_trust_gate` | Trembling | 35 | 27 | 8 | 0 | 0.771 |
| Hierarchical Fallback RF | `strategy_c_hierarchical_fallback` | Akinesia | 36 | 36 | 0 | 0 | 1.000 |
| Hierarchical Fallback RF | `strategy_c_hierarchical_fallback` | Shuffling | 30 | 20 | 10 | 0 | 0.667 |
| Hierarchical Fallback RF | `strategy_c_hierarchical_fallback` | Trembling | 35 | 31 | 4 | 0 | 0.886 |
| Hierarchical Fallback RF | `strategy_cd_fallback_plus_trust_gate` | Akinesia | 36 | 35 | 1 | 0 | 0.972 |
| Hierarchical Fallback RF | `strategy_cd_fallback_plus_trust_gate` | Shuffling | 30 | 18 | 12 | 0 | 0.600 |
| Hierarchical Fallback RF | `strategy_cd_fallback_plus_trust_gate` | Trembling | 35 | 28 | 7 | 0 | 0.800 |

## 4. Table 4 — Subject-Level Statistical Comparisons (Paired Wilcoxon, Small n ≤ 22 Caution)

| Comparison | Metric | Evaluable Subjects | Median Δ (B − A) | Wilcoxon p |
|---|---|---:|---:|---:|
| `all_4_imus`: Strategy B vs. Strategy D (2D Trust Gate) | `f1` | 16 | 0.0503 | 0.6378 |
| `all_4_imus`: Strategy B vs. Strategy D (2D Trust Gate) | `pr_auc` | 16 | 0.0191 | 0.8999 |
| `all_4_imus`: Strategy B vs. Strategy D (2D Trust Gate) | `balanced_accuracy` | 16 | 0.0299 | 0.1439 |
| `all_4_imus`: Strategy B vs. Strategy D (2D Trust Gate) | `event_recall` | 16 | 0.0000 | 0.0431 |
| Stage 1 Trust Gate vs. Stage 2 Hierarchical+Trust Gate | `pr_auc` | 16 | -0.0003 | 0.5966 |
| Stage 1 Trust Gate vs. Stage 2 Hierarchical+Trust Gate | `coverage_percent` | 22 | 2.6100 | 0.0392 |
| Stage 1 Trust Gate vs. Stage 2 Hierarchical+Trust Gate | `event_recall` | 16 | 0.0000 | 0.1441 |
| `all_4_imus` vs. `ankleR_only` (Strategy D) | `f1` | 16 | 0.0221 | 0.2805 |

## 5. Table 5 — Top Held-Out Features (LOSO Permutation Importance on Balanced Accuracy)

| Rank | Feature | Mean Importance | Std Across Evaluable Folds | Evaluable Folds |
|---:|---|---:|---:|---:|
| 1 | `ankleR_gyro_z_rms` | 0.01307 | 0.01126 | 16 |
| 2 | `ankleL_gyro_z_energy` | 0.01141 | 0.00896 | 16 |
| 3 | `ankleR_gyro_z_std` | 0.01122 | 0.01180 | 16 |
| 4 | `ankleR_acc_freeze_index` | 0.00970 | 0.01266 | 16 |
| 5 | `ankleL_gyro_z_median` | 0.00856 | 0.00771 | 16 |
| 6 | `ankleL_gyro_z_std` | 0.00851 | 0.00829 | 16 |
| 7 | `ankleL_gyro_z_rms` | 0.00819 | 0.00903 | 16 |
| 8 | `back_acc_freeze_index` | 0.00803 | 0.02226 | 16 |
| 9 | `ankleL_acc_freeze_index` | 0.00754 | 0.00719 | 16 |
| 10 | `ankleR_gyro_z_energy` | 0.00720 | 0.00898 | 16 |
| 11 | `ankleL_gyro_z_zcr` | 0.00718 | 0.00788 | 16 |
| 12 | `back_acc_z_max` | 0.00655 | 0.01138 | 16 |

## 6. Threats to Validity & Protocol Notes
1. **Cohort size (`n = 22`):** Bootstrap 95% CIs and paired Wilcoxon p-values must be treated cautiously; 6 subjects have zero FoG episodes.
2. **Protocol distinction:** Original FoG-STAR literature evaluated a single-ankle CNN on an 11-train / 5-val / 6-test split; FoG-Trust evaluates under full 22-subject LOSO cross-validation.
3. **Natural vs. Synthetic Missingness:** Controlled Markov burst runs (`stage2_synthetic_markov_*`) and empirical replay are explicitly separated from natural FoG-STAR observations.
