# FoG-Trust: Post-Audit Experimental Research Report

> **Research Prototype Notice:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`). It is not a medical device, diagnostic tool, or patient-safety service.
> **Provenance & Audit Status:** Verified against post-audit master (`POST_AUDIT_VERIFICATION_REPORT.md` verdict **PASS**; `44 pytest tests passed; 4 expected warnings.`). Narrative claims are guarded at generation time against the frozen v1.0 snapshot (`FROZEN_V1_RUN_IDS`, dataset SHA-256, CSVs, and Wilcoxon checks). Pre-audit preliminary outputs are archived separately in `results/archive_pre_audit_v0/`.

## Abstract

Wearable Freezing-of-Gait (FoG) monitoring systems operating over Bluetooth Low Energy (BLE) experience both short packet drops and prolonged sensor disconnections. Standard classifiers either emit unflagged predictions despite absent input streams or discard corrupted windows, hiding real-world failure rates behind survivorship bias. We present **FoG-Trust**, a quality-aware evaluation workbench evaluated on the public **FoG-STAR** cohort ($n = 22$ participants with Parkinson's disease, `329,027` synchronized 60 Hz samples across 4 IMUs, `101` expert-annotated FoG episodes). Auditing the released CSV reveals that timestamps are encoded in seconds (1/60 s = 16.6667 ms) rather than milliseconds as stated in README text, and that all `177` natural `NaN` runs are multi-second macro-outages (`10.52 s` to `77.62 s`, `0.0% <= 100 ms`), with strong co-failure between `ankleL` and `back` ($\phi = 0.480$) while `wrist` drops nearly independently ($\phi = -0.041$). Under strict 22-subject Leave-One-Subject-Out (LOSO) cross-validation using unified model parameters (`configs/default.yaml`) across a fixed `10,599`-window test universe (`19` post-audit runs), we compare complete-case filtering (`Strategy A`), bounded short-gap recovery (`Strategy B`), calibrated 2D Trust Gating (`Strategy D`), and hierarchical sensor-subset fallback (`Strategy C` / `C+D`). Across this report, aggregate metrics summarize pooled test windows or recording hours, whereas Wilcoxon $p$-values strictly test **paired participant-level differences** ($n \le 22$ subjects, $n = 16$ with FoG; Table 5). On natural data, fixed `4-IMU Strategy D` raises pooled specificity (`0.9202` vs. `0.8809`; paired participant-level Wilcoxon $p = 0.0012$) and lowers pooled false alerts (`63.68` vs. `79.43` FA/hr; participant-level $p = 0.0311$) at `80.68%` pooled coverage (`F1 = 0.7074`, `PR-AUC = 0.6531`), while `HistGB` (`0.29 MB`) reduces single-window classifier inference to `1.89 ms` (`13.74 ms` 4-IMU end-to-end) and achieves `0.7200` F1 / `0.7255` PR-AUC (`107.66` FA/hr). Crucially, under **held-out empirical multi-node dropout replay**, fixed `4-IMU Strategy B` degrades to `0.4517` pooled F1 (`ECE = 0.1120`) and `4-IMU Strategy D` drops to `60.40%` pooled coverage (`29/101` sensor-loss misses), whereas `Hierarchical C+D` eliminates sensor-loss-attributed misses (`0/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected), recovering `80.09%` pooled coverage (participant-level $p = 0.0033$), `0.8020` pooled event recall (participant-level $p = 0.0033$), and `0.6590` pooled F1 (`111.60` FA/hr).

---

## 1. Table 1 — Empirical BLE Failure Audit of FoG-STAR

- **Dataset SHA-256:** `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`
- **Cohort & Recording Span:** `22` PD participants (`16` with FoG episodes, `6` with 0 FoG), `106` scripted trials (`1.523` hours at `60.0` Hz).
- **Episodes by Dominant Severity:** Akinesia `36`, Trembling `35`, Shuffling `30` (total `101`).
- **Natural Missingness Coupling:** Overall sample missingness `15.255%`; `17.69%` during FoG vs. `14.66%` during non-FoG (`40.68%` of `NaN` runs overlap active FoG).

| IMU Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) |
|---|---:|---:|---:|---:|
| `ankleL` | 3.111% | 3.111% | 3.111% | 3.111% |
| `ankleR` | 3.578% | 2.884% | 3.578% | 3.578% |
| `back` | 8.619% | 7.331% | 7.739% | 8.211% |
| `wrist` | 4.900% | 3.103% | 3.485% | 4.900% |

---

## 2. Full 22-Subject Post-Audit LOSO Benchmark Matrix (Fixed 10,599-Window Universe)

All models share identical outer 22-subject LOSO splits and unified hyperparameters (`configs/default.yaml`: RF `n_estimators=150, max_depth=14, inner_cv_splits=5`; HistGB `max_iter=60, max_depth=5, max_leaf_nodes=15, max_bins=64`). Window F1/PR-AUC/Brier/ECE report covered performance alongside explicit coverage %; event delays are strictly causal (`first overlapping trigger window_end_ms - gt_start_ms > 0 ms`).

### Table 2A — Clean / Natural FoG-STAR Baselines, Hierarchical Routing & Single-Position Ablations

| Run ID | Model | Sensors | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Raw -> Cal Brier | Raw -> Cal ECE | AURC | Det/101 (ModErr/SensLoss) | FA/hr | Causal Delay (ms) | NumPy / E2E Lat (ms) | Size (MB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---:|---|---:|---:|
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `A_obs` | 84.80 | 0.0000 | 0.2132 | 0.5000 | 0.2132 -> 0.2132 | 0.2132 -> 0.2132 | 0.2917 | 0/101 (78/23) | 0.00 | N/A | 0.42 / 10.62 | 0.01 | 1727.9 |
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `B_interp` | 100.00 | 0.0000 | 0.2204 | 0.5000 | 0.2204 -> 0.2204 | 0.2204 -> 0.2204 | 0.2916 | 0/101 (101/0) | 0.00 | N/A | 0.42 / 10.62 | 0.01 | 1727.9 |
| `stage1_dummy_all_4_imus` | `dummy` | `all_4_imus` | `D_trust` | 96.52 | 0.0000 | 0.2252 | 0.5000 | 0.2252 -> 0.2252 | 0.2252 -> 0.2252 | 0.2917 | 0/101 (96/5) | 0.00 | N/A | 0.42 / 10.62 | 0.01 | 1727.9 |
| `stage1_hist_gb_all_4_imus` | `hist_gb` | `all_4_imus` | `A_obs` | 84.80 | 0.6308 | 0.6661 | 0.8774 | 0.1096 -> 0.1094 | 0.0359 -> 0.0308 | 0.2241 | 72/101 (6/23) | 97.16 | 383.3 | 1.89 / 13.74 | 0.29 | 1727.6 |
| `stage1_hist_gb_all_4_imus` | `hist_gb` | `all_4_imus` | `B_interp` | 100.00 | 0.6373 | 0.6725 | 0.8798 | 0.1113 -> 0.1108 | 0.0323 -> 0.0280 | 0.1636 | 95/101 (6/0) | 108.32 | 383.3 | 1.89 / 13.74 | 0.29 | 1727.6 |
| `stage1_hist_gb_all_4_imus` | `hist_gb` | `all_4_imus` | `D_trust` | 72.81 | 0.7200 | 0.7255 | 0.9102 | 0.0950 -> 0.0945 | 0.0333 -> 0.0294 | 0.1683 | 87/101 (7/7) | 107.66 | 483.3 | 1.89 / 13.74 | 0.29 | 1727.6 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `A_obs` | 84.80 | 0.5575 | 0.3997 | 0.7893 | 0.1740 -> 0.1518 | 0.1396 -> 0.1025 | 0.3131 | 73/101 (5/23) | 106.35 | 383.3 | 0.88 / 10.19 | 0.03 | 1727.9 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `B_interp` | 100.00 | 0.5608 | 0.4154 | 0.7926 | 0.1781 -> 0.1519 | 0.1458 -> 0.0963 | 0.2937 | 95/101 (6/0) | 116.85 | 383.3 | 0.88 / 10.19 | 0.03 | 1727.9 |
| `stage1_logistic_regression_all_4_imus` | `logistic_regression` | `all_4_imus` | `D_trust` | 72.18 | 0.6030 | 0.4108 | 0.7958 | 0.1748 -> 0.1495 | 0.1397 -> 0.1132 | 0.3062 | 77/101 (9/15) | 164.12 | 483.3 | 0.88 / 10.19 | 0.03 | 1727.9 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `A_obs` | 84.80 | 0.6400 | 0.6145 | 0.8696 | 0.1097 -> 0.1130 | 0.0286 -> 0.0236 | 0.2008 | 67/101 (11/23) | 66.96 | 483.3 | 12.00 / 22.19 | 5.50 | 1727.9 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `B_interp` | 100.00 | 0.6424 | 0.6287 | 0.8570 | 0.1140 -> 0.1168 | 0.0298 -> 0.0224 | 0.0852 | 88/101 (13/0) | 79.43 | 483.3 | 12.00 / 22.19 | 5.50 | 1727.9 |
| `stage1_random_forest_all_4_imus` | `random_forest` | `all_4_imus` | `D_trust` | 80.68 | 0.7074 | 0.6531 | 0.8835 | 0.0975 -> 0.1000 | 0.0373 -> 0.0258 | 0.0903 | 78/101 (20/3) | 63.68 | 783.3 | 12.00 / 22.19 | 5.50 | 1727.9 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `A_obs` | 96.93 | 0.5430 | 0.4471 | 0.7620 | 0.1463 -> 0.1470 | 0.0609 -> 0.0340 | 0.3014 | 89/101 (6/6) | 141.80 | 483.3 | 20.29 / 29.02 | 6.91 | 1806.3 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `B_interp` | 96.94 | 0.5429 | 0.4470 | 0.7620 | 0.1463 -> 0.1470 | 0.0609 -> 0.0340 | 0.2318 | 89/101 (6/6) | 141.80 | 483.3 | 20.29 / 29.02 | 6.91 | 1806.3 |
| `stage2_ablation_ankleL_rf` | `random_forest` | `ankleL_only` | `D_trust` | 78.08 | 0.6045 | 0.4743 | 0.7933 | 0.1337 -> 0.1357 | 0.0607 -> 0.0561 | 0.1998 | 80/101 (15/6) | 141.14 | 783.3 | 20.29 / 29.02 | 6.91 | 1806.3 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `A_obs` | 96.45 | 0.6830 | 0.6659 | 0.8856 | 0.1075 -> 0.1091 | 0.0236 -> 0.0258 | 0.1836 | 91/101 (10/0) | 110.95 | 483.3 | 13.98 / 19.80 | 6.86 | 1821.9 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `B_interp` | 97.14 | 0.6830 | 0.6658 | 0.8863 | 0.1068 -> 0.1084 | 0.0240 -> 0.0261 | 0.1326 | 91/101 (10/0) | 110.95 | 483.3 | 13.98 / 19.80 | 6.86 | 1821.9 |
| `stage2_ablation_ankleR_rf` | `random_forest` | `ankleR_only` | `D_trust` | 77.21 | 0.7597 | 0.7007 | 0.9089 | 0.0900 -> 0.0927 | 0.0215 -> 0.0280 | 0.1392 | 83/101 (18/0) | 105.04 | 783.3 | 13.98 / 19.80 | 6.86 | 1821.9 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `A_obs` | 91.44 | 0.5517 | 0.4195 | 0.7840 | 0.1339 -> 0.1444 | 0.0313 -> 0.0493 | 0.2880 | 76/101 (7/18) | 108.98 | 408.3 | 12.95 / 18.56 | 7.13 | 1821.9 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `B_interp` | 92.72 | 0.5567 | 0.4347 | 0.7842 | 0.1385 -> 0.1485 | 0.0334 -> 0.0522 | 0.2425 | 79/101 (7/15) | 108.98 | 383.3 | 12.95 / 18.56 | 7.13 | 1821.9 |
| `stage2_ablation_back_rf` | `random_forest` | `back_only` | `D_trust` | 72.76 | 0.6093 | 0.4408 | 0.8157 | 0.1245 -> 0.1359 | 0.0358 -> 0.0686 | 0.1676 | 72/101 (11/18) | 135.24 | 483.3 | 12.95 / 18.56 | 7.13 | 1821.9 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `A_obs` | 95.07 | 0.5072 | 0.4309 | 0.7771 | 0.1311 -> 0.1466 | 0.0173 -> 0.0436 | 0.3197 | 81/101 (14/6) | 131.95 | 383.3 | 12.30 / 18.25 | 8.73 | 1821.9 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `B_interp` | 96.88 | 0.5179 | 0.4354 | 0.7754 | 0.1342 -> 0.1497 | 0.0191 -> 0.0466 | 0.2638 | 84/101 (14/3) | 131.95 | 383.3 | 12.30 / 18.25 | 8.73 | 1821.9 |
| `stage2_ablation_wrist_rf` | `random_forest` | `wrist_only` | `D_trust` | 78.22 | 0.5559 | 0.4561 | 0.8010 | 0.1269 -> 0.1456 | 0.0213 -> 0.0565 | 0.2255 | 77/101 (18/6) | 145.74 | 383.3 | 12.30 / 18.25 | 8.73 | 1821.9 |
| `stage2_hierarchical_routing_rf` | `random_forest` | `hierarchical_4_imu_tiers` | `C_hier` | 100.00 | 0.6347 | 0.6277 | 0.8648 | 0.1162 -> 0.1149 | 0.0406 -> 0.0266 | 0.1092 | 87/101 (14/0) | 102.41 | 433.3 | 10.76 / 22.84 | 43.68 | 1775.6 |
| `stage2_hierarchical_routing_rf` | `random_forest` | `hierarchical_4_imu_tiers` | `C+D_gate` | 78.43 | 0.7249 | 0.6733 | 0.9020 | 0.0975 -> 0.0955 | 0.0443 -> 0.0258 | 0.1092 | 81/101 (20/0) | 93.22 | 783.3 | 10.76 / 22.84 | 43.68 | 1775.6 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `A_obs` | 96.93 | 0.6068 | 0.5916 | 0.8310 | 0.1282 -> 0.1282 | 0.0563 -> 0.0343 | 0.2430 | 90/101 (5/6) | 128.67 | 783.3 | 10.53 / 13.81 | 8.31 | 1783.1 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `B_interp` | 96.94 | 0.6068 | 0.5916 | 0.8310 | 0.1281 -> 0.1282 | 0.0563 -> 0.0343 | 0.1415 | 90/101 (5/6) | 128.67 | 783.3 | 10.53 / 13.81 | 8.31 | 1783.1 |
| `stage2_ref_ankleL_gyro_rf` | `random_forest` | `reference_ankleL_gyro` | `D_trust` | 77.87 | 0.6706 | 0.6303 | 0.8565 | 0.1108 -> 0.1109 | 0.0529 -> 0.0441 | 0.1332 | 83/101 (12/6) | 145.74 | 1083.3 | 10.53 / 13.81 | 8.31 | 1783.1 |

### Table 2B — Held-Out-Only Synthetic BLE Burst Stress Tests & Fold-Isolated Empirical Replay

Synthetic Markov bursts (`20%` target rate, `80%` `ankleL`–`back` co-drop) and empirical dropout replay are injected **strictly into held-out `test_idx`** (`0.0` delta across all 22 `fold_thresholds.csv` vs. clean RF); empirical replay pools exclude the held-out participant (`subjectID != held_out_subject`).

| Run ID | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Raw -> Cal Brier | Raw -> Cal ECE | AURC | Det/101 (ModErr/SensLoss) | FA/hr | Causal Delay (ms) |
|---|---|---:|---:|---:|---:|---|---|---:|---|---:|---:|
| `stage2_hierarchical_synthetic_empirical_replay` | `C_hier` | 97.86 | 0.5941 | 0.5570 | 0.8267 | 0.1313 -> 0.1317 | 0.0290 -> 0.0248 | 0.1624 | 87/101 (14/0) | 116.85 | 483.3 |
| `stage2_hierarchical_synthetic_empirical_replay` | `C+D_gate` | 80.09 | 0.6590 | 0.5979 | 0.8621 | 0.1223 -> 0.1217 | 0.0382 -> 0.0345 | 0.1624 | 81/101 (20/0) | 111.60 | 683.3 |
| `stage2_hierarchical_synthetic_markov_500ms` | `C_hier` | 94.25 | 0.5959 | 0.5729 | 0.8313 | 0.1241 -> 0.1262 | 0.0270 -> 0.0269 | 0.1632 | 93/101 (7/1) | 170.03 | 683.3 |
| `stage2_hierarchical_synthetic_markov_500ms` | `C+D_gate` | 76.56 | 0.6579 | 0.6012 | 0.8546 | 0.1101 -> 0.1118 | 0.0307 -> 0.0295 | 0.1647 | 87/101 (11/3) | 176.59 | 1083.3 |
| `stage2_synthetic_empirical_replay` | `A_obs` | 9.43 | 0.7109 | 0.7434 | 0.9079 | 0.0900 -> 0.1007 | 0.0889 -> 0.0667 | 0.2078 | 12/101 (1/88) | 8.53 | 383.3 |
| `stage2_synthetic_empirical_replay` | `B_interp` | 97.86 | 0.4517 | 0.4538 | 0.6737 | 0.1600 -> 0.1645 | 0.1026 -> 0.1120 | 0.1704 | 64/101 (37/0) | 96.50 | 383.3 |
| `stage2_synthetic_empirical_replay` | `D_trust` | 60.40 | 0.5987 | 0.5510 | 0.7807 | 0.1279 -> 0.1318 | 0.0545 -> 0.0483 | 0.1649 | 43/101 (29/29) | 68.27 | 383.3 |
| `stage2_synthetic_markov_1000ms` | `A_obs` | 4.50 | 0.5848 | 0.5339 | 0.8558 | 0.0914 -> 0.0998 | 0.0414 -> 0.0518 | 0.1723 | 19/101 (0/82) | 17.72 | 5166.7 |
| `stage2_synthetic_markov_1000ms` | `B_interp` | 95.74 | 0.5982 | 0.5691 | 0.8116 | 0.1251 -> 0.1302 | 0.0386 -> 0.0376 | 0.1120 | 89/101 (9/3) | 116.85 | 483.3 |
| `stage2_synthetic_markov_1000ms` | `D_trust` | 62.44 | 0.6828 | 0.6112 | 0.8489 | 0.1119 -> 0.1156 | 0.0386 -> 0.0326 | 0.1342 | 68/101 (11/22) | 67.62 | 841.6 |
| `stage2_synthetic_markov_100ms` | `A_obs` | 0.00 | N/A | N/A | N/A | N/A | N/A | 0.1614* | 0/101 (0/101) | 0.00 | N/A |
| `stage2_synthetic_markov_100ms` | `B_interp` | 98.02 | 0.6391 | 0.6188 | 0.8437 | 0.1186 -> 0.1208 | 0.0346 -> 0.0341 | 0.0871 | 89/101 (12/0) | 84.69 | 483.3 |
| `stage2_synthetic_markov_100ms` | `D_trust` | 73.29 | 0.7043 | 0.6456 | 0.8698 | 0.1022 -> 0.1042 | 0.0410 -> 0.0374 | 0.1007 | 69/101 (18/14) | 63.02 | 783.3 |
| `stage2_synthetic_markov_250ms` | `A_obs` | 0.01 | N/A | N/A | N/A | 0.4759 -> 0.3489 | 0.6898 -> 0.5907 | 0.1733 | 1/101 (0/100) | 0.00 | 38683.3 |
| `stage2_synthetic_markov_250ms` | `B_interp` | 93.68 | 0.6312 | 0.6158 | 0.8384 | 0.1204 -> 0.1232 | 0.0373 -> 0.0394 | 0.0941 | 89/101 (12/0) | 97.16 | 483.3 |
| `stage2_synthetic_markov_250ms` | `D_trust` | 67.79 | 0.7040 | 0.6428 | 0.8668 | 0.1044 -> 0.1069 | 0.0408 -> 0.0424 | 0.1182 | 70/101 (15/16) | 63.02 | 691.6 |
| `stage2_synthetic_markov_500ms` | `A_obs` | 0.51 | 0.6000 | 0.5979 | 0.7487 | 0.1678 -> 0.1713 | 0.1353 -> 0.1555 | 0.1805 | 6/101 (0/95) | 2.63 | 5525.0 |
| `stage2_synthetic_markov_500ms` | `B_interp` | 94.43 | 0.6175 | 0.5839 | 0.8249 | 0.1233 -> 0.1272 | 0.0367 -> 0.0434 | 0.1047 | 90/101 (11/0) | 107.01 | 483.3 |
| `stage2_synthetic_markov_500ms` | `D_trust` | 64.35 | 0.6928 | 0.6083 | 0.8558 | 0.1057 -> 0.1091 | 0.0386 -> 0.0444 | 0.1313 | 69/101 (14/18) | 72.21 | 983.3 |

*Note on Table 2B:* True post-corruption test missingness measured from `window_predictions.csv` is `26.44%–26.76%` (`Markov 100–1000 ms`) and `32.59%` (`Empirical Replay`); do not use the stale `0.0` `run_metadata` helper field flagged in `POST_AUDIT_VERIFICATION_REPORT.md` Section 5.1. `*AURC = 0.1614` on `Markov 100ms Strategy A` reflects the counterfactual `10%–100%` unmasked sweep whereas Strategy A's fixed operating coverage is `0.00%` (`0/101` episodes).

---

## 3. Table 3 — Episode Failure Attribution by FoG Severity

| Pipeline | Strategy | Severity | GT Episodes | Detected | Missed (Model Error) | Uncertain (Sensor Loss) | Event Recall |
|---|---|---|---:|---:|---:|---:|---:|
| Stage 1 RF (Natural) | `A_obs` | Akinesia | 36 | 31 | 0 | 5 | 0.861 |
| Stage 1 RF (Natural) | `A_obs` | Shuffling | 30 | 10 | 7 | 13 | 0.333 |
| Stage 1 RF (Natural) | `A_obs` | Trembling | 35 | 26 | 4 | 5 | 0.743 |
| Stage 1 RF (Natural) | `B_interp` | Akinesia | 36 | 35 | 1 | 0 | 0.972 |
| Stage 1 RF (Natural) | `B_interp` | Shuffling | 30 | 22 | 8 | 0 | 0.733 |
| Stage 1 RF (Natural) | `B_interp` | Trembling | 35 | 31 | 4 | 0 | 0.886 |
| Stage 1 RF (Natural) | `D_trust` | Akinesia | 36 | 35 | 1 | 0 | 0.972 |
| Stage 1 RF (Natural) | `D_trust` | Shuffling | 30 | 16 | 11 | 3 | 0.533 |
| Stage 1 RF (Natural) | `D_trust` | Trembling | 35 | 27 | 8 | 0 | 0.771 |
| Stage 1 HistGB (Natural) | `A_obs` | Akinesia | 36 | 31 | 0 | 5 | 0.861 |
| Stage 1 HistGB (Natural) | `A_obs` | Shuffling | 30 | 14 | 3 | 13 | 0.467 |
| Stage 1 HistGB (Natural) | `A_obs` | Trembling | 35 | 27 | 3 | 5 | 0.771 |
| Stage 1 HistGB (Natural) | `B_interp` | Akinesia | 36 | 36 | 0 | 0 | 1.000 |
| Stage 1 HistGB (Natural) | `B_interp` | Shuffling | 30 | 27 | 3 | 0 | 0.900 |
| Stage 1 HistGB (Natural) | `B_interp` | Trembling | 35 | 32 | 3 | 0 | 0.914 |
| Stage 1 HistGB (Natural) | `D_trust` | Akinesia | 36 | 36 | 0 | 0 | 1.000 |
| Stage 1 HistGB (Natural) | `D_trust` | Shuffling | 30 | 19 | 4 | 7 | 0.633 |
| Stage 1 HistGB (Natural) | `D_trust` | Trembling | 35 | 32 | 3 | 0 | 0.914 |
| Hierarchical RF (Natural) | `C_hier` | Akinesia | 36 | 36 | 0 | 0 | 1.000 |
| Hierarchical RF (Natural) | `C_hier` | Shuffling | 30 | 19 | 11 | 0 | 0.633 |
| Hierarchical RF (Natural) | `C_hier` | Trembling | 35 | 32 | 3 | 0 | 0.914 |
| Hierarchical RF (Natural) | `C+D_gate` | Akinesia | 36 | 36 | 0 | 0 | 1.000 |
| Hierarchical RF (Natural) | `C+D_gate` | Shuffling | 30 | 16 | 14 | 0 | 0.533 |
| Hierarchical RF (Natural) | `C+D_gate` | Trembling | 35 | 29 | 6 | 0 | 0.829 |
| Hierarchical RF (Emp Replay) | `C_hier` | Akinesia | 36 | 33 | 3 | 0 | 0.917 |
| Hierarchical RF (Emp Replay) | `C_hier` | Shuffling | 30 | 21 | 9 | 0 | 0.700 |
| Hierarchical RF (Emp Replay) | `C_hier` | Trembling | 35 | 33 | 2 | 0 | 0.943 |
| Hierarchical RF (Emp Replay) | `C+D_gate` | Akinesia | 36 | 31 | 5 | 0 | 0.861 |
| Hierarchical RF (Emp Replay) | `C+D_gate` | Shuffling | 30 | 20 | 10 | 0 | 0.667 |
| Hierarchical RF (Emp Replay) | `C+D_gate` | Trembling | 35 | 30 | 5 | 0 | 0.857 |

---

## 4. EXP-R3 Sensitivity Sweeps, Activity FP Anatomy, & Exploratory Clinical Correlations

### Table 4A — Window Labeling (`fog_fraction_threshold`) Sensitivity (`all_4_imus` RF)

| `fog_fraction_threshold` | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Cal Brier | Cal ECE | EvRec | FA/hr |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | `A_obs` | 84.80 | 0.6135 | 0.6390 | 0.8576 | 0.1169 | 0.0327 | 0.6436 | 71.56 |
| 0.10 | `B_interp` | 100.00 | 0.6143 | 0.6483 | 0.8473 | 0.1217 | 0.0417 | 0.8515 | 83.37 |
| 0.10 | `D_trust` | 78.12 | 0.6904 | 0.6917 | 0.8860 | 0.1061 | 0.0282 | 0.7723 | 68.93 |
| 0.25 | `A_obs` | 84.80 | 0.6400 | 0.6145 | 0.8696 | 0.1130 | 0.0236 | 0.6634 | 66.96 |
| 0.25 | `B_interp` | 100.00 | 0.6424 | 0.6287 | 0.8570 | 0.1168 | 0.0224 | 0.8713 | 79.43 |
| 0.25 | `D_trust` | 80.68 | 0.7074 | 0.6531 | 0.8835 | 0.1000 | 0.0258 | 0.7723 | 63.68 |
| 0.50 | `A_obs` | 84.80 | 0.6506 | 0.6624 | 0.8980 | 0.0967 | 0.0162 | 0.6634 | 70.24 |
| 0.50 | `B_interp` | 100.00 | 0.6472 | 0.6605 | 0.8873 | 0.1014 | 0.0181 | 0.8614 | 82.06 |
| 0.50 | `D_trust` | 79.33 | 0.7206 | 0.7098 | 0.9229 | 0.0816 | 0.0124 | 0.7327 | 66.30 |

### Table 4B — Event Persistence (`min_consecutive_fog_windows`) & Overlap Sensitivity (RF Natural)

| Strategy | `overlap_threshold` | `min_consecutive_fog_windows` | EvRec | EvPrec | False Episodes | FA/hr | Causal Delay (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_obs` | 0.1 | 1 | 0.6634 | 0.4742 | 102 | 66.96 | 483.3 |
| `A_obs` | 0.1 | 2 | 0.6634 | 0.5247 | 77 | 50.55 | 866.7 |
| `A_obs` | 0.3 | 1 | 0.6634 | 0.4742 | 102 | 66.96 | 483.3 |
| `A_obs` | 0.3 | 2 | 0.6634 | 0.5247 | 77 | 50.55 | 866.7 |
| `B_interp` | 0.1 | 1 | 0.8713 | 0.4829 | 121 | 79.43 | 483.3 |
| `B_interp` | 0.1 | 2 | 0.8614 | 0.5417 | 88 | 57.77 | 883.3 |
| `B_interp` | 0.3 | 1 | 0.8713 | 0.4829 | 121 | 79.43 | 483.3 |
| `B_interp` | 0.3 | 2 | 0.8614 | 0.5417 | 88 | 57.77 | 883.3 |
| `D_trust` | 0.1 | 1 | 0.7723 | 0.5467 | 97 | 63.68 | 783.3 |
| `D_trust` | 0.1 | 2 | 0.7228 | 0.6080 | 69 | 45.30 | 983.3 |
| `D_trust` | 0.3 | 1 | 0.7723 | 0.5467 | 97 | 63.68 | 783.3 |
| `D_trust` | 0.3 | 2 | 0.7228 | 0.6080 | 69 | 45.30 | 983.3 |

### Table 4C — Activity-Specific False Positive Breakdown (`all_4_imus` RF)

| Activity | Strategy B Neg Cov Win | Strategy B Win FP Rate | Strategy B False Ev | Strategy D Neg Cov Win | Strategy D Win FP Rate | Strategy D False Ev |
|---|---:|---:|---:|---:|---:|---:|
| Activity_0 | 159 | 0.1509 | 3 | 103 | 0.1456 | 4 |
| Walking | 3,980 | 0.0568 | 25 | 3,433 | 0.0288 | 21 |
| Sit | 568 | 0.0704 | 14 | 481 | 0.0291 | 7 |
| Stand | 1,360 | 0.1978 | 35 | 1,117 | 0.1558 | 37 |
| Sit-to-Stand | 315 | 0.1841 | 8 | 228 | 0.1316 | 6 |
| Stand-to-Sit | 237 | 0.1266 | 3 | 184 | 0.0543 | 1 |
| Turn Right | 684 | 0.2105 | 15 | 513 | 0.1637 | 10 |
| Turn Left | 960 | 0.2010 | 18 | 704 | 0.1619 | 11 |

### Table 4D — Post-Hoc Exploratory Clinical Correlations (RF Strategy D, Uncorrected for Multiple Testing)

| Clinical Variable | `specificity` Spearman $\rho$ ($n$, $p$) | `f1` Spearman $\rho$ ($n$, $p$) | `event_recall` Spearman $\rho$ ($n$, $p$) | `coverage_percent` Spearman $\rho$ ($n$, $p$) |
|---|---|---|---|---|
| `updrs_iii` | -0.6645 ($n=22, p=0.0007$) | +0.3220 ($n=16, p=0.2238$) | +0.2777 ($n=16, p=0.2977$) | -0.3272 ($n=22, p=0.1372$) |
| `h_y` | -0.6436 ($n=21, p=0.0016$) | +0.6622 ($n=15, p=0.0072$) | +0.7156 ($n=15, p=0.0027$) | -0.4031 ($n=21, p=0.0700$) |
| `fes-i` | -0.3429 ($n=21, p=0.1281$) | +0.6869 ($n=15, p=0.0047$) | +0.4205 ($n=15, p=0.1185$) | -0.3301 ($n=21, p=0.1439$) |
| `fog_q` | -0.4637 ($n=22, p=0.0297$) | +0.3867 ($n=16, p=0.1390$) | +0.1972 ($n=16, p=0.4640$) | -0.1375 ($n=22, p=0.5417$) |
| `pdq8` | -0.4539 ($n=22, p=0.0338$) | +0.1143 ($n=16, p=0.6734$) | +0.2086 ($n=16, p=0.4381$) | -0.2567 ($n=22, p=0.2488$) |
| `moca` | +0.2749 ($n=21, p=0.2279$) | -0.4456 ($n=15, p=0.0959$) | -0.3267 ($n=15, p=0.2347$) | +0.2401 ($n=21, p=0.2946$) |
| `age` | -0.0774 ($n=22, p=0.7319$) | +0.3038 ($n=16, p=0.2527$) | +0.1073 ($n=16, p=0.6926$) | -0.0752 ($n=22, p=0.7393$) |
| `disease_duration` | +0.1170 ($n=21, p=0.6136$) | +0.0665 ($n=15, p=0.8139$) | +0.3164 ($n=15, p=0.2505$) | +0.2683 ($n=21, p=0.2396$) |

---

## 5. Table 5 — Subject-Level Statistical Comparisons (Paired Wilcoxon, Small $n \le 22$ Caution)

All Wilcoxon signed-rank $p$-values below test **paired participant-level LOSO fold differences** (`First − Second`, $n \le 22$ subjects, or $n = 16$ symptomatic subjects for FoG-dependent metrics), not differences between pooled cohort aggregates in Tables 2A/2B.

| Paired Comparison | Metric | Evaluable Subjects | Median Paired Difference (First − Second) | Wilcoxon $p$ |
|---|---|---:|---:|---:|
| RF 4-IMU Natural: Strategy D vs. B | `coverage_percent` | 22 | -16.7250 | < 0.0001 (5.96e-05) |
| RF 4-IMU Natural: Strategy D vs. B | `f1` | 16 | 0.0410 | 0.2719 |
| RF 4-IMU Natural: Strategy D vs. B | `pr_auc` | 16 | 0.0154 | 0.9399 |
| RF 4-IMU Natural: Strategy D vs. B | `specificity` | 22 | 0.0234 | 0.0012 |
| RF 4-IMU Natural: Strategy D vs. B | `event_recall` | 16 | 0.0000 | 0.0180 |
| RF 4-IMU Natural: Strategy D vs. B | `false_alerts_per_total_hour` | 22 | -32.1350 | 0.0311 |
| Natural: Hierarchical C+D vs. RF 4-IMU D | `coverage_percent` | 22 | -2.4350 | 0.5446 |
| Natural: Hierarchical C+D vs. RF 4-IMU D | `f1` | 16 | 0.0131 | 0.4265 |
| Natural: Hierarchical C+D vs. RF 4-IMU D | `pr_auc` | 16 | 0.0035 | 0.5966 |
| Natural: Hierarchical C+D vs. RF 4-IMU D | `specificity` | 22 | -0.0302 | 0.0206 |
| Natural: Hierarchical C+D vs. RF 4-IMU D | `false_alerts_per_total_hour` | 22 | 25.6050 | 0.0100 |
| Natural: Hierarchical C+D vs. Hierarchical C | `coverage_percent` | 22 | -18.7500 | < 0.0001 (4.77e-07) |
| Natural: Hierarchical C+D vs. Hierarchical C | `f1` | 16 | 0.0580 | 0.0268 |
| Natural: Hierarchical C+D vs. Hierarchical C | `specificity` | 22 | 0.0214 | 0.0496 |
| Empirical Replay: Hierarchical C+D vs. RF 4-IMU D | `coverage_percent` | 22 | 11.0400 | 0.0033 |
| Empirical Replay: Hierarchical C+D vs. RF 4-IMU D | `event_recall` | 16 | 0.2667 | 0.0033 |
| Empirical Replay: Hierarchical C+D vs. RF 4-IMU D | `false_alerts_per_total_hour` | 22 | 38.4750 | 0.0111 |
| Markov 500ms: Hierarchical C+D vs. RF 4-IMU D | `coverage_percent` | 22 | 12.7150 | 0.0002 |
| Markov 500ms: Hierarchical C+D vs. RF 4-IMU D | `event_recall` | 16 | 0.0000 | 0.0418 |
| Markov 500ms: Hierarchical C+D vs. RF 4-IMU D | `specificity` | 22 | -0.0499 | 0.0083 |
| Markov 500ms: Hierarchical C+D vs. RF 4-IMU D | `false_alerts_per_total_hour` | 22 | 91.5800 | < 0.0001 (3.34e-06) |
| Ablation Natural: `ankleR_only` D vs. 4-IMU D | `f1` | 16 | 0.0163 | 0.3942 |
| Ablation Natural: `ankleR_only` D vs. 4-IMU D | `pr_auc` | 16 | 0.0442 | 0.0507 |
| Ablation Natural: `ankleR_only` D vs. 4-IMU D | `false_alerts_per_total_hour` | 22 | 32.3750 | 0.0176 |
| Model Natural: `HistGB` D vs. `RF` D | `coverage_percent` | 22 | -4.8650 | 0.0103 |
| Model Natural: `HistGB` D vs. `RF` D | `specificity` | 22 | -0.0580 | 0.0055 |
| Model Natural: `HistGB` D vs. `RF` D | `false_alerts_per_total_hour` | 22 | 36.2350 | 0.0003 |

---

## 6. Table 6 — Top Held-Out Features (Unified-RF LOSO Permutation Importance on Balanced Accuracy)

| Rank | Feature | Mean Importance | Std Across Evaluable Folds | Evaluable Folds |
|---:|---|---:|---:|---:|
| 1 | `ankleR_gyro_z_rms` | 0.01548 | 0.02089 | 16 |
| 2 | `ankleR_gyro_z_energy` | 0.01205 | 0.01574 | 16 |
| 3 | `ankleL_gyro_z_rms` | 0.01137 | 0.01191 | 16 |
| 4 | `ankleL_gyro_z_median` | 0.01126 | 0.01544 | 16 |
| 5 | `ankleR_acc_freeze_index` | 0.01048 | 0.01430 | 16 |
| 6 | `ankleL_gyro_z_std` | 0.00984 | 0.01215 | 16 |
| 7 | `ankleL_gyro_z_energy` | 0.00982 | 0.01331 | 16 |
| 8 | `ankleR_gyro_z_std` | 0.00945 | 0.01427 | 16 |
| 9 | `ankleL_acc_freeze_index` | 0.00939 | 0.01199 | 16 |
| 10 | `ankleL_gyro_z_zcr` | 0.00858 | 0.01404 | 16 |
| 11 | `ankleR_gyro_z_range` | 0.00748 | 0.01311 | 16 |
| 12 | `ankleL_gyro_z_min` | 0.00717 | 0.01179 | 16 |

---

## 7. Verified Methodological Interpretations & Threats to Validity

1. **Where Hierarchical Routing (`C+D`) Actually Excels:** Under natural FoG-STAR recordings, fixed `4-IMU Strategy D` achieves higher pooled coverage (`80.68%` vs. `78.43%`; paired participant-level $p=0.5446$ n.s.) with fewer pooled false alerts (`63.68` vs. `93.22` FA/hr; participant-level $p=0.0100$). Hierarchical routing demonstrates its core architectural value under **severe multi-node empirical replay and burst failures**, eliminating sensor-loss-attributed misses (`0/101` vs. `29/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected on Empirical Replay), lifting pooled coverage (`80.09%` vs. `60.40%`; participant-level $p=0.0033$) and pooled event recall (`81/101` vs. `43/101`; participant-level $p=0.0033$), at the explicit cost of higher pooled reduced-node `FA/hr` (`111.60` vs. `68.27`; participant-level $p=0.0111$; Markov 500ms `176.59` vs. `72.21`; participant-level $p < 0.0001$, exact `3.34e-06`).
2. **Risk–Coverage (AURC) Mechanics:** Stage 1 AURC cleanly separates ranking policies (`A=0.2008`, `B=0.0852`, `D=0.0903` RF; identical to `5_Reliability_Results.py` to 4 decimals). Blending completeness score (`100.0` across `84.8%` of natural windows) 50/50 with calibrated confidence in `trust_2d` slightly dilutes pure confidence ranking (`0.0903` vs. `0.0852`) when RF already handles minor missingness well. In natural Hierarchical routing (`C` vs. `C+D`), `99.97%` (`10,596/10,599`) of routed windows have `tier_quality_score = 100.0`, producing equal rank order (`0.1092`), whereas Markov 500ms bursts (`42.61%` at `100.0`) separate them (`0.1632` vs. `0.1647`).
3. **Why Ambiguity Abstention Raises `FA/hr` on Noisy Models:** When noisy models (`LogReg`, `back_only`, `Hierarchical Markov 500ms`) produce prolonged false-positive episodes, abstaining borderline intermediate frames splits one long false event across `> 2,000 ms` gaps into disjoint false alerts (`259 -> 269` on Hierarchical Markov 500ms `C -> C+D`). Adding event persistence (`min_consecutive_fog_windows=2`) reduces RF Strategy D false alerts from `63.68` to `45.30` FA/hr while shifting median causal delay from `783.3 ms` to `983.3 ms` and event recall from `0.7723` to `0.7228`.
4. **Edge Compute Feasibility (`HistGB` vs. `<10 ms` End-to-End Target):** `HistGB` (`0.29 MB`) reduces single-window NumPy classifier inference to `1.889 ms` (`6.4x` faster and `18.8x` smaller than RF's `12.000 ms` / `5.50 MB`) with strong pooled accuracy (`F1=0.7200`, `PR-AUC=0.7255`, `87/101` events, higher `FA/hr=107.66`). However, **no 4-IMU pipeline satisfies `<10 ms` end-to-end latency** (`10.19–22.84 ms` on CPU) because 24-channel `extract_window_features` + `score_windows` takes `9.29–14.57 ms`. Sub-10 ms end-to-end execution with 3-channel single-sensor `HistGB` (where `ankleL_gyro` extraction takes `3.278 ms`) remains a plausible hypothesis requiring direct future benchmarking.
5. **Platt Calibration Nuances:** Grouped Platt sigmoid scaling markedly improves `LogisticRegression` Brier (`0.1781 -> 0.1519`, ECE `0.1458 -> 0.0963`) and modestly improves `HistGB` (`0.1113 -> 0.1108`, ECE `0.0323 -> 0.0280`), while slightly lowering RF ECE (`0.0298 -> 0.0224`) at slightly higher Brier (`0.1140 -> 0.1168`) because `balanced_subsample` RF is already near-calibrated.
6. **Cohort, `ankleR_only`, & Clinical Limitations:** `ankleR_only D` achieves the highest pooled window F1 (`0.7597`), yet paired participant-level comparison vs. `4-IMU D` is non-significant (`n=16` symptomatic subjects, median paired diff `+0.0163`, participant-level $p=0.3942$) while raising pooled `FA/hr` (`105.04` vs. `63.68`; participant-level $p=0.0176$). All clinical Spearman correlations (`n=15–22`) are post-hoc exploratory findings without multiplicity correction; `6` of `22` participants lack FoG episodes; and 22-subject LOSO is distinct from the original FoG-STAR 11/5/6 protocol.

---

## 8. References (Verified Project Sources Only)

1. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Tebaldi, M., Sigcha, L., Zolfaghari, S., Rinaldi, D., Fazzina, G., Balestro, G., Picelli, A., Pravadelli, G., Olmo, G., Tamburin, S., Lopiano, L., & Artusi, C. A. (2026). A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease. *Scientific Data*, 13, 305. DOI: `10.1038/s41597-026-06645-1`. Dataset: Zenodo record `17838806` (DOI: `10.5281/zenodo.17838806`). Reference code: `https://github.com/CristianTuretta/FoG-STAR`. `[VERIFY FULL TEXT: check paper <100 ms gap stats & 11/5/6 split details]`.
2. Borzì, L., Demrozi, F., Bacchin, R. A., Turetta, C., Sigcha, L., et al. (2025). Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model. *Journal of Parkinson's Disease*, 15(1), 163–181. `[VERIFY DOI & FULL TEXT: cited via FoG-STAR README.txt]`.
3. Demrozi, F., Turetta, C., Kindt, P. H., Chiarani, F., Bacchin, R. A., Valè, N., Pascucci, F., Cesari, P., Smania, N., Tamburin, S., & Pravadelli, G. (2023). A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications. *IEEE Transactions on Emerging Topics in Computing*, 11(4), 839–850. DOI: `10.1109/TETC.2023.3274189`.
4. Bächlin, M., Plotnik, M., Roggen, D., Maidan, I., Hausdorff, J. M., Giladi, N., & Tröster, G. (2010). Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom. *IEEE Transactions on Information Technology in Biomedicine*, 14(2), 436–446. DOI: `10.1109/TITB.2009.2036165`.
5. Soumma, S. B., Alam, S. M. R., Rahman, R., Mahi, U. N., Mamun, A., Mostafavi, S. M., & Ghasemzadeh, H. (2025). Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors. *47th Annual International Conference of the IEEE EMBS*. PMID: `41336735`; `arXiv:2411.11764`. `[VERIFY FULL TEXT: check exact datasets and dropout protocol]`.
6. Cheng, Q., et al. (2026). Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study. *Scientific Reports*. DOI: `10.1038/s41598-026-81436-7`. `[VERIFY FULL TEXT: check full author list, calibration metrics, & datasets]`.
7. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS 2017)*. `arXiv:1705.08500`. `[VERIFY PUBLISHER PAGES / DOI]`.
8. Platt, J. C. (1999/2000). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin Classifiers*, MIT Press. `[VERIFY ISBN / PAGE RANGE / DOI]`.
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70 (`https://proceedings.mlr.press/v70/guo17a.html`). `[VERIFY PAGE RANGE]`.
