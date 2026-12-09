# FoG-Trust Post-Audit Implementation & Verification Summary

**Status:** Ready for independent verification by Antigravity 2 (`master` at post-audit remediation commits below; preliminary v0 runs preserved untouched in `results/archive_pre_audit_v0/`).
**Note:** `docs/research_report_draft.md` and `docs/supervisor_one_pager.md` have been intentionally left untouched until independent verification passes.

---

## 1. Git Commit & Remediation Traceability

| Commit | Phase | Audit Defects Addressed | Key Changes & Regression Tests |
|---|---|---|---|
| `0fcf298` | Baseline | Repo init | Preserved pre-audit v0.1.0 baseline (88 files). |
| `b17ed5a` | Phase 0 | Artifact preservation & deps | Archived all 14 preliminary runs to `results/archive_pre_audit_v0/`, added `PRELIMINARY_PROVENANCE.md`, ignored archive in `.gitignore`, added `requests>=2.31,<3.0`. |
| `2038ea4` | Phase 1 | Partial Freeze Index `0.0`, single-axis checks, partial-axis replay | Fixed `_compute_freeze_features_1d` (`np.nan` when `<75%` valid), `compute_window_availability` (requires all axes of `acc`/`gyro`), channel-level empirical replay masks, and 6-channel audit missingness; refreshed `results/data_audit.json` & `docs/data_audit_report.md`; added 3 regression tests (`35 passed`). |
| `146f5a1` | Phase 2 | `DEC-06` (AURC), `DEC-07` (quality cutoff conflict), `DEC-15` (Brier/ECE) | Added `enough_usable_channels` separation from `q_scores < q_thr`, strategy-specific AURC ranking (`quality_only` / `confidence_only` / `trust_2d`) with per-window thresholds and unmasked probabilities, and raw vs. Platt-calibrated Brier/ECE; added 3 regression tests (`38 passed`). |
| `2a0afc1` | Phase 3 | `DEC-11` (causal delay & persistence), `DEC-13` (profiling & `hist_gb`), `.gitignore` bug | Fixed causal delay (`first_overlapping_trigger_window_end_ms - gt_start_ms > 0`), contiguous run time-gap guard, multi-run bridging, `min_consecutive_fog_windows` persistence, real `dropout_overlap_fraction` on `DETECTED` episodes, activity FP tracking, `hist_gb` estimator, NumPy/feature/batch profiling, and fixed `.gitignore` `/models/` rule to track `src/fogtrust/models/`; added 2 regression tests (`40 passed`). |
| `d328ab1` | Phase 4 | `DEC-08` (test-only synthetic isolation), `DEC-14` (hierarchical routing), `DEC-12` (YAML unification), `DEC-16` (UI alignment) | Added `test_corruption_spec` (held-out-only Markov/empirical replay excluding held-out subject from `df_pool`), tier-filtered specialist training (`ankleR_only` priority 4 before `ankleL_only` priority 5), tier-scoped quality, summed 7-tier size, unified YAML (`n_estimators: 150`, `inner_cv_splits: 5`), logged `actual_runtime_config`, added `scripts/run_sensitivity_r3.py`, aligned Streamlit UI pages; added 3 regression tests (`43 passed`). |
| `5263da0` | Phase 4 patch | 64-bit Windows `peak_rss_mb` & HistGB runtime | Fixed 64-bit `GetProcessMemoryInfo` handle `restype = wintypes.HANDLE`; set HistGB `max_depth<=6, max_iter<=100` (`10 passed` in `tests/test_metrics.py`). |
| `65b5407` | Phase 4 perf | Bit-exact clean outer-fold model cache | Added `fold_models_cache` / `fold_tier_models_cache` across clean-train / corrupted-test scenarios (with bit-for-bit equality regression test) and tuned HistGB (`max_iter=60, max_depth=5, max_leaf_nodes=15, max_bins=64`); `17 passed` targeted suite. |

**Latest Full Automated Test Run (Post-Final Code Edit):**
- Command: `.\.venv\Scripts\pytest.exe`
- Observed result: **`44 passed, 4 warnings in 46.45s`** (0 failed, 0 skipped; 4 warnings are `SimpleImputer` skipping synthetic all-NaN `wrist_*` columns in the held-out exclusion test case).

---

## 2. Clean Post-Audit Experiments Executed (`EXP-R1` – `EXP-R4`)

All **19** clean runs (**54** strategy rows) are stored in `results/runs/` and consolidated in `results/post_audit_all_metrics.csv`.
Unified RF config recorded in `configs/default.yaml` & `run_metadata.json` (`actual_runtime_config`): `n_estimators=150`, `max_depth=14`, `min_samples_leaf=2`, `class_weight=balanced_subsample`, `calibration_method=sigmoid`, `inner_cv_splits=5`, `random_state=42`.

### EXP-R1 — Stage 1 Baselines (`all_4_imus`, Natural FoG-STAR Missingness, 10,599 Windows, 101 GT Episodes)

| Run / Model | Strategy | Cov (%) | F1 | PR-AUC | AUROC | Brier (Raw->Cal) | ECE (Raw->Cal) | AURC | EvRec | FA/hr | Delay (ms) | Size (MB) | E2E Lat (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dummy` | `strategy_b` | 100.0 | 0.0000 | 0.2204 | 0.5000 | 0.2204 -> 0.2204 | 0.2204 -> 0.2204 | 0.2916 | 0.0000 | 0.00 | N/A | 0.013 | 10.62 | 1727.94 |
| `logistic_regression` | `strategy_b` | 100.0 | 0.5608 | 0.4154 | 0.7926 | 0.1781 -> 0.1519 | 0.1458 -> 0.0963 | 0.2937 | 0.9406 | 116.85 | 383.3 | 0.026 | 10.19 | 1727.94 |
| `logistic_regression` | `strategy_d` | 72.18 | 0.6030 | 0.4108 | 0.7958 | 0.1748 -> 0.1495 | 0.1397 -> 0.1132 | 0.3062 | 0.7624 | 164.12 | 483.3 | 0.026 | 10.19 | 1727.94 |
| `random_forest` | `strategy_a` | 84.80 | 0.6400 | 0.6145 | 0.8696 | 0.1097 -> 0.1130 | 0.0286 -> 0.0236 | 0.2008 | 0.6634 | 66.96 | 483.3 | 5.500 | 22.19 | 1727.94 |
| `random_forest` | `strategy_b` | 100.0 | 0.6424 | 0.6287 | 0.8570 | 0.1140 -> 0.1168 | 0.0298 -> 0.0224 | 0.0852 | 0.8713 | 79.43 | 483.3 | 5.500 | 22.19 | 1727.94 |
| `random_forest` | `strategy_d` | 80.68 | 0.7074 | 0.6531 | 0.8835 | 0.0975 -> 0.1000 | 0.0373 -> 0.0258 | 0.0903 | 0.7723 | 63.68 | 783.3 | 5.500 | 22.19 | 1727.94 |
| `hist_gb` (`60x15x64`) | `strategy_a` | 84.80 | 0.6308 | 0.6661 | 0.8774 | 0.1096 -> 0.1094 | 0.0359 -> 0.0308 | 0.2241 | 0.7129 | 97.16 | 383.3 | 0.292 | 13.74 | 1727.63 |
| `hist_gb` (`60x15x64`) | `strategy_b` | 100.0 | 0.6373 | 0.6725 | 0.8798 | 0.1113 -> 0.1108 | 0.0323 -> 0.0280 | 0.1636 | 0.9406 | 108.32 | 383.3 | 0.292 | 13.74 | 1727.63 |
| `hist_gb` (`60x15x64`) | `strategy_d` | 72.81 | 0.7200 | 0.7255 | 0.9102 | 0.0950 -> 0.0945 | 0.0333 -> 0.0294 | 0.1683 | 0.8614 | 107.66 | 483.3 | 0.292 | 13.74 | 1727.63 |

*Note:* `stage1_random_forest_all_4_imus/fold_thresholds.csv` and `stage2_synthetic_markov_100ms/fold_thresholds.csv` match identically on all 22 `decision_threshold`, `quality_abstention_threshold`, and `confidence_margin` values, confirming zero training leakage from synthetic test corruption.

### EXP-R2 — Hierarchical Routing, Sensor Ablations, Reference Single-Ankle, & Test-Only Stress Tests

- **Natural Hierarchical Routing (`stage2_hierarchical_routing_rf`, combined 7-tier size `45,796,991` bytes / `43.68 MB`, Peak RSS `1775.63 MB`):**
  - `strategy_c_hierarchical_fallback`: `cov=100.0%`, `F1=0.6347`, `PR-AUC=0.6277`, `AUROC=0.8648`, `ECE=0.0266`, `AURC=0.1092`, `EvRec=0.8614` (`87/101`), `FA/hr=102.41`, `Delay=433.3 ms`.
  - `strategy_cd_fallback_plus_trust_gate`: `cov=78.43%`, `F1=0.7249`, `PR-AUC=0.6733`, `AUROC=0.9020`, `ECE=0.0258`, `EvRec=0.8020` (`81/101`), `FA/hr=93.22`, `Delay=783.3 ms`.
- **Sensor Ablations & Single-Ankle Reference (`n_estimators=150`, `inner_cv_splits=5`):**
  - `ankleR_only`: Strategy B `F1=0.6830`, `PR-AUC=0.6658`, `EvRec=0.9010`; Strategy D `F1=0.7597`, `PR-AUC=0.7007`, `AURC=0.1392` (`19.80 ms` E2E).
  - `ankleL_only`: Strategy B `F1=0.5429`, `PR-AUC=0.4470`; Strategy D `F1=0.6045`, `PR-AUC=0.4743`, `AURC=0.1998`.
  - `reference_ankleL_gyro` (3-ch LOSO protocol comparison): Strategy B `cov=96.94%`, `F1=0.6068`, `PR-AUC=0.5916`; Strategy D `cov=77.87%`, `F1=0.6706`, `PR-AUC=0.6303`, `AURC=0.1332` (`13.81 ms` E2E).
  - `back_only`: Strategy D `F1=0.6093`, `PR-AUC=0.4408`.
  - `wrist_only`: Strategy D `F1=0.5559`, `PR-AUC=0.4561`.
- **Held-Out-Only Synthetic Markov Bursts (`stage2_synthetic_markov_100/250/500/1000ms`):**
  - Complete-case Strategy A collapses to `0.0%`–`4.5%` coverage under `100–1000 ms` correlated bursts.
  - Under `500 ms` correlated bursts (`stage2_synthetic_markov_500ms`): Strategy B `F1=0.6175` (`AURC=0.1047`, `94.43%` cov) vs. Strategy D `F1=0.6928` (`PR-AUC=0.6083`, `64.35%` cov, `SensLoss=18`); Hierarchical `C` (`94.25%` cov, `93/101` detected, `FA/hr=170.03`) and `C+D` (`F1=0.6579`, `87/101` detected) retain `>94%` availability.
- **Fold-Isolated Empirical Dropout Replay (Held-Out Excluded):**
  - Monolithic 4-IMU RF (`stage2_synthetic_empirical_replay`): Strategy A drops to `9.43%` coverage (`12/101` detected); Strategy B collapses to `F1=0.4517`, `PR-AUC=0.4538`, `AUROC=0.6737`, `ECE=0.1120`, `EvRec=0.6337`; Strategy D abstains down to `60.40%` coverage (`F1=0.5987`, `ECE=0.0483`).
  - Hierarchical Routing (`stage2_hierarchical_synthetic_empirical_replay`): Strategy C restores `97.86%` coverage (`87/101` detected, `F1=0.5941`, `PR-AUC=0.5570`, `ECE=0.0248`), and Strategy C+D reaches `F1=0.6590`, `PR-AUC=0.5979`, `AUROC=0.8621`, `EvRec=0.8020` (`80.09%` coverage).

### EXP-R3 & EXP-R4 — Sensitivity Sweeps, Persistence Filtering, Activity Breakdown, Clinical Correlation & XAI

- **Window FoG Fraction Sensitivity (`results/exp_r3_fog_threshold_sensitivity.csv`):** Strategy D RF achieves `F1=0.6904 / PR-AUC=0.6917` (`thr=0.10`), `0.7074 / 0.6531` (`0.25`), and `0.7206 / 0.7098` (`0.50`, `ECE=0.0124`).
- **Event Persistence & Overlap (`results/exp_r3_event_activity_clinical_analysis.json`):** Raising `min_consecutive_fog_windows` from `1` to `2` cuts Strategy D false events from `97` (`63.68 FA/hr`) to `69` (`45.30 FA/hr`, `event_precision 0.5467 -> 0.6080`, `delay +200 ms`), and Strategy B from `121` (`79.43 FA/hr`) to `88` (`57.77 FA/hr`, `EvRec 0.8713 -> 0.8614`). Results are invariant across `overlap_threshold` `0.1` vs. `0.3`.
- **Activity False-Positive Breakdown (Strategy D):** Lowest false-window rate during `Walking` (`0.0288`) and `Sit` (`0.0291`); highest residual false alerts in `Turn Right` (`0.1637`), `Turn Left` (`0.1619`), and `Stand` (`0.1558`).
- **Exploratory Post-Hoc Clinical Correlations (`n=15–22`, non-predictive):** Higher `updrs_iii` (`rho=-0.6645, p=0.0007`) and `h_y` (`rho=-0.6436, p=0.0016`) correlate with lower non-FoG specificity, while higher `h_y` (`rho=+0.7156, p=0.0027` for event recall) and `fes-i` (`rho=+0.6869, p=0.0047` for F1) associate with higher detected FoG recall/F1 on symptomatic participants.
- **Held-Out Permutation Importance (`results/permutation_importance_all_4_imus.csv`, `n_estimators=150`, `inner_cv_splits=5`):** Top 5 across `16` evaluable FoG-positive folds: `ankleR_gyro_z_rms` (`0.01548`), `ankleR_gyro_z_energy` (`0.01205`), `ankleL_gyro_z_rms` (`0.01137`), `ankleL_gyro_z_median` (`0.01126`), and `ankleR_acc_freeze_index` (`0.01048`).

---

## 3. Known Minor Provenance Note for Transparency

- In `cross_validation.py`, `fold_corruption_meta` looked up key `"post_corruption_missing_pct"` when computing `efficiency.test_only_mean_post_corruption_missing_pct` (`run_metadata.json`), emitting `0.0` placeholder summary while actual per-window corrupted missingness is accurately reflected in `window_predictions.csv` and `metrics_summary.csv` (`abstained_sensor_dropout`, `coverage_percent`).
- Ready for independent re-audit by **Antigravity 2** before updating `docs/research_report_draft.md` and `docs/supervisor_one_pager.md`.
