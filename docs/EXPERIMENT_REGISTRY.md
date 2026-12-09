# FoG-Trust — Experiment & Artifact Registry

**Purpose:** Reproducible ledger of verified post-audit dataset audits, LOSO experiment bundles (`2038ea4..4cecd20`), sensitivity analyses, and explainability artifacts currently in `results/`.  
**Authoritative Dataset Checksum (`sensor_data.csv`):** `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`  
**Evaluation Universe:** `10,599` sliding windows (`2.0 s` / `0.5 s` stride; `2,336` FoG, `8,263` non-FoG at default `fog_fraction_threshold=0.25`), `22` subjects (`16` with FoG, `6` with `0` FoG), `101` GT episodes (`1.523` hours).  
**Legacy Pre-Audit Runs (`0fcf298`, 2026-12-08):** Preserved for provenance in `results/archive_pre_audit_v0/runs/` (superseded; do not cite alongside post-audit runs).

---

## 1. Non-Run Artifacts (Post-Audit Verified)

| Artifact Path | Generated UTC | Params / Source | Key Output / Provenance Note | Status |
|---|---|---|---|---|
| `results/data_audit.json` & `docs/data_audit_report.md` | `2026-12-09T05:16:02Z` | `expected_hz=60.0` (`audit.py` fixed full-axis check) | Verified `329,027 × 31` CSV, `seconds` timestamps, `177` macro `NaN` runs (`10.52–77.62 s`), `ankleL–back` $\phi=0.480$. | **VERIFIED** |
| `results/post_audit_all_metrics.csv` | `2026-12-09T08:33Z` | `54` strategy rows across `19` runs | Verified `0` numerical mismatches against raw `results/runs/*/metrics_summary.csv`. | **VERIFIED** |
| `results/permutation_importance_all_4_imus.csv` & `runs/stage1_random_forest_all_4_imus/permutation_importance.csv` | `2026-12-09T07:53Z` | `seed=42`, `n_estimators=150`, `max_depth=14`, `n_repeats=3` (`run_stage2_experiments.py`) | Top across `16` evaluable held-out folds (`balanced_accuracy`): `ankleR_gyro_z_rms` (`0.0155`), `ankleR_gyro_z_energy` (`0.0121`), `ankleL_gyro_z_rms` (`0.0114`), `ankleL_gyro_z_median` (`0.0113`), `ankleR_acc_freeze_index` (`0.0105`). | **VERIFIED** |
| `results/exp_r3_fog_threshold_sensitivity.csv` & `results/exp_r3_event_activity_clinical_analysis.json` | `2026-12-09T08:04Z` | `run_sensitivity_r3.py` (`seed=42`, `n_estimators=150`) | Threshold sweep (`0.10/0.25/0.50`), persistence (`k=1,2`) × overlap (`0.1,0.3`), activity FPs, exploratory clinical Spearman correlations. | **VERIFIED** |
| `docs/POST_AUDIT_VERIFICATION_REPORT.md` | `2026-12-09` | Independent Audit by Antigravity 2 | Confirms **PASS** (`44/44` pytest, 0 leakage, AURC/causal delay/HistGB/synthetic isolation verified). | **VERIFIED** |
| `docs/research_report_draft.md` & `docs/supervisor_one_pager.md` | `2026-12-09` (`scripts/generate_research_summary.py`) | Rewritten from `post_audit_all_metrics.csv`, `exp_r3_*`, `permutation_importance_all_4_imus.csv` | Rewritten using verified post-audit outputs & all 6 `POST_AUDIT_VERIFICATION_REPORT.md` Section 4 guardrails. | **REWRITTEN & ALIGNED** |

---

## 2. Executed Post-Audit LOSO Runs (`results/runs/`, Verified `2026-12-09T05:38Z–08:33Z`)

All `19` runs use unified `configs/default.yaml` (`n_estimators=150, max_depth=14, min_samples_leaf=2, inner_cv_splits=5` for RF/LR; `max_iter=60, max_depth=5, max_leaf_nodes=15, max_bins=64` for HistGB; `short_gap_limit_ms=100.0`; `min_consecutive_fog_windows=1`), evaluate across identical `22` participant-disjoint LOSO folds, and log exact `actual_runtime_config`.

### Table 2A — Run Provenance & Computational Efficiency

| Run ID | Timestamp (UTC) | Model | Sensor Config (`ch`) | Condition | Size (B / MB) | NumPy Inf (ms) | Feat Ext (ms) | E2E (ms) | Peak RSS (MB) | Verdict |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `stage1_dummy_all_4_imus` | `05:38:17Z` | `dummy` | `all_4_imus` (`24`) | Natural | `13,552` (`0.013`) | `0.422` | `10.194` | `10.616` | `1727.94` | **PASS** |
| `stage1_logistic_regression_all_4_imus` | `05:41:30Z` | `logistic_regression` | `all_4_imus` (`24`) | Natural | `27,657` (`0.026`) | `0.880` | `9.313` | `10.193` | `1727.94` | **PASS** |
| `stage1_random_forest_all_4_imus` | `05:46:37Z` | `random_forest` | `all_4_imus` (`24`) | Natural | `5,767,289` (`5.50`) | `12.000` | `10.192` | `22.192` | `1727.94` | **PASS** |
| `stage1_hist_gb_all_4_imus` | `08:33:14Z` | `hist_gb` | `all_4_imus` (`24`) | Natural | `306,601` (`0.29`) | `1.889` | `11.848` | `13.737` | `1727.63` | **PASS** |
| `stage2_hierarchical_routing_rf` | `06:44:51Z` | `random_forest` | `hierarchical_4_imu_tiers` (`24`) | Natural (`7` specialists) | `45,796,991` (`43.68`) | `10.765` | `12.076` | `22.841` | `1775.63` | **PASS** |
| `stage2_ref_ankleL_gyro_rf` | `06:51:59Z` | `random_forest` | `reference_ankleL_gyro` (`3`) | Natural | `8,711,497` (`8.31`) | `10.534` | `3.278` | `13.812` | `1783.08` | **PASS** |
| `stage2_ablation_ankleL_rf` | `06:59:58Z` | `random_forest` | `ankleL_only` (`6`) | Natural | `7,240,681` (`6.91`) | `20.293` | `8.732` | `29.025` | `1806.34` | **PASS** |
| `stage2_ablation_ankleR_rf` | `07:10:20Z` | `random_forest` | `ankleR_only` (`6`) | Natural | `7,188,361` (`6.86`) | `13.979` | `5.821` | `19.799` | `1821.91` | **PASS** |
| `stage2_ablation_back_rf` | `07:18:50Z` | `random_forest` | `back_only` (`6`) | Natural | `7,476,313` (`7.13`) | `12.951` | `5.611` | `18.561` | `1821.91` | **PASS** |
| `stage2_ablation_wrist_rf` | `07:27:20Z` | `random_forest` | `wrist_only` (`6`) | Natural | `9,156,105` (`8.73`) | `12.304` | `5.943` | `18.246` | `1821.91` | **PASS** |
| `stage2_synthetic_markov_100ms` | `07:39:03Z` | `random_forest` | `synthetic_markov_100ms` (`24`) | Held-out Markov (`26.44%` miss) | `5,767,289` (`5.50`) | `10.665` | `13.835` | `24.500` | `1882.11` | **PASS** *(P2 `meta_miss=0`)* |
| `stage2_synthetic_markov_250ms` | `07:40:27Z` | `random_forest` | `synthetic_markov_250ms` (`24`) | Held-out Markov (`26.48%` miss) | `5,767,289` (`5.50`) | `9.914` | `13.343` | `23.257` | `1882.11` | **PASS** *(P2 `meta_miss=0`)* |
| `stage2_synthetic_markov_500ms` | `07:41:44Z` | `random_forest` | `synthetic_markov_500ms` (`24`) | Held-out Markov (`26.76%` miss) | `5,767,289` (`5.50`) | `10.176` | `12.559` | `22.735` | `1882.11` | **PASS** *(P2 `meta_miss=0`)* |
| `stage2_synthetic_markov_1000ms` | `07:42:52Z` | `random_forest` | `synthetic_markov_1000ms` (`24`) | Held-out Markov (`26.76%` miss) | `5,767,289` (`5.50`) | `9.712` | `13.130` | `22.842` | `1882.11` | **PASS** *(P2 `meta_miss=0`)* |
| `stage2_synthetic_empirical_replay` | `07:44:50Z` | `random_forest` | `synthetic_empirical_replay` (`24`) | Held-out Empirical (`32.59%` miss) | `5,767,289` (`5.50`) | `9.804` | `13.083` | `22.887` | `2338.00` | **PASS** *(P2 `meta_miss=0`)* |
| `stage2_hierarchical_synthetic_markov_500ms` | `07:43:58Z` | `random_forest` | `hierarchical_4_imu_tiers` (`24`) | Held-out Markov `500ms` | `45,796,991` (`43.68`) | `9.702` | `13.277` | `22.978` | `2338.00` | **PASS** |
| `stage2_hierarchical_synthetic_empirical_replay` | `07:45:47Z` | `random_forest` | `hierarchical_4_imu_tiers` (`24`) | Held-out Empirical | `45,796,991` (`43.68`) | `9.882` | `14.492` | `24.374` | `3151.50` | **PASS** |
| `exp_r3_fog_thr_010_rf` | `07:58:38Z` | `random_forest` | `all_4_imus_fog_thr_010` (`24`) | Sensitivity (`thr=0.10`) | `6,231,929` (`5.94`) | `12.041` | `9.290` | `21.331` | `1728.95` | **PASS** |
| `exp_r3_fog_thr_050_rf` | `08:03:50Z` | `random_forest` | `all_4_imus_fog_thr_050` (`24`) | Sensitivity (`thr=0.50`) | `4,772,089` (`4.55`) | `12.585` | `14.566` | `27.151` | `1785.62` | **PASS** |

*See `results/post_audit_all_metrics.csv` and `docs/POST_AUDIT_VERIFICATION_REPORT.md` Section 3 for the complete `54`-row strategy metrics breakdown.*
