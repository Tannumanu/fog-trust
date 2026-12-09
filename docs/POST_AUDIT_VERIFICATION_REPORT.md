# FoG-Trust — Post-Audit Independent Verification Report (`2038ea4..4cecd20`)

**Auditor:** Antigravity 2 (Independent Research Auditor & Academic Documentation Lead)  
**Audit Date:** 2026-12-09 (verified against `master` commit `4cecd20`)  
**Target Scope:** Commits `2038ea4..4cecd20`, `docs/POST_AUDIT_IMPLEMENTATION_SUMMARY.md`, source modules (`src/fogtrust/`), UI (`app/`), CLI scripts (`scripts/`), all `19` fresh LOSO run bundles in `results/runs/` (`54` rows in `results/post_audit_all_metrics.csv`), `results/exp_r3_*`, `results/permutation_importance_all_4_imus.csv`, and live `pytest` execution (`44 passed`).  
**Dataset SHA-256 (`sensor_data.csv`):** `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`  

---

## 1. Executive Verdict

**VERDICT: `PASS` (Research-Validity Gate Cleared — Approved for Academic Report Rewriting)**

All **6 P0 methodological defects** (`DEC-06`–`DEC-11`) and **core P1 technical/experimental gaps** (`DEC-12`–`DEC-15`) identified in the pre-audit report (`docs/FINAL_INDEPENDENT_AUDIT_REPORT.md`) have been rigorously remediated in commits `2038ea4..4cecd20` and freshly re-executed across all 22 participant-disjoint LOSO folds (`19` runs, timestamps `2026-12-09T05:38:17Z`–`2026-12-09T08:33:14Z`). Automated verification passes cleanly (`44 passed, 4 warnings in 51.13s`), `results/post_audit_all_metrics.csv` matches the raw run CSVs with zero numerical discrepancy across all `54` rows, and Streamlit `5_Reliability_Results.py` reproduces every `aurc` metric to all 4 decimal places.

**Approval Condition (Mandatory Interpretive Guardrails):** Approval to rewrite `docs/research_report_draft.md` and `docs/supervisor_one_pager.md` is granted **strictly under the corrected scientific interpretations in Section 4** and the non-blocking `P2` provenance caveats in Section 5. Specifically, several headline narratives from the pre-audit draft no longer hold verbatim after fixing P0 leakage/scoring bugs and must be updated to reflect the true post-audit evidence.

---

## 2. Verification Matrix (`DEC-06` through `DEC-16`)

| ID | Pre-Audit Issue | Verification Result | Independent Evidence Checked |
|---|---|---|---|
| **DEC-06** | **P0: Identical AURC across A/B/D & UI mismatch** | **PASS** | `cross_validation.py` now passes `unmasked_probability`, per-window `decision_threshold`, `quality_gate_reject_mask`, `raw_missing_fraction`, and strategy-specific `ranking_mode` (`quality_only` for A, `confidence_only` for B/C, `trust_2d` for D/C+D). `5_Reliability_Results.py` reproduces `metrics_summary.csv` `aurc` to `0.0000` diff across all checked runs. Legitimate mathematical nuances remain (Section 4.2). |
| **DEC-07** | **P0: Tuned `q_thr = 45.0` dead code** | **PASS** | `strategies.py` decoupled structural availability (`~has_min_ch`) from `q_scores < q_thr`. `fold_thresholds.csv` confirms active threshold diversity (`[45.0, 55.0, 65.0, 75.0]` across models; all `22` `ankleR_only` folds selected `45.0`). |
| **DEC-08** | **P0: Synthetic train contamination & empirical self-mask leakage** | **PASS** *(+ 1 `P2` metadata bug)* | `test_corruption_spec` applies corruption strictly inside held-out `test_idx`. `fold_thresholds.csv` across `stage1_random_forest_all_4_imus` and all 5 `stage2_synthetic_*` runs shows `0.0` delta across all 22 folds (`fold_models_cache` bit-exact clean training). `apply_empirical_dropout_replay` filters pool to `subjectID != held_out_subject`. Test missingness rises from `0.0446` (natural) to `0.2644–0.3259` (synthetic). *Non-blocking `P2` bug:* `run_metadata.json` logs `test_only_mean_post_corruption_missing_pct = 0.0` (Section 5.1). |
| **DEC-09** | **P0: Freeze Index emits fake `0.0` instead of `NaN` (<75% valid)** | **PASS** | `_compute_freeze_features_1d` in `extract.py` returns `np.nan` when `valid_frac < 0.75` (`test_partial_window_freeze_index_emits_nan_when_below_75pct_valid` passes). |
| **DEC-10** | **P0: Partial-axis & single-modality dropouts ignored** | **PASS** | `availability.py` requires all axes across both `acc` and `gyro` (`channel_min_valid_fraction=0.80`); `audit.py` L228–236 checks all axes per node (`data_audit.json` regenerated `2026-12-09T05:16:02Z`); `synthetic_dropout.py` replays full 24-channel masks. |
| **DEC-11** | **P0: Non-causal delay, single-window FP inflation, partial dropout overlap** | **PASS** | Causal `detection_delay_ms = window_end_ms - gt_start_ms`: **`0` negative delays** across all `19` runs (min `= +33.3 ms`; median `383.3–1083.3 ms`). True `dropout_overlap_fraction` recorded even on `DETECTED` events. Multi-gap `NO_FOG + UNCERTAIN_GAP` bridging implemented. `EXP-R3` evaluates persistence `k=2` (`FA/hr`: `63.68 -> 45.30` on RF D). |
| **DEC-12** | **P1: Stage 1 vs Stage 2 config drift & mislogged `run_metadata.json`** | **PASS** | All `19` runs use unified `n_estimators=150, max_depth=14, min_samples_leaf=2, inner_cv_splits=5` (with HistGB bounded to `max_iter=60, max_depth=5`), and log exact `actual_runtime_config` alongside `experiment_config`. |
| **DEC-13** | **P1: CPU profiling, HistGB benchmark, `<10 ms` feasibility** | **PASS** | `predict.py` profiles `NumPy` inference latency, `feature_extraction` latency, `end_to_end_single_window_latency_ms`, and 64-bit Windows `PeakWorkingSetSize` (`1728–3152 MB`). `hist_gb` (`0.29 MB`) achieves `1.889 ms` classifier latency (`13.74 ms` 4-IMU E2E). Full 4-IMU `<10 ms` E2E remains unachieved due to `9.3–14.6 ms` feature extraction. |
| **DEC-14** | **P1: Hierarchical training contamination, tier order, size, stress tests** | **PASS** | Specialists fit strictly on `tier_avail_masks[tier.name][train_idx]` with tier-scoped quality scores; `ankleR_only` (`4`) outranks `ankleL_only` (`5`); total 7-model serialized footprint (`45,796,991` bytes = `43.68 MB`) logged; `Markov 500ms` & `Empirical Replay` executed for C & C+D. |
| **DEC-15** | **P1: Calibration (`Brier`/`ECE`), `EXP-R3` sensitivity & breakdowns** | **PASS** | Raw & calibrated `Brier`/`ECE` logged for all 19 runs; `exp_r3_fog_threshold_sensitivity.csv` (`0.10, 0.25, 0.50`) and `exp_r3_event_activity_clinical_analysis.json` verified against raw CSVs. *(Optional gravity removal & reliability figure remain P2 future enhancements.)* |
| **DEC-16** | **P2: Git, `requests`, UI parity, reproducibility** | **PASS** *(with minor `P2` UI notes)* | Clean Git history (`0fcf298..4cecd20`), `requests` installed, `5_Reliability_Results.py` AURC exact match. Minor non-blocking `3_Model_Lab.py` & `5_Reliability_Results.py` UI parity notes listed in Section 5. |

---

## 3. Verified Post-Audit Experimental Results (Selected Benchmarks)

*(All numbers verified directly from `results/post_audit_all_metrics.csv`, `results/runs/*/fold_metrics.csv`, and `results/exp_r3_*` across the fixed `10,599`-window, `22`-subject, `101`-episode universe.)*

### 3.1 Clean / Natural FoG-STAR Comparison (`all_4_imus`, `hierarchical_4_imu_tiers`, Single-Node Ablations)

| Run (`n_estimators=150` / `HistGB=60`) | Strategy | Cov (%) | Win F1 | PR-AUC | AUROC | Raw -> Cal Brier | Raw -> Cal ECE | AURC | Det / 101 (ModErr / SensLoss) | FA/hr (Total) | Med Delay (ms) | E2E Lat (ms) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_dummy_all_4_imus` | `B_interp` | `100.00` | `0.0000` | `0.2204` | `0.5000` | `0.2204 -> 0.2204` | `0.2204 -> 0.2204` | `0.2916` | `0/101` (`101/0`) | `0.00` | `N/A` | `10.62` | `0.013` |
| `stage1_logistic_regression_all_4_imus` | `B_interp` | `100.00` | `0.5608` | `0.4154` | `0.7926` | `0.1781 -> 0.1519` | `0.1458 -> 0.0963` | `0.2937` | `95/101` (`6/0`) | `116.85` | `383.3` | `10.19` | `0.026` |
| `stage1_logistic_regression_all_4_imus` | `D_trust` | `72.18` | `0.6030` | `0.4108` | `0.7958` | `0.1748 -> 0.1495` | `0.1397 -> 0.1132` | `0.3062` | `77/101` (`9/15`) | `164.12` | `483.3` | `10.19` | `0.026` |
| `stage1_random_forest_all_4_imus` | `A_obs` | `84.80` | `0.6400` | `0.6145` | `0.8696` | `0.1097 -> 0.1130` | `0.0286 -> 0.0236` | `0.2008` | `67/101` (`11/23`) | `66.96` | `483.3` | `22.19` | `5.50` |
| `stage1_random_forest_all_4_imus` | `B_interp` | `100.00` | `0.6424` | `0.6287` | `0.8570` | `0.1140 -> 0.1168` | `0.0298 -> 0.0224` | `0.0852` | `88/101` (`13/0`) | `79.43` | `483.3` | `22.19` | `5.50` |
| `stage1_random_forest_all_4_imus` | `D_trust` | `80.68` | `0.7074` | `0.6531` | `0.8835` | `0.0975 -> 0.1000` | `0.0373 -> 0.0258` | `0.0903` | `78/101` (`20/3`) | `63.68` | `783.3` | `22.19` | `5.50` |
| `stage1_hist_gb_all_4_imus` | `B_interp` | `100.00` | `0.6373` | `0.6725` | `0.8798` | `0.1113 -> 0.1108` | `0.0323 -> 0.0280` | `0.1636` | `95/101` (`6/0`) | `108.32` | `383.3` | `13.74` | `0.29` |
| `stage1_hist_gb_all_4_imus` | `D_trust` | `72.81` | `0.7200` | `0.7255` | `0.9102` | `0.0950 -> 0.0945` | `0.0333 -> 0.0294` | `0.1683` | `87/101` (`7/7`) | `107.66` | `483.3` | `13.74` | `0.29` |
| `stage2_hierarchical_routing_rf` | `C_hier` | `100.00` | `0.6347` | `0.6277` | `0.8648` | `0.1162 -> 0.1149` | `0.0406 -> 0.0266` | `0.1092` | `87/101` (`14/0`) | `102.41` | `433.3` | `22.84` | `43.68` |
| `stage2_hierarchical_routing_rf` | `C+D_gate` | `78.43` | `0.7249` | `0.6733` | `0.9020` | `0.0975 -> 0.0955` | `0.0443 -> 0.0258` | `0.1092` | `81/101` (`20/0`) | `93.22` | `783.3` | `22.84` | `43.68` |
| `stage2_ablation_ankleR_rf` (`6` ch) | `D_trust` | `77.21` | `0.7597` | `0.7007` | `0.9089` | `0.0900 -> 0.0927` | `0.0215 -> 0.0280` | `0.1392` | `83/101` (`18/0`) | `105.04` | `783.3` | `19.80` | `6.86` |
| `stage2_ablation_ankleL_rf` (`6` ch) | `D_trust` | `78.08` | `0.6045` | `0.4743` | `0.7933` | `0.1337 -> 0.1357` | `0.0607 -> 0.0561` | `0.1998` | `80/101` (`15/6`) | `141.14` | `783.3` | `29.02` | `6.91` |
| `stage2_ablation_back_rf` (`6` ch) | `D_trust` | `72.76` | `0.6093` | `0.4408` | `0.8157` | `0.1245 -> 0.1359` | `0.0358 -> 0.0686` | `0.1676` | `72/101` (`11/18`) | `135.24` | `483.3` | `18.56` | `7.13` |
| `stage2_ablation_wrist_rf` (`6` ch) | `D_trust` | `78.22` | `0.5559` | `0.4561` | `0.8010` | `0.1269 -> 0.1456` | `0.0213 -> 0.0565` | `0.2255` | `77/101` (`18/6`) | `145.74` | `383.3` | `18.25` | `8.73` |
| `stage2_ref_ankleL_gyro_rf` (`3` ch) | `D_trust` | `77.87` | `0.6706` | `0.6303` | `0.8565` | `0.1108 -> 0.1109` | `0.0529 -> 0.0441` | `0.1332` | `83/101` (`12/6`) | `145.74` | `1083.3` | `13.81` | `8.31` |

### 3.2 Held-Out-Only Synthetic BLE Stress Tests

| Scenario | Strategy | Cov (%) | Win F1 | PR-AUC | AURC | Det / 101 (ModErr / SensLoss) | FA/hr | Med Delay (ms) | Mean Test Raw Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage2_synthetic_markov_100ms` (4-IMU) | `A_obs` | `0.00` | `N/A` | `N/A` | `0.1614*` | `0/101` (`0/101`) | `0.00` | `N/A` | `26.44%` (`19.65%` post-interp) |
| `stage2_synthetic_markov_100ms` (4-IMU) | `B_interp` | `98.02` | `0.6391` | `0.6188` | `0.0871` | `89/101` (`12/0`) | `84.69` | `483.3` | `26.44%` |
| `stage2_synthetic_markov_100ms` (4-IMU) | `D_trust` | `73.29` | `0.7043` | `0.6456` | `0.1007` | `69/101` (`18/14`) | `63.02` | `783.3` | `26.44%` |
| `stage2_synthetic_markov_500ms` (4-IMU) | `A_obs` | `0.51` | `0.6000` | `0.5979` | `0.1805` | `6/101` (`0/95`) | `2.63` | `5525.0` | `26.76%` (`26.32%` post-interp) |
| `stage2_synthetic_markov_500ms` (4-IMU) | `B_interp` | `94.43` | `0.6175` | `0.5839` | `0.1047` | `90/101` (`11/0`) | `107.01` | `483.3` | `26.76%` |
| `stage2_synthetic_markov_500ms` (4-IMU) | `D_trust` | `64.35` | `0.6928` | `0.6083` | `0.1313` | `69/101` (`14/18`) | `72.21` | `983.3` | `26.76%` |
| `stage2_hierarchical_synthetic_markov_500ms` | `C_hier` | `94.25` | `0.5959` | `0.5729` | `0.1632` | `93/101` (`7/1`) | `170.03` | `683.3` | `26.76%` |
| `stage2_hierarchical_synthetic_markov_500ms` | `C+D_gate` | `76.56` | `0.6579` | `0.6012` | `0.1647` | `87/101` (`11/3`) | `176.59` | `1083.3` | `26.76%` |
| `stage2_synthetic_empirical_replay` (4-IMU) | `A_obs` | `9.43` | `0.7109` | `0.7434` | `0.2078` | `12/101` (`1/88`) | `8.53` | `383.3` | `32.59%` (`0.00%` interp) |
| `stage2_synthetic_empirical_replay` (4-IMU) | `B_interp` | `97.86` | `0.4517` | `0.4538` | `0.1704` | `64/101` (`37/0`) | `96.50` | `383.3` | `32.59%` |
| `stage2_synthetic_empirical_replay` (4-IMU) | `D_trust` | `60.40` | `0.5987` | `0.5510` | `0.1649` | `43/101` (`29/29`) | `68.27` | `383.3` | `32.59%` |
| `stage2_hierarchical_synthetic_empirical_replay` | `C_hier` | `97.86` | `0.5941` | `0.5570` | `0.1624` | `87/101` (`14/0`) | `116.85` | `483.3` | `32.59%` |
| `stage2_hierarchical_synthetic_empirical_replay` | `C+D_gate` | `80.09` | `0.6590` | `0.5979` | `0.1624` | `81/101` (`20/0`) | `111.60` | `683.3` | `32.59%` |

*\*Counterfactual sweep over `unmasked_probability` (`10%–100%`), whereas Strategy A's fixed operating coverage is `0.00%` (`F1 = N/A`).*

### 3.3 Paired Subject-Level Wilcoxon Tests (Verified on `fold_metrics.csv`)

| Comparison (`B` minus `A`) | Metric | `n` Paired | Median Delta (`B − A`) | `p`-value | Statistical Interpretation |
|---|---|---:|---:|---:|---|
| **RF 4-IMU: Strategy D vs B (Natural)** | `coverage_percent` | `22` | `-16.725` | `0.0001` | Significant selective abstention trade-off |
| **RF 4-IMU: Strategy D vs B (Natural)** | `specificity` / `false_alerts_per_total_hour` | `22` | `+0.0234` / `-32.135` | `0.0012` / `0.0311` | **Significant reduction in FPs & FA/hr** |
| **RF 4-IMU: Strategy D vs B (Natural)** | `f1` / `pr_auc` / `event_recall` | `16` | `+0.0410` / `+0.0154` / `0.0` | `0.2719` / `0.9399` / `0.0180` | Pooled F1 gain non-sig; D reduces event recall slightly |
| **Natural: Hier C+D vs 4-IMU D** | `coverage_percent` / `f1` / `pr_auc` | `22` / `16` / `16` | `-2.435` / `+0.0131` / `+0.0035` | `0.5446` / `0.4265` / `0.5966` | **No coverage or F1 advantage on natural data** |
| **Natural: Hier C+D vs 4-IMU D** | `specificity` / `false_alerts_per_total_hour` | `22` | `-0.0302` / `+25.605` | `0.0206` / `0.0100` | **Significantly higher FA/hr & lower specificity** |
| **Natural: Hier C+D vs Hier C** | `coverage_percent` / `f1` / `specificity` | `22` / `16` / `22` | `-18.750` / `+0.0580` / `+0.0214` | `0.0000` / `0.0268` / `0.0496` | Trust gate significantly improves Hier C F1 & spec |
| **Empirical Replay: Hier C+D vs 4-IMU D** | `coverage_percent` / `event_recall` | `22` / `16` | `+11.040` / `+0.2667` | `0.0033` / `0.0033` | **Major sig. gains under multi-node macro replay** |
| **Empirical Replay: Hier C+D vs 4-IMU D** | `false_alerts_per_total_hour` | `22` | `+38.475` | `0.0111` | Higher FA/hr trade-off during fallback routing |
| **Markov 500ms: Hier C+D vs 4-IMU D** | `coverage_percent` / `event_recall` | `22` / `16` | `+12.715` / `0.0` | `0.0002` / `0.0418` | **Sig. coverage & event rescue under burst stress** |
| **Markov 500ms: Hier C+D vs 4-IMU D** | `specificity` / `false_alerts_per_total_hour` | `22` | `-0.0499` / `+91.580` | `0.0083` / `0.0000` | False alarms more than double (`176.59` vs `72.21`) |
| **AnkleR-only D vs 4-IMU D** | `f1` / `pr_auc` / `false_alerts_per_total_hour` | `16` / `16` / `22` | `+0.0163` / `+0.0442` / `+32.375` | `0.3942` / `0.0507` / `0.0176` | Pooled F1 gain non-sig; `ankleR` increases FA/hr |
| **HistGB D vs RF D** | `coverage_percent` / `specificity` / `FA/hr` | `22` | `-4.865` / `-0.0580` / `+36.235` | `0.0103` / `0.0055` / `0.0003` | Higher pooled F1/PR-AUC trade off higher FA/hr |

---

## 4. Mandatory Scientific Interpretations & Guardrails for Rewriting Reports

When rewriting `docs/research_report_draft.md` and `docs/supervisor_one_pager.md`, the authors **MUST** enforce all six scientific clarifications established during this audit:

1. **Where Hierarchical Routing C+D Actually Wins (Correction of Pre-Audit Claim):**  
   The pre-audit claim that Hierarchical C+D raises coverage over fixed 4-IMU gating on *natural* FoG-STAR (`+2.61%`, `p=0.0392`) **does NOT survive post-audit fixes**. Under clean/natural recordings, fixed `4-IMU Strategy D` already achieves `80.68%` coverage vs `78.43%` for `Hierarchical C+D` (`p=0.5446`, n.s.), with significantly lower `FA/hr` (`63.68` vs `93.22`, `p=0.0100`). Instead, Hierarchical C+D proves its value under **severe empirical and synthetic multi-node failures**, eliminating sensor-loss event misses (`0/101` under empirical replay vs `29/101` for 4-IMU D; `+11.04%` median coverage `p=0.0033`; `+0.2667` median event recall `p=0.0033`, `81/101` vs `43/101`), while trading off higher false alarms from fallback reduced-node specialists.
2. **Legitimate AURC Behaviors to Explain Clearly:**  
   - Stage 1 `AURC` now separates ranking strategies (`A=0.2008`, `B=0.0852`, `D=0.0903`). `Strategy B` (`confidence_only`) beats `Strategy D` (`trust_2d`) slightly because equal `0.5/0.5` blending of completeness score (`84.8%` of windows at `100.0`) with confidence dilutes pure uncertainty ordering when RF handles minor missingness well via fold imputation.
   - `Hierarchical C` vs `C+D` on natural data share `aurc = 0.1092` (raw trapezoid `0.09825329`) because routing picks intact tiers whose `tier_quality_score = 100.0` on **99.97%** (`10,596/10,599`) of windows with `0` dropout rejections, making `trust_2d` rank order identical to `confidence_only`; under Markov 500ms bursts (`42.61%` at `100.0`), they cleanly separate (`0.1632` vs `0.1647`).
   - `Markov 100ms Strategy A` shows counterfactual `AURC = 0.1614` despite `0.0%` operating coverage (`F1 = N/A`) because `compute_risk_coverage_curve` sweeps `10%–100%` counterfactual coverage over `unmasked_probability`.
3. **Why Ambiguity Abstention Can Increase `FA/hr` on Noisy Models (`LogReg`, `back_only`, `Hier Markov 500ms`):**  
   Auditing `event_predictions.csv` proves that when a noisy classifier produces long false-positive runs (`median duration = 3483.3 ms`), abstaining borderline intermediate windows as `AMBIGUOUS_MOTION` (`> 2,000 ms` `UNCERTAIN_GAP`) splits continuous FP runs into shorter disjoint false episodes (`med_fp_dur` shrinks `3483.3 -> 2483.3 ms`, `fp_eps` rises `259 -> 269` on Hierarchical Markov 500ms C+D). Persistence filtering (`min_consecutive_fog_windows = 2`) reduces RF Strategy D `FA/hr` from `63.68 -> 45.30` (`p` trade-off: `event_recall 0.772 -> 0.723`, delay `783.3 -> 983.3 ms`).
4. **Honest Framing of Edge Speed (`HistGB` vs `<10 ms` Goal):**  
   `HistGB` achieves `1.889 ms` single-window NumPy classifier inference and `0.29 MB` footprint (`18.8x` smaller / `6.4x` faster than RF), alongside strong discriminative performance (`F1=0.7200`, `PR-AUC=0.7255`, `87/101` events), albeit with higher `FA/hr` (`107.66` vs `63.68`). However, **no 4-IMU pipeline satisfies `<10 ms` end-to-end latency** (`10.19–22.84 ms`) because 24-channel `extract_window_features` + `score_windows` consumes `9.29–14.57 ms`. Sub-10 ms E2E on single-sensor 3-ch `HistGB` (`~3.3 ms` extract + `~1.9 ms` inference) is a plausible hypothesis requiring a direct benchmark before claiming it empirically.
5. **Nuanced Platt Calibration Interpretation:**  
   Platt scaling cuts `LogisticRegression` `Brier` from `0.1781 -> 0.1519` (`ECE 0.1458 -> 0.0963`) and slightly improves `HistGB` (`0.1113 -> 0.1108`, `ECE 0.0323 -> 0.0280`), while slightly worsening `RF` Brier (`0.1140 -> 0.1168`, `ECE 0.0298 -> 0.0224`) because balanced-subsample RF probabilities are already close to calibrated and linear logit rescaling slightly over-corrects mean probability (`0.1942 -> 0.2248` vs `0.2204` base rate).
6. **Non-Overstatement of `ankleR_only` & Exploratory Clinical Correlations:**  
   While `ankleR_only D` attains the highest pooled F1 (`0.7597`), participant-level comparison vs `4-IMU D` is not statistically significant (`n=16, +0.0163, p=0.3942`; PR-AUC `p=0.0507`) and significantly increases `FA/hr` (`105.04` vs `63.68`, `p=0.0176`). Post-hoc clinical correlations (`h_y`, `updrs_iii`, `fes-i` on `n=15–22`) are exploratory only without multiplicity correction.

---

## 5. Non-Blocking `P2` Technical & UI Notes (Future Cleanup)

1. **Metadata Logging Bug (`cross_validation.py` L380–382):** `eff["test_only_mean_post_corruption_missing_pct"]` reads missing key `"post_corruption_missing_pct"`, recording `0.0` in `stage2_synthetic_*` `run_metadata.json` (and omitted in `hierarchical_routing.py`). **Do not cite this metadata field**; always report actual window missingness from `window_predictions.csv` (`26.44%–32.59%`).
2. **`3_Model_Lab.py` UI Config Parity:** `Model Lab` dropdown omits `"hist_gb"`, passes `minimum_usable_channels=3` instead of `6` for `hierarchical_4_imu_tiers`, and omits explicit `min_consecutive_fog_windows`/`inner_cv_splits` pass-through from `cfg`.
3. **`5_Reliability_Results.py` Track 2 Replay Detail:** Plots global `sensor_quality_score` and default `quality_threshold=55.0` rather than `tier_quality_score` or fold-tuned `quality_threshold` when replaying Hierarchical/Strategy D trials.

---

## 6. Next Recommended Actions

1. **Immediate (Approved):** Rewrite `docs/research_report_draft.md` and `docs/supervisor_one_pager.md` strictly from `results/post_audit_all_metrics.csv`, `results/exp_r3_*`, `results/permutation_importance_all_4_imus.csv`, and Section 3–4 of this verification report.
2. **Optional Quick Follow-Up (`P2`):** Fix `cross_validation.py` L380–382 metadata calculation, run a 3-channel `ankleL_gyro` + `HistGB` (`60` iter) E2E latency check to empirically test `<10 ms`, and add `HistGB` + threshold parity to `3_Model_Lab.py` / `5_Reliability_Results.py`.
