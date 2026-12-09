# FoG-Trust — Final Independent Technical & Scientific Audit Report

**Auditor Role:** Independent Research Auditor, Methodology Reviewer & Academic Documentation Lead  
**Target Revision Audited:** Post-Stage 2 completion by Antigravity 1 (`2026-12-09`, 14 runs in `results/runs/`, `results/data_audit.json`, `results/permutation_importance_all_4_imus.csv`, `docs/research_report_draft.md`, `docs/supervisor_one_pager.md`, `app/pages/5_Reliability_Results.py`, `src/fogtrust/reporting/plots.py`)  
**Dataset Verified:** FoG-STAR (`sensor_data.csv` SHA-256 `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`; `329,027 × 31` rows; `clinical_data.csv` `22 × 10` rows)  
**Test Suite Verified:** `pytest` run via `.venv` — `32 / 32` passed in `51.74s` (covering unit/smoke checks, **not** Priority 1–5 protocol bugs below)

---

## 1. Executive Assessment

**Overall Audit Verdict: `CONDITIONAL HOLD — NOT YET APPROVED FOR THESIS RESULTS OR SUPERVISOR OUTREACH`**

Antigravity 1 built a clean, modular Python codebase (`src/fogtrust/`), completed an insightful empirical audit of FoG-STAR (`seconds` timestamp correction, `177` natural macro-outages `10.52–77.62 s`, `ankleL–back` $\phi = 0.480$), implemented a 7-page Streamlit workbench, and eliminated subject overlap in natural LOSO cross-validation.

However, independent inspection of raw `window_predictions.csv`, `fold_metrics.csv`, `event_predictions.csv`, `gt_event_attribution.csv`, `fold_thresholds.csv`, and `run_metadata.json` **refutes several headline claims in Antigravity 1's completion summary**:

1. **Identical AURC values are an implementation bug, not a genuine property of the strategies** (`cross_validation.py` L350–356 passes pre-abstention raw probabilities across strategies; `5_Reliability_Results.py` L79–88 plots a curve from `med_thr` + `NaN`-penalized probabilities while pasting the contradictory saved `metrics_summary.csv` AURC into the legend).
2. **Synthetic BLE stress tests violate the anti-leakage protocol** (`run_stage2_experiments.py` L162–191 corrupts all 22 subjects globally before LOSO splitting and replays empirical masks from `df_raw` onto held-out subjects).
3. **The tuned quality abstention threshold (`45.0` on 18/22 folds) is dead code** (`strategies.py` L101 overrides `< 55.0` via `QUALITY_INSUFFICIENT`).
4. **Event-level metrics suffer from single-window false alarms (`70.9–261.3 FA/hr`) and non-causal negative detection delays (`-1000 ms` to `-2000 ms`)** caused by using `window_start_ms` rather than causal `window_end_ms`.
5. **Stage 1 vs. Stage 2 experiments are not comparable at fixed capacity** (`300` trees / `5` inner CV folds in Stage 1 vs. hardcoded `120` trees / `3` inner CV folds in Stage 2, yet Stage 2 `run_metadata.json` erroneously logs `n_estimators: 300`), **hierarchical specialists are trained on `3.3%–13.8%` unavailable median-imputed rows**, **7-tier ensemble size is `37.45 MB` (not `4.37 MB`)**, and **true end-to-end single-window CPU latency is `33.1–63.3 ms` (failing the `<10 ms` RQ4 target)**.

Until these P0/P1 issues are corrected and affected runs are regenerated, `docs/research_report_draft.md`, `docs/supervisor_one_pager.md`, and `docs/professor_outreach_templates.md` **must not be submitted externally**.

---

## 2. Scorecard: PASS / FAIL / NEEDS FURTHER EVIDENCE (Priorities 1–6)

| Priority & Check | Verdict | Summary Evidence |
|---|---|---|
| **P1.1** All 22 LOSO folds executed | **PASS** | Verified subjects `1..22` present in `fold_metrics.csv`, `fold_thresholds.csv`, and `window_predictions.csv` across all 14 runs; `train_windows + test_windows == 10,599` in every fold. |
| **P1.2** Zero subject leakage (natural runs) | **PASS** | `fold_id == subjectID` (`0` mismatches across `14 × 31,797` rows); windows never cross `(subjectID, sessionID, taskID)` boundaries; `test_no_subject_leakage.py` passes. |
| **P1.3** Train-only preprocessing & calibration (natural runs) | **PASS** (with `Extract` FI bug) | `SimpleImputer`, `StandardScaler`, Platt `LogisticRegression`, and thresholds fit inside `train_idx` only. **Caveat:** `extract.py` L57–60 injects `0.0` instead of `NaN` for Freeze Index when `5 <= valid_samples < 90`. |
| **P1.4** Synthetic corruption on held-out test only | **FAIL (P0)** | `run_stage2_experiments.py` L162–164 & `4_Missing_Data_Lab.py` L112–120 corrupt `df_raw` globally *before* `run_loso_experiment`. In `stage2_synthetic_markov_100ms`, `10,599/10,599` windows have `raw_missing_fraction > 0` across train & test. |
| **P1.5** Empirical dropout masks exclude held-out subject | **FAIL (P0)** | `run_stage2_experiments.py` L182 & `4_Missing_Data_Lab.py` L115 call `apply_empirical_dropout_replay(df_raw, df_raw)` and `synthetic_dropout.py` L34 only checks `acc_x`, ignoring partial-axis drops (`ankleR` `2,281`, `back` `4,238`, `wrist` `5,911` rows). |
| **P1.6** Hierarchical specialists trained only on sensor-available windows | **FAIL (P1)** | Verified in Fold 1: `hierarchical_routing.py` L159–166 trains every tier on all `9,901` train windows, including `13.8%` (`all_4_imus`), `11.1%` (`ankles_and_back`), `7.8%` (`back_only`), `3.8%` (`ankleR_only`), and `3.7%` (`wrist_only`) unavailable median-imputed rows. |
| **P1.7** Strategy A/B/C/D common test universe | **PASS** | Every strategy in every run evaluates the identical `10,599`-window cohort (`2,336` positive, `8,263` negative, `101` GT episodes). |
| **P2.1** AURC computed from strategy-specific trust ranking & reflects differences | **FAIL (P0)** | Identical AURC (`0.0989` Stage 1 RF; `0.3021` LR; `0.1166` Hier RF) is an implementation bug in `cross_validation.py` L350–356 (`probs_vec` passed pre-abstention; `q_source` identical on natural data). |
| **P2.2** Per-window calibrated thresholds preserved in AURC | **FAIL (P0)** | `cross_validation.py` L355 passes scalar `np.median(fold_decision_thr)`; `5_Reliability_Results.py` L71 uses `med_thr` (falling back to `0.5` on hierarchical routing because `fold_thresholds.csv` lacks `decision_threshold`). |
| **P2.3** UI Risk–Coverage plots match exported CSVs | **FAIL (P0)** | `5_Reliability_Results.py` L81–88 plots `rc_df` computed from `NaN`-masked `predicted_probability` + `med_thr` (`ui_recomputed_aurc = 0.0661` for Hier C/C+D; `1.000` for Markov 100ms Strategy A), while overwriting legend labels with `saved_aurc_map` (`0.1166` and `0.1296`). |
| **P2.4** Tuned quality threshold actually governs Strategy D | **FAIL (P0)** | `18/22` Stage 1 RF folds tuned `45.0`, yet `strategies.py` L101 forces `(q_states == QUALITY_INSUFFICIENT)` (`< 55.0`), rendering `45.0` dead code. |
| **P3.1** Event reconstruction & false-alarm control | **FAIL (P0/P1)** | `min_episode_seconds=1.0` allows single isolated `2.0 s` windows to become episodes (`28.8–37.3%` of FPs are single `<=2s` windows), yielding `70.90–261.28 FA/hr` across models. Requiring `>=2.5 s` halves FA/hr (`36.11` on RF D). |
| **P3.2** Causal detection delay | **FAIL (P0)** | `event_metrics.py` L317 uses `window_start_ms - gt_start_ms`, yielding **negative** delays on `48/78` (`61.5%`) Stage 1 RF D detections (median `-1000 ms`, min `-10,600 ms`). True causal delay (`window_end_ms - gt_start_ms`) has median `+783.3 ms` (`min +83.3 ms`, `0` negative). |
| **P3.3** 3-state event bridging & failure attribution | **NEEDS FURTHER EVIDENCE** | Core `UNCERTAIN_GAP` logic works (`test_metrics.py` passes), but `event_metrics.py` L324 hardcodes `dropout_overlap_fraction=0.0` on `DETECTED` episodes, and L207–220 bridges only one adjacent gap run (`j+1`). |
| **P4** Research interpretation (`ankleR`, `Hier C+D`, selective F1) | **NEEDS FURTHER EVIDENCE** | Selective `ankleR` (`F1=0.757` at `77.0%` cov) actually has **lower** full-universe F1 (`0.664`) than `ankleR` Strategy B (`0.682` at `97.1%` cov). `Stage 1` (`300` trees) vs `Stage 2` (`120` trees) capacity differs; participant-level F1/PR-AUC differences are non-significant (`p = 0.28–1.00`). |
| **P5.1** Calibration verification (Brier, ECE, raw vs Platt) | **FAIL (P1)** | Calibration metrics & reliability curves are omitted from pipeline/reporting. Independent audit finds `Stage 1 RF B` ECE=`0.0316`, `Hier C` ECE=`0.0167`, `LR B` ECE=`0.0967`, and tail overconfidence (`[0.9,1.0]` bin accuracy `0.46–0.50`). |
| **P5.2** Complete efficiency profiling (features, inference, memory, 7-tier size) | **FAIL (P1)** | Feature extraction (`9.17 ms/win`) and peak RSS (`1,723.7 MB`) are unprofiled; Stage 1 RF inference is `54.15 ms` (exceeding `<10 ms` RQ4 target); 7-tier hierarchical footprint is **`37.45 MB`**, not the **`4.37 MB`** reported for Tier 1 only. |
| **P6** Academic report & one-pager fidelity | **PASS (Raw Copy) / FAIL (Scientific Validity)** | All `41` Table 2 rows, Table 3, Table 4, Table 5, and 11 one-pager lines match saved CSVs numerically, **but** reports omit tree-count discrepancies, present broken identical AURCs, omit confounded synthetic stress warnings, and leave key findings unexplained. |

---

## 3. Independently Reproduced Experimental & Diagnostic Results

### 3.1 Priority 2 — AURC Bug Verification (Saved vs. UI Recomputed vs. True Selective Risk)

| Run ID | Strategy | Saved `aurc` (`metrics_summary.csv`) | UI `rc_df` Recomputed AURC (`med_thr`) | UI Plot `Risk @ 100%` | Actual Covered Selective Error (`%`) |
|---|---|---:|---:|---:|---:|
| `stage1_random_forest_all_4_imus` (`med_thr=0.3625`) | `strategy_a_observed_only` | `0.0989` | `0.1070` | `0.2902` | `0.1694` (`84.80%` cov) |
| `stage1_random_forest_all_4_imus` | `strategy_b_short_gap_interp` | `0.0989` | `0.0925` | `0.1702` | `0.1742` (`100.0%` cov) |
| `stage1_random_forest_all_4_imus` | `strategy_d_trust_gate` | `0.0989` | `0.0933` | `0.2016` | `0.1256` (`78.55%` cov) |
| `stage2_hierarchical_routing_rf` (`med_thr=0.5000`*) | `strategy_c_hierarchical_fallback` | `0.1166` | `0.0661` | `0.1490` | `0.1840` (`100.0%` cov) |
| `stage2_hierarchical_routing_rf` | `strategy_cd_fallback_plus_trust_gate` | `0.1166` | `0.0661` | `0.1490` | `0.1374` (`82.79%` cov) |
| `stage2_synthetic_markov_100ms` (`med_thr=0.3250`) | `strategy_a_observed_only` | `0.1296` | `1.0000` | `1.0000` | `N/A` (`0.00%` cov) |
| `stage2_synthetic_markov_100ms` | `strategy_b_short_gap_interp` | `0.1233` | `0.1240` | `0.2011` | `0.1850` (`98.57%` cov) |
| `stage2_synthetic_markov_100ms` | `strategy_d_trust_gate` | `0.1233` | `0.1483` | `0.3511` | `0.1340` (`65.76%` cov) |

*\*`stage2_hierarchical_routing_rf/fold_thresholds.csv` omits `decision_threshold`, so `5_Reliability_Results.py` defaulted to `0.5`, creating an impossible plot where `100%` coverage risk (`0.1490`) is lower than `Strategy C`'s actual `100%`-coverage error (`0.1840`) while the legend still displays `AURC=0.1166`.*

### 3.2 Priority 3 — Event Persistence Sensitivity & Causal Detection Delay

| Run / Strategy | Baseline (`min_ep=1.0s`) EvRec / FP / FA/hr | Persistence (`min_ep=2.5s`, `>=2` win) EvRec / FP / FA/hr | `%` FPs `<= 2.0s` (Single Window) | Reported Delay `min / med / max` (ms) | **True Causal Delay** (`window_end - gt_start`, ms) |
|---|---|---|---|---|---|
| `Stage 1 RF` / `A` | `0.663` / `176` / `115.54` | `0.624` (`63/101`) / `88` / `57.77` | `34.7%` (`61/176`) | `-9283 / -1500 / 89050` (`48/67` neg) | `min 83.3 / med 483.3 / p95 3133.3` |
| `Stage 1 RF` / `B` | `0.871` / `210` / `137.86` | `0.812` (`82/101`) / `110` / `72.21` | `32.4%` (`68/210`) | `-10600 / -1350 / 89050` (`62/88` neg) | — |
| `Stage 1 RF` / `D` | `0.772` / `108` / `70.90` | `0.683` (`69/101`) / `55` / `36.11` | `29.6%` (`32/108`) | `-10600 / -1000 / 89050` (`48/78` neg) | `min 83.3 / med 783.3 / p95 4958.3` |
| `Hier RF` / `C` | `0.861` / `222` / `145.74` | `0.762` (`77/101`) / `119` / `78.12` | `30.2%` (`67/222`) | `-34817 / -1200 / 89050` (`62/87` neg) | — |
| `Hier RF` / `C+D` | `0.802` / `132` / `86.66` | `0.644` (`65/101`) / `70` / `45.95` | `28.8%` (`38/132`) | `-12200 / -1000 / 89050` (`56/81` neg) | — |
| `AnkleR RF` / `B` | `0.901` / `260` / `170.69` | `0.842` (`85/101`) / `128` / `84.03` | `30.4%` (`79/260`) | `-12200 / -1100 / 47550` (`65/91` neg) | — |
| `AnkleR RF` / `D` | `0.782` / `153` / `100.44` | `0.693` (`70/101`) / `75` / `49.24` | `28.8%` (`44/153`) | `-12200 / -500 / 89050` (`49/79` neg) | — |

**Activity False-Positive Origin (Stage 1 RF Strategy B):** False-positive rate on negative windows is `6.1%` during `Walking` (`242/3980`), versus **`19.5%` in `Stand` (`265/1360`), `20.3%` in `Sit-to-Stand` (`64/315`), `22.7%` in `Turn Right` (`155/684`), and `23.5%` in `Turn Left` (`226/960`)**.

### 3.3 Priority 4 — Selective vs. Full-Universe Window Metrics

| Run / Strategy | Coverage (%) | Positives Abstained (`/2,336`) | Selective F1 (Covered) | **Full-Universe F1** | **Full-Universe Recall** |
|---|---:|---:|---:|---:|---:|
| `Stage 1 RF` / `B` | `100.00%` | `0` (`0.0%`) | `0.6257` | **`0.6257`** | **`0.6605`** |
| `Stage 1 RF` / `D` | `78.55%` | `537` (`23.0%`) | `0.7098` | `0.6177` | `0.5475` |
| `Hier RF` / `C` | `100.00%` | `0` (`0.0%`) | `0.6182` | `0.6182` | `0.6759` |
| `Hier RF` / `C+D` | `82.79%` | `412` (`17.6%`) | `0.6987` | **`0.6334`** | `0.5985` |
| `AnkleR RF` / `B` | `97.14%` | `0` (`0.0%`) | `0.6818` | **`0.6818`** | **`0.7954`** |
| `AnkleR RF` / `D` | `76.97%` | `568` (`24.3%`) | `0.7567` | `0.6638` | `0.6571` |
| `AnkleL Gyro RF` / `B` | `96.94%` | `56` (`2.4%`) | `0.6140` | `0.6081` | `0.7491` |
| `AnkleL Gyro RF` / `D` | `78.70%` | `613` (`26.2%`) | `0.6738` | `0.5881` | `0.6070` |

### 3.4 Priority 5 — Calibration, End-to-End Latency, Peak Memory & Complete Hierarchical Size

- **Pooled Calibration (Covered Windows):**
  - `Stage 1 LR (B)`: `Brier = 0.15154`, `ECE(10) = 0.09671`
  - `Stage 1 RF (B)`: `Brier = 0.11403`, `ECE(10) = 0.03157` (`D`: `Brier = 0.09697`, `ECE = 0.02241`; `[0.9, 1.0]` bin `n=10` has `conf=0.911`, `acc=0.500`)
  - `Hier RF (C)`: `Brier = 0.11098`, `ECE(10) = 0.01667` (`C+D`: `Brier = 0.09793`, `ECE = 0.01422`; `[0.9, 1.0]` bin `n=13` has `conf=0.914`, `acc=0.462`)
  - `AnkleR RF (B)`: `Brier = 0.11215`, `ECE(10) = 0.03842` (`D`: `Brier = 0.09285`, `ECE = 0.04564`)
  - `Fold 1 Raw vs. Platt Check (300-tree RF, Subject 1)`: Raw `Brier = 0.31062, ECE = 0.35514` → Platt `Brier = 0.26528, ECE = 0.30648` (Platt improves Subject 1 calibration, though inter-subject shift remains large).
- **End-to-End Latency & Memory (`task-226`, Fold 1 & full cohort):**
  - Batch window+quality+feature prep (`10,599 × 402`): `9.94 s` (`0.938 ms/win`); **Peak RSS Working Set = `1,723.7 MB`**.
  - **Single-window `score_windows + extract_window_features` latency (`50` repeats):** `mean = 9.171 ms`, `p95 = 9.820 ms`.
  - **Single-window 300-tree RF inference (`n_jobs=1`):** Live DataFrame pipeline `mean = 23.94 ms` (`p95 = 26.69 ms`), pure NumPy `clf` `mean = 20.58 ms` (`p95 = 22.84 ms`); logged Stage 1 `run_metadata.json` latency was `54.15 ms` (`p95 = 69.17 ms`). Combined end-to-end single-window latency is **`33.1–63.3 ms`** (`> 3×` over `<10 ms` target).
  - **True 7-Tier Hierarchical Storage Size (Fold 1, `120` trees):** **`37.447 MB`** (`all_4_imus`: `4.370`, `ankles_and_back`: `4.415`, `dual_ankle`: `4.755`, `ankleL_only`: `5.478`, `ankleR_only`: `5.515`, `back_only`: `5.867`, `wrist_only`: `7.047 MB`), **8.6× larger** than the `4.37 MB` reported in `run_metadata.json`.

---

## 4. Corrected or Disputed Findings (Antigravity 1 Summary vs. Audit)

1. **Disputed — "Complete-case filtering collapses under realistic 100 ms BLE bursts (0.0%), whereas Trust Gate / Hierarchical Routing solve this":**
   - While Strategy A genuinely collapses (`0.0%` coverage) when `20%` Markov bursts hit 4 IMUs, **Hierarchical Routing (Strategy C/C+D) was never tested under Markov bursts**, and **the synthetic stress runs trained on corrupted data (`10,599/10,599` windows corrupted across train & test)** while `empirical_replay` leaked held-out subjects' own dropout templates.
2. **Disputed — "AURC (`0.099`, `0.117`, `0.136`) quantifies Risk–Coverage across strategies":**
   - Those numbers are identical across strategies A/B/D and C/C+D due to a calculation bug and contradict the curves drawn in `5_Reliability_Results.py`.
3. **Disputed / Qualified — "`ankleR_only` (`0.757` F1) outperforms `all_4_imus` (`0.710` F1)":**
   - True only for **selective F1 at lower coverage (`77.0%` vs. `78.5%`)** and with mismatched tree counts (`120` vs. `300`). On **full-universe F1**, `ankleR` Strategy D (`0.664`) actually underperforms `ankleR` Strategy B (`0.682`), and participant-level Wilcoxon tests (`n=16`) show no significant F1 difference between `ankleR` and `all_4_imus` (`p = 0.2805` under Strategy D; `p = 0.8203` under Strategy B).
4. **Disputed — "Trust Gate suppresses false alarms nearly by half (`70.90 FA/hr`)":**
   - `70.90 FA/hr` (>1 false alarm per minute) remains clinically high and drops to `36.11 FA/hr` simply by requiring `>= 2` consecutive windows (`min_ep=2.5 s`) instead of `1.0 s`, even before addressing `Stand`/`Turn` false positives.
5. **Disputed — "Stage 1 RF XAI computed on Stage 1 RF":**
   - `stage1_random_forest_all_4_imus/permutation_importance.csv` was generated by `run_permutation_importance.py` using **`120` trees and `inner_cv=3`**, not Stage 1's `300`-tree RF.

---

## 5. Statistical Validity Assessment

- **Small Positive Sample (`n = 16` of `22`):** Six participants (`6, 7, 8, 10, 14, 18`) have `0` FoG episodes; all F1, PR-AUC, and Event Recall Wilcoxon comparisons operate on `n = 16` paired subjects, yielding low statistical power.
- **Selective Metrics vs. Coverage Shift:** Across `Stage 1 RF B` vs. `D`, window F1 (`p = 0.6378`), PR-AUC (`p = 0.8999`), and balanced accuracy (`p = 0.1439`) are **not statistically significant** at subject level, while `event_recall` drops significantly (`p = 0.0431`) alongside `-19.95%` median coverage (`p < 0.0001`).
- **Coverage Gain in `Stage 2 C+D` vs. `Stage 1 D` (`p = 0.0392`, `n = 22`):** Inspection of per-subject shifts shows the largest positive driver is **Subject 17** (`11.63% → 93.80%`, `+82.17%`), where fallback detected only `1/5` GT episodes (`F1 = 0.0952`), while Subject 11 *lost* `-11.38%` coverage (`80.80% → 69.42%`) partly because Stage 2 used `120` trees / `3` inner CV folds instead of `300` / `5`.
- **Window Autocorrelation & Unadjusted Multiplicity:** Overlapping `75%` windows (`0.5 s` stride) inflate pooled sample counts (`10,599` windows from `101` episodes), and Table 4 reports uncorrected p-values across multiple comparisons. Participant-level summaries and effect sizes must remain primary.

---

## 6. Remaining Methodological Limitations

1. **Natural Macro-Outage Regime:** Natural `sensor_data.csv` retains `0` short gaps (`<= 100 ms`)—only `10.52–77.62 s` outages—so short-gap interpolation effectiveness can only be demonstrated on synthetic stress tests, and the exact relation to Borzì et al. (2026)'s `< 100 ms` claim requires verifying the full *Scientific Data* article / `CristianTuretta/FoG-STAR`.
2. **`Akinesia` Predominance (`68.95%` of FoG samples):** Likely drives the `19.5%` Stand and `22.7–23.5%` Turn false-positive rates because static/low-motion pauses resemble akinesia.
3. **Structured Lab Cohort (`n = 22`):** Seven scripted mobility tasks (`~1.52 h`); does not establish free-living generalization, prospective safety, or clinical effectiveness.
4. **Protocol Difference vs. FoG-STAR Reference:** FoG-Trust uses `22`-subject LOSO rather than the original paper's reported `11/5/6` split (`[VERIFY FULL TEXT]`).

---

## 7. Exact Code Locations Requiring Correction (Developer Action List)

1. **`src/fogtrust/evaluation/cross_validation.py` L350–356 & `src/fogtrust/evaluation/coverage_risk.py` L14–69:** Fix identical AURC across strategies; pass per-window `decision_threshold` array; compare confidence-only vs. 2D trust score ranking; store `decision_threshold` per window in `window_predictions.csv`; overlay discrete `(cov, selective_error)` points.
2. **`app/pages/5_Reliability_Results.py` L66–88 & L160–187:** Stop replacing `rc_df`'s recomputed AURC with mismatched `saved_aurc_map`; align `compute_risk_coverage_curve` with exact per-window thresholds; pass fold-specific `quality_abstention_threshold` to 3-track replay; warn or replay synthetic masks on `stage2_synthetic_*` runs.
3. **`src/fogtrust/robustness/strategies.py` L101 & `src/fogtrust/models/train.py` L164:** Decouple `q_scores < q_thr` from `QUALITY_INSUFFICIENT`'s hardcoded `55.0` (keep `~enough_channels` structural guard separate), or constrain search grid to valid thresholds.
4. **`scripts/run_stage2_experiments.py` L162–191, `app/pages/4_Missing_Data_Lab.py` L112–120 & `src/fogtrust/evaluation/cross_validation.py`:** Apply synthetic Markov & empirical replay strictly to held-out `test_idx` inside LOSO folds; exclude `held_out_subject` from empirical `df_mask_pool`.
5. **`src/fogtrust/robustness/synthetic_dropout.py` L34, `src/fogtrust/data/audit.py` L229 & `src/fogtrust/quality/availability.py` L46:** Track all 6 channels per IMU position to capture partial-axis (`ankleR`, `back`, `wrist`) and single-modality (`acc` vs. `gyro`) dropouts.
6. **`src/fogtrust/features/extract.py` L57–60, L240–252:** Emit `np.nan` (not `0.0`) for `freeze_index`, `freeze_power`, and `loco_power` when `valid_frac < 0.75` and `fill_unavailable is None`; test gravity-removed dynamic `acc` features.
7. **`src/fogtrust/evaluation/event_metrics.py` L160–163, L206–220, L317, L324:** Report causal detection latency (`first overlapping FOG window_end_ms - gt_start_ms`), evaluate `min_consecutive_fog_windows` persistence, preserve true `dropout_overlap_fraction` on `DETECTED` episodes, and allow multi-run bridging.
8. **`src/fogtrust/robustness/hierarchical_routing.py` L57–65, L155–167, L204:** Train each tier specialist only on `tier_avail_masks[tier.name][train_idx]`, pass `quality_scores_train`, reorder tiers empirically (`ankleR` ahead of `ankleL`), write `decision_threshold` to `fold_thresholds.csv`, and report **total** 7-tier model size (`37.45 MB` vs. Tier 1 `4.37 MB`).
9. **`scripts/run_stage2_experiments.py`, `scripts/run_permutation_importance.py`, `src/fogtrust/reporting/export.py` L252, `configs/experiments.yaml`:** Unify Stage 1/Stage 2 hyperparameters (`n_estimators`, `inner_cv_splits`) from YAML and serialize the *actual* `ModelConfig`/`QualityConfig` objects into `run_metadata.json`.
10. **`src/fogtrust/evaluation/classification.py`, `src/fogtrust/models/predict.py`, `src/fogtrust/models/baseline.py`:** Add Brier Score, 10-bin ECE, raw-vs-Platt metrics, single-window feature+NumPy inference latency, peak RSS logging, and optional fast baseline (`HistGradientBoostingClassifier` / pruned RF) to hit `<10 ms`.
11. **`pyproject.toml` & `requirements.txt`:** Add missing `requests` dependency used by `scripts/download_fog_star.py`, and initialize a Git repository (`git init`) to track all audit fixes.

---

## 8. Recommended Next Experiments (After Code Fixes)

1. **`EXP-R1` (Unified Clean Baseline + Calibration + Fast Inference):** Re-run Stage 1 (`Dummy`, `LR`, `RF`, plus `HistGradientBoostingClassifier` native-`NaN`) with unified config, corrected AURC, fixed `q_thr` & Freeze Index `NaN`, causal event delay, `min_consecutive_windows >= 2` persistence comparison, Brier/ECE, and NumPy end-to-end latency profiling.
2. **`EXP-R2 (Clean Hierarchical Routing & Synthetic Stress Isolation):** Re-run single-sensor ablations + fixed Hierarchical Routing (`ankleR` priority, available-row specialist training) and evaluate Strategies A, B, D, **C, and C+D** under **test-fold-only** Markov bursts (`100–1000 ms`) and leak-free empirical replay.
3. **`EXP-R3 (Sensitivity & Error Stratification):** Run `fog_fraction_threshold` sensitivity (`0.10`, `0.25`, `0.50`), event overlap sensitivity (`0.1`, `0.3`), activity/task false-positive breakdown (`Stand` vs `Turn` vs `Walk`), and post-hoc correlation against `clinical_data.csv`.
4. **`EXP-R4 (XAI Alignment):** Re-run `run_permutation_importance.py` matching the exact final model hyperparameters (`n_estimators`) and re-compile `research_report_draft.md` and `supervisor_one_pager.md`.

---

## 9. Approval Status for Thesis and Professor Outreach

- **Thesis Results & Chapters 6–7 Approval:** **NOT APPROVED (`HOLD`).** Do not draft or freeze final thesis quantitative results until `EXP-R1`–`EXP-R4` resolve Priorities 1–5.
- **Supervisor Outreach (`docs/supervisor_one_pager.md`, `docs/professor_outreach_templates.md`):** **NOT APPROVED (`HOLD`).** Sending the current 1-pager exposes identical AURC columns (`0.099` / `0.117` / `0.136`), uncontextualized `70–171 FA/hr` false alarms, `54.15 ms` RF latency alongside unmet `<10 ms` claims, and confounded synthetic stress results. Once `EXP-R1`–`EXP-R4` pass independent audit, an updated, defensible outreach package can be cleared immediately.
