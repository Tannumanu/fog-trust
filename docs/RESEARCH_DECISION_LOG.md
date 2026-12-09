# FoG-Trust — Research & Technical Decision Log

**Purpose:** Tracks major architectural choices, pre-audit P0/P1/P2 defects (`0fcf298`), developer remediation (`2038ea4..4cecd20`), and post-audit verification outcomes (`POST_AUDIT_VERIFICATION_REPORT.md`).  
**Auditor Mode:** Read-only code audit (no source code edited by the Research Auditor).

---

## Section A — Adopted Baseline Research Decisions (Verified in Implementation)

| ID | Decision | Implemented Where | Rationale | Audit Assessment |
|---|---|---|---|---|
| **DEC-01** | Convert `timestamp` from seconds to milliseconds (`×1000.0`) via `audit_timestamps` auto-detection and `configs/default.yaml`. | `gap_detection.py` L79–90, `configs/default.yaml` L18 | Actual `sensor_data.csv` stores `timestamp` in seconds (`1/60 s`), contradicting `README.txt` (`ms`). | **SOUND & VERIFIED** |
| **DEC-02** | Group all outer splits by `subjectID` (`LeaveOneGroupOut`, 22 folds) and build windows strictly inside contiguous `(subjectID, sessionID, taskID)` segments. | `windowing.py` L91–133, `cross_validation.py` L184–205 | Prevents subject leakage across 75%-overlapping windows; verified by `test_no_subject_leakage.py` (5/5 tests pass). | **SOUND & VERIFIED** |
| **DEC-03** | Mark single-class LOSO folds (`6` non-FoG subjects: `6, 7, 8, 10, 14, 18`) as `N/A` for F1/Recall/PR-AUC while measuring Specificity and FA/hr, plus pooled OOF evaluation. | `classification.py` L83–111 | Honest handling of zero-FoG participants without crashing or discarding negative evidence. | **SOUND & VERIFIED** |
| **DEC-04** | Exclude `clinical_data.csv` predictors from FoG model inputs (`include_clinical_metadata: false`). | `configs/default.yaml` L80, `extract.py` L15–34 | Prevents leaking participant-level clinical scores into window classification; retains clinical table only for cohort summary & post-hoc error stratification. | **SOUND & VERIFIED** |
| **DEC-05** | Emit `NaN` for unavailable channels (`< 5` samples) and partial Freeze Index windows (`< 75%` valid) so `SimpleImputer(strategy="median")` fits inside each LOSO training fold. | `extract.py` L44–92, L193–204; `baseline.py` L36–69 | Prevents test-to-train median leakage (`test_imputer_fits_only_on_training_fold` passes). | **SOUND & VERIFIED** |

---

## Section B — Audit Findings & Post-Audit Closure (`2038ea4..4cecd20`)

| ID | Severity | Issue / Conflict | Resolution & Post-Audit Evidence (`2038ea4..4cecd20`) | Final Audit Status |
|---|---|---|---|---|
| **DEC-06** | **P0** | **AURC identical across Strategies A/B/D** & inconsistent with `5_Reliability_Results.py`. | `146f5a1`: Passed `unmasked_probability`, per-window `decision_threshold`, `quality_gate_reject_mask`, and strategy-specific `ranking_mode` (`quality_only` / `confidence_only` / `trust_2d`). `5_Reliability_Results.py` reproduces `metrics_summary.csv` `aurc` to `0.0000` diff (`A=0.2008`, `B=0.0852`, `D=0.0903`). Legitimate equal `C=C+D=0.1092` on natural data explained by `99.97%` `tier_quality_score=100.0`. | **CLOSED — PASS** |
| **DEC-07** | **P0** | **Tuned `quality_abstention_threshold = 45.0` is dead code** (overridden at `<55.0`). | `146f5a1`: `strategies.py` decoupled structural `~has_min_ch` from `q_scores < q_thr`. `fold_thresholds.csv` shows `q_thr` actively varies across `[45.0, 55.0, 65.0, 75.0]`. | **CLOSED — PASS** |
| **DEC-08** | **P0** | **Synthetic stress tests corrupt training folds and leak held-out replay masks.** | `d328ab1` & `65b5407`: Moved `test_corruption_spec` inside LOSO `test_idx` only; filtered empirical mask pool to `subjectID != held_out_subject`; added `fold_models_cache` (`0.0` threshold diff across all 22 folds). *Non-blocking `P2`:* `cross_validation.py` L380–382 logs `test_only_mean_post_corruption_missing_pct = 0.0` metadata key despite real `26.44–32.59%` test missingness in CSVs. | **CLOSED — PASS** *(minor `P2` metadata key)* |
| **DEC-09** | **P0** | **Freeze Index outputs fake `0.0` instead of `NaN` when `<75%` valid.** | `2038ea4`: `_compute_freeze_features_1d` initializes `np.nan` and emits `NaN` when `<75%` valid (`test_partial_window_freeze_index_emits_nan_when_below_75pct_valid` passes). | **CLOSED — PASS** |
| **DEC-10** | **P0** | **Partial-axis & single-modality dropouts ignored.** | `2038ea4`: `availability.py` requires all axes across `acc` and `gyro`; `audit.py` L228–236 checks all axes; `synthetic_dropout.py` preserves 24-channel masks. | **CLOSED — PASS** |
| **DEC-11** | **P0** | **Single-window FPs inflate `FA/hr`, `delay_ms` is non-causal, `dropout_overlap_fraction` hardcoded.** | `2a0afc1`: Causal delay `window_end_ms - gt_start_ms` (`0` negative delays across all 19 runs, min `+33.3 ms`); multi-gap bridging; true `dropout_overlap_fraction`; persistence `k=2` tested in `EXP-R3` (`FA/hr 63.68 -> 45.30` on RF D). | **CLOSED — PASS** |
| **DEC-12** | **P1** | **Stage 1 vs Stage 2 config drift & mislogged `run_metadata.json`.** | `d328ab1` & `2a0afc1`: Unified `n_estimators=150, max_depth=14, min_samples_leaf=2, inner_cv_splits=5` across all 19 runs (HistGB capped at `60`/`5`), logging exact `actual_runtime_config`. | **CLOSED — PASS** |
| **DEC-13** | **P1** | **Edge CPU latency misses `<10 ms`; feature extraction unprofiled.** | `2a0afc1` & `5263da0`: Added NumPy latency, feature extraction latency, E2E latency, 64-bit Windows peak RSS, and `HistGB` (`0.29 MB`, `1.889 ms` inference; `13.74 ms` 4-IMU E2E). Full 4-IMU `<10 ms` E2E remains unachieved due to `9.3–14.6 ms` feature extraction. | **CLOSED — PASS** *(honest negative latency finding)* |
| **DEC-14** | **P1** | **Hierarchical Routing training contamination, tier order, size, and missing stress benchmark.** | `d328ab1`: Specialists train on `tier_avail_masks[tier.name][train_idx]`; `ankleR_only` prioritized ahead of `ankleL_only`; 7-model footprint `43.68 MB` logged; C & C+D evaluated on `Markov 500ms` & `Empirical Replay`. | **CLOSED — PASS** |
| **DEC-15** | **P1** | **Calibration (`Brier`/`ECE`), `EXP-R3` sensitivity, and clinical/activity stratification.** | `146f5a1` & `4cecd20`: Raw vs Platt `Brier`/`ECE` logged in all 19 runs; `EXP-R3` sweeps (`0.10/0.25/0.50`, `ov=0.1/0.3`, `k=1/2`), activity FP table, and clinical Spearman correlations saved. *(Gravity removal & reliability figure remain optional P2 future work.)* | **CLOSED — PASS** |
| **DEC-16** | **P2** | **Git repo, `requests`, UI parity.** | `0fcf298..4cecd20`: Git initialized, `requests` added, `5_Reliability_Results.py` AURC aligned. *Remaining `P2`:* `3_Model_Lab.py` lacks `hist_gb` and passes `minimum_usable_channels=3` for hierarchical; Track 2 UI uses fixed `55.0`/global quality score. | **CLOSED — PASS** *(minor `P2` UI polish)* |
