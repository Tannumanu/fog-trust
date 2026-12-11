# FoG-Trust — Research Limitations & Threats to Validity

**Canonical Project Root:** `C:\C\Tanusri Gorai's major project\Project\`  
**Frozen Software Baseline:** `v1.0.0` (commit `d097d3a`; frozen scientific baseline `540e5a4`)  
**Traceability Anchor:** Phase 7 Claim-to-Evidence Ledger ([CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md), `CE-01`–`CE-36`) & Primary Literature Matrix ([LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md), `Refs [1]–[9]`)  
**Summary Charter:** Replaces high-level bullet summaries in [limitations.md](limitations.md) with a four-axis methodological threat taxonomy without minimizing negative, null, or unverified boundaries.

---

## Executive Scope Summary

| Required Threat Dimension (§7 Responsibility E) | Primary Validity Axis | Core Boundary in Frozen `v1.0.0` (`540e5a4`) | Ledger Anchors |
|---|---|---|---|
| **1. Dataset size & participant diversity** | External / Statistical | Single-center `N = 22` OFF-meds PD cohort; `6` subjects have `0` FoG (`n = 16` FoG-positive) | `CE-01`, `CE-02` |
| **2. Limited annotated FoG episodes** | External / Construct | `101` total episodes (`36` Akinesia, `35` Trembling, `30` Shuffling); mixed manifestations | `CE-02`, `CE-18` |
| **3. Participant-level generalization** | External / Internal | Inter-subject heterogeneity (`0–13` episodes/subj); cross-protocol mismatch vs. `11/5/6` CNN & `defog` | `CE-02`, `CE-13`, `CE-19` |
| **4. Class imbalance** | Construct | `19.55%` sample-level FoG (`64,327/329,027`); `22.04%` test windows (`2,336/10,599`) | `CE-02`, `CE-09` |
| **5. Natural missingness characteristics** | Internal / Construct | Zenodo v3.0 CSV retains `177` macro-outages (`10.52–77.62 s`, `0.0% <= 100 ms`), non-random FoG overlap (`17.69%` vs. `14.66%`), $\phi = 0.480$ | `CE-03`–`CE-05`, `CE-08` |
| **6. Synthetic sensor failure assumptions** | Internal / External | `Markov 100–1000 ms` parameters stress-swept rather than CSV-fitted; offline injection omits BLE stack dynamics; `run_metadata.json` stale `0.0` bug (`P2`) | `CE-06`–`CE-08`, `CE-33` |
| **7. Event-level evaluation limitations** | Construct / Internal | `10 fps` video rater precision; `0.5 s` stride quantizes causal delay (`>= +33.3 ms`); bounded `UNCERTAIN_GAP` bridging & `Model Error` vs. `Sensor Loss` split | `CE-16`–`CE-18` |
| **8. False alarm interpretation** | Construct / Internal | Sensitivity–`FA/hr` coupling (`63.68–176.59 FA/hr`); stance/turning mimicry (`15.6%–16.4%`); `k=2` lag trade-off; ambiguity FP event splitting | `CE-23`–`CE-25` |
| **9. Statistical power & multiple comparisons** | Statistical Conclusion | Underpowered F1 comparisons (`p = 0.2719`, `0.3942`); `27` Wilcoxon + `32` Spearman tests uncorrected; pooled vs. subject-level divergence | `CE-10`, `CE-11`, `CE-26`, `CE-27` |
| **10. Clinical interpretation limitations** | Construct / External | FoG monitoring != PD diagnosis (`0` controls); severity-confounded Spearman correlations; no closed-loop cueing safety proof | `CE-26`, `CE-32` |
| **11. Computational benchmarking limitations** | External / Construct | Host desktop Python CPU (`n_jobs = 1`), `10.19–22.84 ms` 4-IMU E2E (`CE-31` `NOT SUPPORTED`), `43.68 MB` 7-tier `Hier RF`, `1.73–3.15 GB` RSS; 3-ch `HistGB` `UNVERIFIED` | `CE-28`, `CE-31`, `CE-34` |
| **12. Offline evaluation vs. real-world deployment** | External / Internal | Scripted `7`-task lab sessions (`1.523` hrs) vs. unscripted daily home living (`Cheng 2026` external shift `[6]`), sensor re-donning, & live battery/BLE constraints | `CE-08`, `CE-28`, `CE-29` |

---

## 1. Internal Validity

Internal validity concerns whether observed differences across strategies (`A`, `B`, `C`, `D`, `C+D`), models (`Dummy`, `LR`, `RF`, `HistGB`), and failure stress regimes reflect genuine causal properties of the pipeline rather than experimental contamination, simulator artifacts, or post-processing bias.

### 1.1 Anti-Leakage Controls vs. Pre-Audit Contamination History
- **Frozen Mitigation Applied (`VERIFIED`, `CE-06`):** Outer `LeaveOneGroupOut` splits strictly by `subjectID`; contiguous-trial windowing (`build_windows_never_bridges_timestamp_jump`) never bridges session/task boundaries or timestamp jumps; `SimpleImputer(strategy="median")`, feature scalers, inner `5`-fold `StratifiedGroupKFold` Platt sigmoid calibrators (`CalibratedClassifierCV`), and operating thresholds (`decision_threshold`, `confidence_margin`, `quality_abstention_threshold`) are fit exclusively on outer training participants (`0.0` delta across all `22` `fold_thresholds.csv` vs. natural `RF`). Pre-audit runs containing quality/routing/leakage defects are quarantined in `results/archive_pre_audit_v0/` and explicitly refuted (`CE-30` `NOT SUPPORTED`).
- **Residual Threat (Donor-Pool Bound in Empirical Replay):** Because donor empirical replay excludes each fold's held-out subject (`subjectID != held_out_subject`), synthetic multi-node stress in fold $s$ draws exclusively from the macro-outage patterns present in the other `21` subjects. Consequently, fold-level dropout diversity remains bounded by observed lab outages rather than covering arbitrary real-world antenna attenuation patterns.

### 1.2 Non-Random Natural Missingness & Paper-to-CSV Regime Discrepancy
- **Natural Missingness Structure (`VERIFIED`, `CE-04`):** In the released Zenodo v3.0 `sensor_data.csv`, sample missingness is **not independent of motor state or body node**: any-channel missingness rises from `14.6623%` during non-FoG to `17.694%` during FoG, with `40.68%` of all `177` `NaN` gap runs overlapping active FoG and strong co-failure between `ankleL` and `back` ($\phi = 0.4799$, $P(\text{back missing} \mid \text{ankleL missing}) = 83.8\%$).
- **Documented Regime Divergence:** While Borzì et al. (`2026`) `[1]` Technical Validation prose reports mostly `<100 ms` isolated bursts (`3.1%–8.2%`) and multi-second gaps confined to `1–2` IMUs, our direct audit verifies that the released `sensor_data.csv` contains **`0.0% <= 100 ms`** (`min = 10.52 s`, `max = 77.62 s`) and `1.006%` simultaneous `3`-node dropouts (`3,310` rows). Therefore, natural window missingness (`15.20%` of test windows with `raw_missing_fraction > 0`; `4.46%` mean `raw_missing_fraction`) behaves strictly as prolonged node disconnection rather than short packet jitter (`CE-05`, `CE-08`).

### 1.3 Synthetic Failure Simulator Assumptions (`CE-07`, `CE-08`, `CE-33`)
- **Stress-Swept Markov Parameters Instead of Empirical Fitting:** Because released `sensor_data.csv` contains zero gaps $\le 100\text{ ms}$, two-state Markov burst runs (`100`, `250`, `500`, `1000 ms`, `20%` target rate, `80%` `ankleL–back` coupling) test parameterized stress assumptions rather than empirically fitted sub-second BLE dropout distributions from raw Thingy:52 radio logs (`CE-08` `PARTIALLY VERIFIED`).
- **Idealized Offline Corruption Model:** Masking `NaN` blocks into pre-segmented held-out copies cannot replicate live BLE GATT connection supervision timeouts, out-of-order retransmission queues, variable packet latency, or inter-IMU clock drift (`~2–5 ms` in `[1, 3]`).
- **Frozen Telemetry Logging Bug (`CE-33` `NOT SUPPORTED`):** As documented in `POST_AUDIT_VERIFICATION_REPORT.md` §5.1, `run_metadata.json` in frozen `v1.0.0` logs `test_only_mean_post_corruption_missing_pct = 0.0` due to a missing lookup key. All valid post-audit reporting therefore reads actual corrupted test-window missingness directly from `window_predictions.csv` (`26.44%–26.76%` mean `raw_missing_fraction` across `Markov 100–1000 ms` affecting `95.50%–100.00%` of windows; `32.59%` mean affecting `90.57%` / `9,599/10,599` windows under `Empirical Replay`).

### 1.4 Ambiguity Abstention Event-Splitting Confound (`CE-23`, `CE-24`)
- **Mechanistic False-Alarm Artifact:** Abstaining on borderline frames (`ABSTAINED — AMBIGUOUS MOTION`) improves calibrated specificity (`RF D` `0.9202` vs. `B` `0.8809`, `p = 0.0012`), **but on high-false-positive models it splits single long false-positive episodes across `> 2,000 ms` uncertain gaps into disjoint false alerts**. This raises event-level false counts under gating (`LogisticRegression` `178 -> 250` FP = `164.12 FA/hr`; `Hier Markov 500ms` `C` `259` -> `C+D` `269` false events = `176.59 FA/hr`). Thus, ambiguity abstention without temporal persistence can unintentionally worsen false-alarm event frequency even while window specificity increases.

---

## 2. External Validity

External validity bounds how faithfully findings from `FoG-STAR` generalize to new Parkinson's cohorts, ambulatory environments, sensor configurations, and edge hardware platforms.

### 2.1 Small Single-Center Cohort & Inter-Subject Heterogeneity (`CE-01`, `CE-02`)
- **Sample Composition:** `FoG-STAR` (`[1]`) comprises only `$N = 22$` participants recruited at a single clinical center, all tested exclusively in the **OFF-medication condition** (`Levodopa` withheld, `0` healthy controls, `~1.523` total recording hours).
- **Zero-FoG Subjects & Episode Skew:** Six of `22` participants (`[6, 7, 8, 10, 14, 18]`) contribute `0` FoG episodes, leaving only `n = 16` FoG-positive folds for sensitivity, `F1`, `PR-AUC`, and `event_recall`. Even among FoG-positive subjects, episode counts range from `1` (`Subjects 5, 16`) to `12–13` (`Subjects 9, 2`). Generalization to ON-medication gait, mild early-stage PD, or atypical parkinsonism is unestablished.

### 2.2 Limited Episode Count & Asymmetric Manifestation Recall (`CE-02`, `CE-18`)
- **Episode Corpus Boundaries:** The entire benchmark spans `101` clinician consensus episodes (`min = 0.6 s`, `median = 5.3 s`, `max = 108.68 s`; `Akinesia = 36`, `Trembling = 35`, `Shuffling = 30`), with `[1]` Table 9 reporting `6` episodes exhibiting mixed multi-manifestation segments (`110` sub-segments total).
- **Low Sensitivity to *Shuffling* (`CE-18`):** Across post-audit runs, *Akinesia* (`97.2%–100.0%` natural recall) and *Trembling* (`77.1%–91.4%`) are well detected, whereas *Shuffling* (`30` episodes) yields persistently low event recall (`53.3%` on natural `RF D` and `Hier C+D`; `63.3%` on `HistGB D`; `66.7%` under Empirical Replay `Hier C+D`). Because home-dwelling patients frequently experience brief shuffling hesitations without overt akinetic blocks, cohort performance could shift substantially under different manifestation mixtures.

### 2.3 Structured Laboratory Protocol vs. Unsupervised Free-Living (`CE-25`, `CE-29`)
- **Controlled Task Bias:** FoG-STAR's `106` trials capture seven structured clinical tasks (`Timed Up-and-Go`, `360°` turns, dual-tasking, doorway/obstacle walk) under researcher supervision (`1.523` hours total). Free-living daily monitoring introduces unscripted posture transitions, household chores, prolonged sitting, non-PD gait perturbations, and IMU strap re-wearing misalignment (`rotation/axis` drift) absent from FoG-STAR.
- **Confirmed Cross-Cohort External Fragility (`Ref [6]`):** Cheng et al. (`2026`) `[6]` (`PARTIALLY VERIFIED` abstract + `MOESM4_ESM.docx`; `[VERIFY MAIN BODY ON VERSION OF RECORD]`) explicitly demonstrates that even leakage-controlled LOSO models transfer poorly from laboratory to home cohorts (`Daphnet` `AUROC 0.84` -> `TLVMC defog` home `0.61`), while fixed probability thresholds collapse completely (`sensitivity 0.001–0.136` at threshold `0.5`) without local target recalibration. Because FoG-Trust evaluates solely within `FoG-STAR`, cross-dataset transferability remains untested.

### 2.4 Protocol Non-Equivalence Against Reference Studies (`CE-13`)
- **Fixed Split vs. LOSO & Differing Architectures:** Borzì et al. (`2025`, `2026`) `[1, 2]` evaluate `RF` (with training-split `SMOTE`) and `1D-CNN` (`AUC 0.912 ± 0.019`) using a fixed **`11` train / `5` validation / `6` test** participant partition, whereas Soumma et al. (`2025`) `[5]` evaluate `4 s` `GASF-CNN` under `70/10/20%` shuffled-subject `tdcsfog` splits with `50%/0%` `DHWT` FoG oversampling. FoG-Trust's `ankleL_gyro` benchmark (`RF D F1 = 0.6706`, `83/101` events) uses `22`-fold LOSO on an un-resampled window universe (`CE-13` `PARTIALLY VERIFIED`), so cross-paper numeric differences conflate split design, class balancing, and classifier family.

### 2.5 Offline Desktop CPU vs. Embedded Wearable Deployment (`CE-28`, `CE-31`, `CE-34`)
- **Host Compute Environment:** Latency and memory figures (`1.889 ms` NumPy / `6.7693 ms` DF wrapper `HistGB`; `12.0002 ms` / `14.5977 ms` `RF`; `9.31–12.08 ms` clean `4-IMU` feature extraction; `1,727.6–3,151.5 MB` peak RSS) were measured in single-threaded (`n_jobs = 1`) host Python/NumPy CPU processes, **not** on low-power ARM Cortex-M microcontrollers, smartwatches, or Android BLE background services.
- **Refuted Sub-`10 ms` `4-IMU` Hypothesis (`CE-31` `NOT SUPPORTED`):** No `4-IMU` pipeline achieves `< 10 ms` E2E execution (`10.1934 ms` `LR`, `13.7365 ms` `HistGB`, `22.1923 ms` `RF`, `22.8406 ms` `Hier RF`), and the `7`-tier hierarchical ensemble occupies `43.68 MB` (`45,796,991 B`) on disk—exceeding typical MCU flash budgets. The `3`-channel `ankleL_gyro + HistGB` `< 10 ms` configuration remains an untested hypothesis (`CE-34` `UNVERIFIED`).

---

## 3. Construct Validity

Construct validity examines whether FoG-Trust's numerical proxies—window labels, signal-quality heuristics, calibration errors, counterfactual `AURC`, and 3-state event metrics—faithfully represent the underlying clinical and engineering constructs.

### 3.1 Class Imbalance & Window Label Discretization (`CE-02`, `CE-15`)
- **Imbalanced Base Rates:** FoG accounts for `19.5507%` of raw samples (`64,327/329,027`) and `22.04%` of fixed LOSO windows (`2,336/10,599`; `DummyClassifier` `PR-AUC = 0.2204`). Threshold-dependent metrics (`F1`, precision) vary strongly with operating threshold calibration, whereas `AUROC` (`0.857–0.910`) can look optimistic when true negatives dominate (`8,263/10,599` negative windows).
- **Window Threshold Sensitivity (`CE-15`):** Default `2.0 s` windows are labeled positive when `fog_fraction >= 0.25`. While `EXP-R3` sensitivity checks on natural `4-IMU RF D` show stable performance across `0.10 / 0.25 / 0.50` (`F1 = 0.6904 / 0.7074 / 0.7206`, `FA/hr = 68.93 / 63.68 / 66.30`), this sweep was not replicated across `HistGB`, `Hier C+D`, or `Empirical Replay`, and boundary window quantization inevitably induces small onset rounding errors (`min` episode `0.6 s` vs. `2.0 s` window width).

### 3.2 Heuristic Signal-Quality Construct & Coverage–Missingness Definitions (`CE-03`, `CE-05`, `CE-21`, `CE-22`)
- **Proxy Limitation of `sensor_quality_score`:** The `0–100` quality score aggregates packet completeness, usable channels (`minimum_usable_channels = 6`), interior gap continuity, and non-interpolated purity. It does **not** detect sensor saturation/clipping, strap looseness, electromagnetic interference, or upside-down mounting when values remain numerically finite (`non-NaN`). Furthermore, blending completeness with confidence `50/50` in `trust_2d` slightly reduces continuous ranking precision relative to pure confidence on mildly corrupted natural data (`RF AURC 0.0903 D` vs. `0.0852 B`).
- **Distinguishing Window Mean Missingness from Affected Window Prevalence (`CE-03`, `CE-05`, `CE-07`):** Averaging `raw_missing_fraction` (`4.46%` natural, `26.44%–32.59%` synthetic) measures fraction of missing channel-samples per window, **not** the proportion of windows touched by any dropout (`15.20%` [`1,611/10,599`] natural; `90.57%–100.00%` synthetic) or rejected by `Strategy D`'s fold quality gate (`248/10,599 = 2.34%` natural dropout abstentions leaving `97.66%` quality pass). Confusing these metrics distorts true operational failure exposure.
- **Counterfactual `AURC` vs. Discrete Operational Collapse (`CE-22` `PARTIALLY VERIFIED`):** Scalar `AURC` sweeps continuous confidence rankings over `10%–100%` of the unmasked window universe (`Geifman & El-Yaniv 2017` `[7]`). Under `Markov 100 ms` `Strategy A`, hard structural rejection drops realized coverage to **`0.00%`** (`0/101` episodes detected), yet the counterfactual continuous ranking curve still yields `AURC = 0.1614*`. `AURC` must therefore never be cited without the policy's discrete operational coverage.

### 3.3 Calibration Construct Boundaries (`CE-12`)
- **Brier vs. `10`-bin `ECE` Divergence:** Post-hoc Platt sigmoid scaling `[8]` lowers `10`-bin `ECE` `[9]` on primary natural `4-IMU` models (`LR 0.1458 -> 0.0963`, `RF D 0.0373 -> 0.0258`, `HistGB D 0.0333 -> 0.0294`, `Hier C+D 0.0443 -> 0.0258`), yet slightly **worsens raw Brier score on `4-IMU RF`** (`0.1140 -> 0.1168 B`, `0.0975 -> 0.1000 D`) and degrades both `ECE` (`0.0215 -> 0.0280`) and `Brier` (`0.0900 -> 0.0927`) on single-ankle `ankleR D`. Moreover, `Guo et al. (2017)` `[9]` warn that fixed-bin `ECE` depends on bin count (`M = 10` here vs. `15` in `[9]`) and can mask miscalibration in sparse confidence tail bins.

### 3.4 Event-Level Constructs, Causal Latency & False Alarm Interpretation (`CE-16`, `CE-17`, `CE-23`–`CE-25`)
- **Annotation Temporal Resolution & Stride Quantization:** `[1]` synced video annotations at `10 fps` (`100 ms` video frame quantization), while FoG-Trust evaluates discrete `0.5 s` (`500 ms`) window steps requiring `window_end_ms - gt_start_ms > 0 ms`. While eliminating non-causal negative lags (`min = +33.3 ms` across all `19` runs), median causal delays (`383.3–1083.3 ms` natural/gated) measure discrete algorithmic trigger timing without wireless buffer or cueing hardware latency (`CE-16`).
- **False Alarm Rate Construct (`FA/hr`) & Activity Mimicry (`CE-23`–`CE-25`):** High window `F1` conceals heavy false-alert exposure (`63.68 FA/hr` `RF D` vs. `93.22` `Hier C+D` vs. `107.66` `HistGB D` vs. `176.59` `Markov 500ms Hier C+D`). Because `Turn Left/Right` (`0.1619–0.1637` FP rate) and `Stand` (`0.1558`) kinematics mimic freezing arrest/trembling (`CE-25`, echoing `[2]`'s `46%` stance / `36%` turning findings), `FA/hr` denominators (`1.523` total hours vs. covered hours) and `k = 2` persistence sweeps (`63.68 -> 45.30 FA/hr` at `+200 ms` lag and `-4.95%` event recall, `CE-24`) remain essential. Conversely, eliminating `UNCERTAIN_SENSOR_LOSS` (`0/101` in `Hier C+D` vs. `29/101` in `4-IMU D`) still leaves `20/101` `MISSED_MODEL_ERROR` episodes (`CE-17`), showing signal recovery alone cannot fix classifier boundary failures.

### 3.5 Diagnostic Overreach Guardrail (`CE-32` `NOT SUPPORTED`)
- Event/window FoG classification across diagnosed PD patients (`0` healthy controls) measures **episode occurrence monitoring**, not clinical screening or diagnosis of Parkinson's disease. Software risk-gate abstention (`SENSOR DROPOUT`, `AMBIGUOUS MOTION`) cannot act as a patient-safety guarantee or fall-prevention medical device.

---

## 4. Statistical Conclusion Validity

Statistical conclusion validity governs whether sample sizes, hypothesis tests, effect aggregations, and cited literature probabilities support reliable inferences.

### 4.1 Small Sample Power ($N = 22$ / $n = 16$) (`CE-02`, `CE-11`, `CE-27`)
- **Power Constraints:** Participant-level paired tests span at most `n = 22` folds for coverage, specificity, and `FA/hr`, and **`n = 16`** FoG-positive participants for `F1`, `PR-AUC`, and `event_recall` (dropping to `n = 15` on incomplete clinical variables `h_y`, `fes-i`, `moca`, `disease_duration`). Medium true differences fail to reach statistical significance (`RF D vs B` `F1 +0.0410`, `p = 0.2719`; `ankleR_only D vs 4-IMU D` `F1 +0.0163`, `p = 0.3942` and `PR-AUC +0.0442`, `p = 0.0507`), meaning non-significant `p`-values must **never** be interpreted as proof of equivalence.

### 4.2 Unadjusted Multiple Hypothesis Testing (`CE-26`, `CE-27`)
- **Family-Wise Type I Error:** Table 5 reports **`27` paired Wilcoxon signed-rank comparisons** and Table 4D reports **`32` exploratory Spearman correlations** (`8` clinical scores × `4` metrics) without Bonferroni or Benjamini–Hochberg FDR correction. Borderline unadjusted results (`Hier C+D vs C` specificity `p = 0.0496`; `Markov 500ms Hier C+D vs D` event recall `p = 0.0418`; `RF D vs B` `FA/hr p = 0.0311`, `ev_rec p = 0.0180`; `fog_q -> spec p = 0.0297`; `pdq8 -> spec p = 0.0338`) risk false discovery and require confirmatory pre-registered validation.

### 4.3 Pooled vs. Participant-Level Aggregation Divergence (`CE-10`, `CE-11`, `CE-27`)
- **Unequal Cluster Weighting:** Pooled `10,599`-window and `/hr` metrics (`Tables 2A/2B`) weight participants proportionally to recording length and episode density (`Subject 2` has `13` episodes and `34,215` samples vs. `Subject 22` with `6,249` samples and `Subject 5` with `1` episode). Consequently:
  - `HistGB D` outperforms `RF D` on pooled `F1` (`0.7200` vs. `0.7074`) and `PR-AUC` (`0.7255` vs. `0.6531`), yet participant-level Wilcoxon tests show `HistGB D` performs significantly **worse** on coverage (`-4.8650%`, `p = 0.0103`), specificity (`-0.0580`, `p = 0.0055`), and `FA/hr` (`+36.2350`, `p = 0.0003`).
  - `ankleR_only D` leads pooled `F1` (`0.7597` vs. `4-IMU D` `0.7074`), yet participant-level `F1` difference is non-significant (`+0.0163`, `p = 0.3942`) while `FA/hr` worsens significantly (`+32.3750`, `p = 0.0176`).
  Always reporting pooled estimates alongside `n <= 22` / `n = 16` paired Wilcoxon outcomes prevents survivorship-weighted distortion.

### 4.4 Clinical Confounding & Citation Verification Limits (`CE-26`, `CE-35`, `CE-36`)
- **Severity Confounding:** Strong Spearman associations (`UPDRS-III -> specificity r = -0.6645, p = 0.0007`; `H&Y -> specificity r = -0.6436, p = 0.0016`; `H&Y -> event_recall r = +0.7156, p = 0.0027`) are purely observational: patients with advanced motor impairment exhibit slower, shuffling non-FoG gait and more frequent FoG bouts, inflating both detector triggering recall and non-FoG false positives.
- **External Record Boundaries:** Four literature items carry explicit incomplete-access boundaries rather than assumed perfection: IEEE/MIT-paywalled sources (`Demrozi 2023` `[3]`, `Bächlin 2010` `[4]`, `Platt 2000` `[8]`) remain `PARTIALLY VERIFIED`, `Cheng et al. (2026)` `[6]` remains `PARTIALLY VERIFIED` on Early Access preview (`[VERIFY MAIN BODY ON VERSION OF RECORD]`, `CE-35`), and prospective supervisor M.S. intake eligibility (`GKNU` `CE-36`) remains `UNVERIFIED` pending Phase 8 institutional verification.
