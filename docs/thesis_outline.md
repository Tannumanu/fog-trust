# FoG-Trust — Thesis & Supervisor Report Structure

This working outline maps FoG-Trust experiments (`v1.0.0`, baseline `540e5a4`) directly into an academic research report / Master's thesis sample ready for prospective supervisor review. Figures (`docs/figures/fig1..4.png`), tables (`Tables 1–6`), literature verdicts (`Refs [1]–[9]`), and claim traceability (`CE-01`–`CE-36`) are populated exclusively from verified runs and [CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md).

## Proposed Sections & Required Evidence

### Abstract (200–250 words)
- **Context:** Wearable IMU monitoring of Freezing of Gait (FoG) in Parkinson's disease suffers from Bluetooth Low Energy (BLE) packet loss.
- **Problem:** Forced classification silently masks degraded signals, while dropping corrupted windows introduces survivorship bias.
- **Method:** Quality-aware, failure-tolerant pipeline on FoG-STAR ($n=22$, 60 Hz, 4 IMUs) under participant-independent Leave-One-Subject-Out (LOSO) evaluation comparing bounded short-gap recovery, sensor-subset fallback, and a calibrated 2D Trust Gate (`GOOD`/`DEGRADED`/`INSUFFICIENT` $\times$ confidence).
- **Headline Metrics:** Report exact pooled & per-subject Window PR-AUC/F1, Event Sensitivity, False Alerts/Hour, Coverage %, Selective Error (AURC), and CPU single-window latency (all populated after final evaluation).

### 1. Introduction & Motivation
- Clinical problem of Freezing of Gait and episodic motor manifestation variability (*shuffling*, *trembling*, *akinesia*).
- Why silent sensor failures break real-world wearable AI.
- Explicit research questions (RQ1–RQ4) from `docs/research_question.md`.

### 2. Related Work & Focused Gap
- Summary of verified `Refs [1]–[9]` (`docs/LITERATURE_REVIEW_MATRIX.md`): FoG-STAR [1, 2], Demrozi WBAN [3] (`PARTIALLY VERIFIED`), Bächlin Freeze Index [4] (`PARTIALLY VERIFIED`), FOGSense [5], Cheng et al. [6] (`PARTIALLY VERIFIED`, `[VERIFY MAIN BODY ON VERSION OF RECORD]`), Geifman & El-Yaniv [7], Platt [8] (`PARTIALLY VERIFIED`), and Guo et al. [9].
- Precise research gap and novelty guardrails (`CE-32` `NOT SUPPORTED` vs. `CE-29`): multi-IMU BLE macro/burst co-failure, survivorship-bias-free fixed `10,599`-window Risk–Coverage benchmarking, and 3-state causal event attribution.

### 3. Dataset Audit & BLE Failure Anatomy (Table 1)
- Verified `sensor_data.csv` & `clinical_data.csv` statistics from `results/data_audit.json`.
- **Table 1:** Per-node missingness %, gap duration percentiles (`p50`, `p95`, `max`), cross-node Phi correlation matrix, and missingness conditioned on FoG vs. non-FoG.

### 4. Methodology
- Leakage-controlled LOSO cross-validation (`subjectID`-grouped).
- Windowing (2.0 s, 0.5 s stride, label fraction sensitivity `0.10`/`0.25`/`0.50`).
- Strategies A–D, empirical BLE dropout replay & Markov burst simulator, grouped sigmoid calibration, 3-state event reconstruction (`NO_FOG`, `FOG`, `UNCERTAIN_GAP`).

### 5. Experimental Results (Figures 1–4, Tables 2A–6)
- **Figure 1 & 3:** Synchronized 3-track Episode Replay case study (`raw vs. bridged` | `quality score` | `GT vs. 3-state prediction`) and FoG-STAR BLE co-failure anatomy (`fig1`, `fig3`).
- **Tables 2A & 2B & Table 5:** Fixed `10,599`-window LOSO benchmark across all `19` runs (natural loss & held-out-only Markov/Empirical stress), strictly pairing pooled metrics with `n <= 22` / `n = 16` paired Wilcoxon tests and `AURC` (`Figure 2`).
- **Table 3 & Figure 4A:** Missed-episode attribution (*Model Error* vs. *Sensor Loss*) stratified by *Shuffling* (`30`), *Trembling* (`35`), and *Akinesia* (`36`).
- **Tables 4A–4D (`EXP-R3`) & Table 6:** Window-labeling sensitivity (`0.10/0.25/0.50`), `k=2` persistence trade-off (`63.68 -> 45.30 FA/hr`), activity FP breakdown (`6,763` negative windows), exploratory clinical Spearman associations, and top held-out permutation features.
- **Figure 4B & Edge Profiling:** Model size (`0.29 MB` `HistGB` vs. `43.68 MB` 7-tier `Hier RF`), feature + inference + E2E CPU latency (`>10 ms` on 4-IMU, `CE-31`), and `ankleL_gyro` protocol comparison (`CE-13`).

### 6. Threats to Validity, Limitations & Conclusion
- Explicit separation of Internal, External, Construct, and Statistical Conclusion Validity ([THREATS_TO_VALIDITY.md](THREATS_TO_VALIDITY.md)), cohort/protocol scope (`docs/limitations.md`), `CE-01`–`CE-36` status register, and non-clinical prototype boundaries.
