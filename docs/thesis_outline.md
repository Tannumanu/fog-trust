# FoG-Trust — Thesis & Supervisor Report Structure

This working outline maps FoG-Trust experiments directly into an academic research report / Master's thesis sample ready for prospective supervisor review. Figures and tables are populated exclusively from verified runs logged in `results/`.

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
- Summary of FoG-STAR (2026), FOGSense (2025), and Cheng et al. (2026).
- Precise research gap (empirical BLE burst dynamics, survivorship-bias-free Risk–Coverage benchmarking, 3-state event attribution).

### 3. Dataset Audit & BLE Failure Anatomy (Table 1)
- Verified `sensor_data.csv` & `clinical_data.csv` statistics from `results/data_audit.json`.
- **Table 1:** Per-node missingness %, gap duration percentiles (`p50`, `p95`, `max`), cross-node Phi correlation matrix, and missingness conditioned on FoG vs. non-FoG.

### 4. Methodology
- Leakage-controlled LOSO cross-validation (`subjectID`-grouped).
- Windowing (2.0 s, 0.5 s stride, label fraction sensitivity `0.10`/`0.25`/`0.50`).
- Strategies A–D, empirical BLE dropout replay & Markov burst simulator, grouped sigmoid calibration, 3-state event reconstruction (`NO_FOG`, `FOG`, `UNCERTAIN_GAP`).

### 5. Experimental Results (Figures 1–2, Tables 2–4)
- **Figure 1:** Synchronized 3-track Episode Replay case study (`raw vs. interpolated` | `sensor quality` | `expert vs. 3-state prediction`).
- **Table 2:** Fixed-universe LOSO benchmark across strategies (natural loss & synthetic burst stress), with 95% participant bootstrap CIs and paired Wilcoxon checks.
- **Figure 2:** Risk–Coverage curve (AURC) demonstrating selective error reduction.
- **Table 3:** Missed-episode attribution (*Model Error* vs. *Sensor Loss*) stratified by *Shuffling*, *Trembling*, and *Akinesia*.
- **Table 4:** Edge profiling (model size, feature + CPU latency) and protocol-aware comparison against the single-ankle reference.

### 6. Threats to Validity, Limitations & Conclusion
- Explicit discussion of cohort size ($n=22$), structured mobility tasks, parameter sensitivity, and non-clinical prototype scope (`docs/limitations.md`).
