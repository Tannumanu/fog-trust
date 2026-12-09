# Professor Outreach Framing Guide (Aligned & Honest)

> Use the core project summary below across all inquiries, and adjust only the final paragraph to match verified work of the specific professor. Never claim clinical validation, fall prevention, or that a professor works on Parkinson's FoG unless their published record supports it.

## Core Summary Paragraph (Consistent Across All Emails)

> I built **FoG-Trust**, an open-source, leakage-controlled research workbench for analyzing how wearable Bluetooth Low Energy (BLE) packet loss and prolonged sensor dropouts affect Freezing-of-Gait (FoG) monitoring in Parkinson's disease using the public **FoG-STAR** dataset ($n = 22$, 4 IMUs, 60 Hz). Rather than assuming clean streams or dropping corrupted windows, FoG-Trust audits empirical cross-node dropout coupling, benchmarks bounded short-gap recovery alongside hierarchical sensor-subset routing, and implements a two-dimensional Trust Gate (`Signal Quality` $\times$ `Grouped-Calibrated Confidence`) evaluated via Risk–Coverage curves (AURC) and three-state episode attribution.

---

## Tailored Emphasis Paragraphs (Highest-Fit Labs)

### 1. Chosun University — Prof. Lismer Andres Caceres-Najarro
- **Shared ground:** Multi-position wearable/smartphone gait analysis, sensor-placement effects, and compact low-latency inference.
- **Suggested angle:** Highlight the **sensor-position ablation** (`All 4 IMUs` vs. `Dual-Ankle` vs. `Single-Ankle` / `Back` / `Wrist`), hierarchical fallback when body-worn nodes drop out, and measured single-window CPU latency/size profiling, framing Parkinson's FoG as a neurological gait reliability use case adjacent to his fall/gait sensing work.

### 2. Inje University — Prof. Hee-Cheol Kim
- **Shared ground:** Wearable accelerometer FoG monitoring (2018, 2020 studies) and AI for digital healthcare.
- **Suggested angle:** Acknowledge his foundational wearable accelerometer FoG work directly, and explain how FoG-Trust extends classical wearable FoG detection toward **failure-tolerant deployment**—specifically distinguishing episodes *missed due to model error* from episodes *uncertain due to BLE dropout* across Shuffling, Trembling, and Akinesia.

### 3. KOREATECH — Prof. Seungwoo Kang
- **Shared ground:** Wearable healthcare IoT systems, continuous mobile context sensing, and edge processing reliability.
- **Suggested angle:** Emphasize **multi-node WBAN packet-drop physics** ($\phi = 0.480$ co-failure between `ankleL` and `back` vs. independent `wrist`), graceful routing to surviving IMU nodes when wireless links degrade, and local CPU efficiency.

### 4. Sun Moon University — Prof. Sungchul Lee
- **Shared ground:** Inertial gait-signal classification pipelines (accelerometer + gyroscope) applied to health monitoring.
- **Suggested angle:** Emphasize the shared multi-axis IMU time/spectral feature pipeline, participant-independent LOSO validation, and how signal-quality gating prevents unreliable inferences during degraded wearable recordings.

### 5. Pukyong National University (PKNU) — Prof. Ji Hye Won
- **Shared ground:** Parkinson's disease clinical collaborations, missing-data handling, and interpretable healthcare AI.
- **Suggested angle:** Be explicit that FoG-Trust analyzes **wearable IMU time-series** rather than neuroimaging/clinical tables, while emphasizing shared methodological interest in **missing-data robustness**, interpretable quality indicators, and honest uncertainty reporting on small clinical cohorts ($n = 22$).

### 6. Keimyung University — Prof. Byoung Chul Ko
- **Shared ground:** Interpretable decision bottlenecks and multimodal sensor availability/fusion.
- **Suggested angle:** Highlight FoG-Trust's transparent, auditable **2D Trust Gate** (`ABSTAINED — SENSOR DROPOUT` vs. `ABSTAINED — AMBIGUOUS MOTION`) and Risk–Coverage formulation.

### 7. Kyungpook National University (KNU) — Prof. Young-Woo Kwon / Prof. Hyeyoung Park
- **Shared ground:** Fault-tolerant edge/IoT operation under interruption (Kwon) and modality degradation/adaptive handling in physiological sensing (Park).
- **Suggested angle:** Emphasize **graceful sensor degradation** across 4 distributed IMU nodes and Risk–Coverage behavior under correlated BLE burst failures.

### 8. Gyeongkuk National University (GKNU) — Prof. Hansung Lee
- **Shared ground:** Biosignal machine learning and automated missing-data imputation.
- **Suggested angle:** Emphasize the empirical distinction between recoverable short gaps (`<= 100 ms`) and unrecoverable multi-second dropouts (`10.5–77.6 s`) where selective abstention and fallback outperform blind imputation.
