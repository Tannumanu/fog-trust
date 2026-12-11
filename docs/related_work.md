# Related Work and Research Positioning

> **Verification Basis:** Synchronized with primary-source audits in [LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md) (`Refs [1]–[9]`), [CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md) (`CE-32`), and Section 8 of [research_report_draft.md](research_report_draft.md).

## 1. Benchmark Dataset & Acquisition Literature (`Refs [1–4]`)

1. **Borzì et al. (2026) — FoG-STAR Dataset & Paper (`VERIFIED` via Nature OA full text, PMC, Crossref & GitHub)**  
   *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease*, *Scientific Data* 13(1), 305. DOI: `10.1038/s41597-026-06645-1`; PMID: `41588027`; PMCID: `PMC12946194`; Zenodo: `10.5281/zenodo.17838806` (record `17838806`); Repos: `github.com/CristianTuretta/FoG-STAR` & `github.com/Lu1g1n0/FoG-detection-using-a-single-ankle-mounted-sensor`.  
   - Introduces 4-IMU OFF-medication recordings (left ankle, right ankle, lower back, wrist; 60 Hz 6-axis `acc` + `gyro`) from 22 participants with Parkinson's disease across 7 mobility tasks, with 101 consensus FoG episodes and severity labels (*shuffling*, *trembling*, *akinesia*).  
   - Explicitly retains BLE packet drops as `NaN` rather than silently interpolating them (reported `3.1%–8.2%` missingness in Technical Validation prose stating most gaps are `<100 ms` isolated bursts confined to `1–2` IMUs; however, our direct audit of the released Zenodo v3.0 `sensor_data.csv` confirms `177` contiguous macro-outages `10.52–77.62 s`, `0.0% <= 100 ms`, `ankleL–back` coupling $\phi = 0.480$, and `1.006%` simultaneous 3-node loss).

2. **Borzì et al. (2025) — Systematic Multi-Position FoG Evaluation (`VERIFIED` via PMC OA full text `PMC13347412`, PubMed & Crossref)**  
   *Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model*, *Journal of Parkinson's Disease*, 15(1), 163–181. DOI: `10.1177/1877718X241302766`; PMID: `40091409`.  
   - Evaluates the FoG-STAR cohort (`11` train / `5` validation / `6` test fixed split) plus external cohorts (*O'Day et al.*, *Guo / Multimodal*), finding ankle sensors outperform back and wrist, ankle gyroscope beats accelerometer (`p < 0.001`), single-ankle `1D-CNN` reaches `AUC 0.912 ± 0.019`, and turning (`36%`) plus stance (`46%`) dominate false alerts (`65.3%` false episodes). Does not evaluate BLE dropout simulation, signal-quality abstention, or fixed-universe Risk–Coverage curves.

3. **Demrozi et al. (2023) — BLE Wireless Body Area Network Architecture (`PARTIALLY VERIFIED` — Crossref verified; IEEE Xplore full text paywalled, corroborated via `[1, 2]`)**  
   *A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications*, *IEEE Transactions on Emerging Topics in Computing*, 11(4), 839–850. DOI: `10.1109/TETC.2023.3274189`.  
   - Establishes the smartphone-gateway multi-node BLE WBAN synchronization design adopted by FoG-STAR (`Nordic Thingy:52`), providing hardware context for correlated inter-node BLE dropouts.

4. **Bächlin et al. (2010) — Wearable Freeze Index & Daphnet (`PARTIALLY VERIFIED` — Crossref & PubMed `19906597` abstract verified; IEEE Xplore full text paywalled)**  
   *Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom*, *IEEE Transactions on Information Technology in Biomedicine*, 14(2), 436–446. DOI: `10.1109/TITB.2009.2036165`.  
   - Foundational 3-accelerometer benchmark (`Daphnet`, $n = 10$, 64 Hz) defining the `3–8 Hz / 0.5–3 Hz` Freeze Index spectrum used across wearable FoG detectors, lacking gyroscopes, manifestation subtypes, or multi-node BLE dropout evaluation.

## 2. Prior Literature Defining Novelty Boundaries (`Refs [5–9]`)

5. **Soumma et al. (2025) — FOGSense (`VERIFIED` via full `arXiv:2411.11764` HTML, IEEE Crossref, PubMed & GitHub `shovito66/FOGSense`)**  
   *Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors*, *47th Annual International Conference of the IEEE EMBS (EMBC 2025)*, pp. 1–7. DOI: `10.1109/EMBC58623.2025.11254302`; PMID: `41336735`.  
   - Demonstrates `4 s` GASF-CNN and federated FoG classification on single lower-back accelerometers (`TLVMC tdcsfog`, $n = 62$) alongside *Dynamic Weight Transfer (`Algorithm 1`)* across missing accelerometer axes.  
   - **Positioning implication:** FoG-Trust must **not** claim novelty for single-sensor FoG detection or generic missing-sensor fallback; FoG-Trust addresses correlated multi-IMU BLE outages across 4 anatomical locations and un-resampled Risk–Coverage abstention under `22`-subject LOSO.

6. **Cheng et al. (2026) — Leakage-Controlled Cross-Dataset Evaluation (`PARTIALLY VERIFIED` — Crossref, Nature OA abstract & supplement `MOESM4_ESM.docx` verified; `[VERIFY MAIN BODY ON VERSION OF RECORD]`)**  
   *Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study*, *Scientific Reports* (Early Access Preview, `23 Nov 2026`; DOI: `10.1038/s41598-026-81436-7`).  
   - Evaluates RF, XGBoost, 1D-CNN, and CNN-LSTM using strict leakage-controlled LOSO (`Daphnet` -> `TLVMC`), training-calibrated thresholds, causal 5-window median persistence, SHAP, and Integrated Gradients, proving cross-dataset threshold calibration degrades externally while causal filtering trades recall/latency for false-alarm reduction.  
   - **Positioning implication:** FoG-Trust must **not** claim novelty for leakage-controlled LOSO, calibration checks, causal smoothing, or XAI attribution.

7. **Geifman & El-Yaniv (2017) — Selective Classification & Risk–Coverage (`VERIFIED` via NeurIPS OA PDF & OpenAlex)**  
   *Selective Classification for Deep Neural Networks*, *NeurIPS 2017*, Vol. 30, pp. 4878–4887 (`arXiv:1705.08500`). Formalizes selective classifier pairs $(f, g)$, coverage vs. selective risk curves, and reject-option risk guarantees.

8. **Platt (2000) — Parametric Sigmoid Calibration (`PARTIALLY VERIFIED` — MIT Press Crossref chapter DOI verified; chapter PDF paywalled, corroborated via `[9]` §4.1)**  
   *Probabilities for SV Machines* (precursor 1999 manuscript), in *Advances in Large-Margin Classifiers*, pp. 61–74, MIT Press (`DOI: 10.7551/mitpress/1113.003.0008`). Basis for grouped inner-fold sigmoid calibration (`LogisticRegression` on logits).

9. **Guo et al. (2017) — Modern Calibration & ECE (`VERIFIED` via full PMLR OA PDF & BibTeX)**  
   *On Calibration of Modern Neural Networks*, *ICML 2017*, *PMLR* Vol. 70, pp. 1321–1330. Formalizes reliability diagrams and binned Expected Calibration Error (`ECE`) used alongside Brier score in FoG-Trust's raw-vs-calibrated audit (`CE-12`).

## 3. Specific Niche & Focused Contribution of FoG-Trust

Rather than claiming a new classifier architecture or inventing missing-data/selective-prediction foundations (`Refs [1–9]`), FoG-Trust contributes a **leakage-controlled, fixed-universe empirical benchmark** (`CLAIM_EVIDENCE_LEDGER.md` `CE-29`) combining:

1. **Audit-Grounded BLE Co-Failure Modeling:** Quantifying FoG-STAR's released `10.52–77.62 s` macro-outage anatomy ($\phi = 0.480$ `ankleL–back` co-dropouts) alongside fold-isolated Markov burst simulation (`100–1000 ms`) and donor-isolated Empirical Replay.
2. **Survivorship-Bias-Free Strategy Evaluation (`10,599` Windows):** Evaluating observed-only (`A`), bounded short-gap interpolation (`B`), `7`-tier hierarchical routing (`C`), and 2D quality × confidence gating (`D` / `C+D`) over the identical test universe using Risk–Coverage (`AURC`), Brier/ECE, and paired subject-level Wilcoxon tests (`CE-18`–`CE-22`).
3. **Three-State Causal Event Reconstruction & Attribution:** Maintaining `UNCERTAIN_GAP` states so sensor dropouts do not split episodes or masquerade as `NO_FOG`, enforcing causal onset delays (`window_end_ms - gt_start_ms > 0 ms`), separating *Model Error* from *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*, and auditing complete CPU feature + inference budgets (`CE-16`–`CE-18`, `CE-28`, `CE-31`).
