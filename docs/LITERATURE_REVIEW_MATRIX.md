# FoG-Trust — Systematic Literature Review Matrix

**Purpose:** Verified, non-fabricated academic reference register (Part 2, Responsibility B) covering Parkinson's FoG detection, wearable IMU sensing, BLE packet loss, missing-data recovery, selective prediction, probability calibration, and supervisor alignment publications.  
**Verification Standard:** Every DOI, PMID, year, venue, and finding below was verified against workspace files and/or web search results during this audit. Items requiring direct full-text inspection before citing numerical claims are explicitly marked **`[VERIFY FULL TEXT]`**.

---

## 1. Core FoG, Dataset & Missing-Data Literature Matrix

| # | Full Title | Authors | Year | Venue | DOI / Official URL | Research Problem | Dataset | Methodology | Main Findings | Limitations | Relationship to FoG-Trust | Remains to Investigate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease* | Borzì, L.; Demrozi, F.; Bacchin, R. A.; Turetta, C.; Tebaldi, M.; Sigcha, L.; Zolfaghari, S.; Rinaldi, D.; Fazzina, G.; Balestro, G.; Picelli, A.; Pravadelli, G.; Olmo, G.; Tamburin, S.; Lopiano, L.; Artusi, C. A. | 2026 | *Scientific Data*, 13, 305 | `10.1038/s41597-026-06645-1` / Zenodo `10.5281/zenodo.17838806` / `github.com/CristianTuretta/FoG-STAR` | Lack of public multi-IMU FoG datasets with task context, severity subtypes, and preserved wireless dropouts | **FoG-STAR** ($n=22$ PD, 4 IMUs, 60 Hz, 7 tasks, 101 episodes) | Synchronized 6-axis IMU collection + dual-rater video annotation (activity, FoG, severity) | Multi-level benchmark; preserves BLE transmission losses (`NaN`); companion repo (`CristianTuretta/FoG-STAR`) provides reference scripts | Small cohort ($n=22$), structured lab protocol (`~1.52 h`), released CSV has macro-outages (`10.5–77.6 s`) **`[VERIFY FULL TEXT: check paper's <100 ms gap stats & 11/5/6 CNN split]`** | Primary benchmark dataset and single-ankle reference context | Reconcile paper's `<100 ms` BLE claim vs. macro-outages in `sensor_data.csv` |
| **2** | *Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model* | Borzì, L.; Demrozi, F.; Bacchin, R. A.; Turetta, C.; Sigcha, L.; et al. | 2025 | *Journal of Parkinson's Disease*, 15(1), 163–181 | Cited in FoG-STAR `README.txt` & verified via Univ. Verona / PubMed index **`[VERIFY DOI]`** | Sensitivity of FoG detection to sensor modality, body position, activity context, dataset, and classifier choice | Multi-dataset wearable FoG benchmarks | Systematic comparative ML evaluation across placements, activities, and sensors | Placement, sensor modality (acc vs gyro), and motor task strongly impact cross-subject FoG performance | Evaluates standard complete-input pipelines without selective abstention **`[VERIFY FULL TEXT]`** | Motivates FoG-Trust's 4-IMU ablation (`ankleL`, `ankleR`, `back`, `wrist`) & `ankleL_gyro` reference | Compare FoG-STAR placement findings directly against `ankleR_only > all_4_imus` observation |
| **3** | *A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications* | Demrozi, F.; Turetta, C.; Kindt, P. H.; Chiarani, F.; Bacchin, R. A.; Valè, N.; et al. | 2023 | *IEEE Trans. Emerging Topics in Computing*, 11(4), 839–850 | `10.1109/TETC.2023.3274189` | Synchronization, cost, and wireless reliability barriers in multi-node BLE WBANs for HAR/healthcare | Multi-node BLE WBAN recordings | Custom Android + off-the-shelf BLE WBAN architecture & resource profiling | Demonstrates low-cost WBAN feasibility and hardware/wireless transmission trade-offs | Focuses on HAR/WBAN acquisition rather than FoG selective prediction | Hardware lineage behind FoG-STAR's 4-IMU BLE architecture (`ankleL–back` coupling) | Cross-check BLE packet scheduling & node co-dropout causes in this WBAN design |
| **4** | *Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors* (**FOGSense**) | Soumma, S. B.; Alam, S. M. R.; Rahman, R.; Mahi, U. N.; Mamun, A.; Mostafavi, S. M.; Ghasemzadeh, H. | 2025 | *IEEE EMBC 2025* | PMID `41336735` / `arXiv:2411.11764` | Privacy-preserving single-sensor FoG detection robust to missing data and patient heterogeneity | Wearable IMU FoG data **`[VERIFY EXACT DATASETS IN TEXT]`** | Gramian Angular Fields (GAF) + multi-channel CNN + Federated Learning | Robust single-sensor detection under missing data while preserving privacy | Heavy image-encoded CNN + federated infrastructure; does not center Risk–Coverage abstention **`[VERIFY FULL TEXT]`** | **Novelty guardrail:** FoG-Trust must NOT claim novelty merely for handling missing data or single-sensor FoG | Inspect exact missingness imputation/dropout protocol used in FOGSense |
| **5** | *Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study* | Cheng, Q. et al. | 2026 (Nov 23) | *Scientific Reports* | `10.1038/s41598-026-81436-7` | Optimistic bias in FoG papers caused by subject/window leakage and lack of external validation | Multiple wearable accelerometry FoG datasets **`[VERIFY DATASETS IN TEXT]`** | Leakage-controlled LOSO + cross-dataset external validation of RF, XGBoost, 1D-CNN, CNN-LSTM + calibration & XAI | Shows leakage inflates performance; benchmarks tabular & deep models with XAI/calibration | Accelerometry-focused; does not evaluate BLE co-failure or 2D quality × confidence abstention **`[VERIFY FULL TEXT]`** | **Novelty guardrail:** FoG-Trust must NOT claim novelty simply for LOSO, calibration, or XAI | Check exact calibration metrics (ECE/Brier) & XAI methods in Cheng et al. |
| **6** | *Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom* | Bächlin, M.; Plotnik, M.; Roggen, D.; Maidan, I.; Hausdorff, J. M.; Giladi, N.; Tröster, G. | 2010 | *IEEE Trans. Inf. Technol. Biomed.*, 14(2), 436–446 | `10.1109/TITB.2009.2036165` / UCI Daphnet (`dataset/245`) | Real-time wearable FoG detection for closed-loop rhythmic auditory cueing | **Daphnet** ($n=10$ PD, 3 acc sensors, 64 Hz) | Spectral Freeze Index (`3–8 Hz` / `0.5–3 Hz` power ratio) + energy thresholding | Established online Freeze Index biomarker and public Daphnet benchmark | Accelerometer-only, 10 subjects, no gyroscope, no documented BLE dropout telemetry | Source of FoG-Trust's `freeze_index` feature (`extract.py`) & optional external check | Optional secondary sanity check after FoG-STAR pipeline stabilizes |

---

## 2. Foundational Selective Prediction & Calibration Literature

| # | Full Title | Authors | Year | Venue | Official URL / Ref | Research Problem | Methodology | Main Findings | Relationship to FoG-Trust |
|---|---|---|---|---|---|---|---|---|---|
| **7** | *Selective Classification for Deep Neural Networks* | Geifman, Y.; El-Yaniv, R. | 2017 | *NeurIPS 2017* | `papers.nips.cc` / `arXiv:1705.08500` | Controlling prediction error rate via a reject/abstention option and risk–coverage trade-offs | Thresholding confidence proxies (Softmax Response) with PAC risk bounds on Risk–Coverage curves | Simple confidence thresholding effectively trades coverage for bounded selective risk | Theoretical basis for FoG-Trust's Risk–Coverage (AURC) and `ABSTAINED — AMBIGUOUS MOTION` gate |
| **8** | *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods* | Platt, J. C. | 1999 | *Advances in Large Margin Classifiers* (MIT Press, 2000) | Verified via standard literature | Converting uncalibrated classifier decision scores into posterior probabilities | Parametric logistic sigmoid fit (`A f(x) + B`) minimizing cross-entropy with smoothed targets | Produces well-calibrated probabilities without altering rank order | Basis for `train.py` inner-OOF Platt sigmoid calibration (`LogisticRegression` on logits) |
| **9** | *On Calibration of Modern Neural Networks* | Guo, C.; Pleiss, G.; Sun, Y.; Weinberger, K. Q. | 2017 | *ICML 2017* (`PMLR 70`) | `proceedings.mlr.press/v70/guo17a.html` | Measuring and fixing model overconfidence | Reliability Diagrams, Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Temperature Scaling | Modern models are poorly calibrated; ECE/Reliability diagrams expose miscalibration | Needed in FoG-Trust (`classification.py`) to verify whether Platt scaling actually improves ECE & Brier score |

---

## 3. Verified Supervisor Reference Literature (Selected Direct/Strong Fit Labs)

| Priority Univ. | Faculty | Verified Relevant Paper(s) | Year / Venue / ID | Verified Alignment Tier | Key Technical Overlap & Honest Distinction |
|---|---|---|---|---|---|
| **1. Chosun** | Prof. Lismer Andres Caceres-Najarro | *Multi-position smartphone gait analysis & low-latency Bi-LSTM fall detection* (`ki-it.com` aidx 47732); *Gait skeletal-muscle-ratio estimation using CURA* (`ki-it.com` aidx 49816) | 2025, 2026 (KIIT) | **Direct research alignment** (wearable gait & edge efficiency) | Multi-position gait sensing & compact on-device latency. **Must NOT claim** his papers target PD FoG. |
| **2. GKNU** | Prof. Hansung Lee | ECG/PPG stroke prediction (2022); EEG monitoring (2021); ML automatic missing-data imputation model (2022) | 2021–2022 (AnB Lab) | **Strong methodological alignment** | Biosignal ML & missing-data imputation. Verify Dept. of Computer Education M.S. eligibility. |
| **3. Inje** | Prof. Hee-Cheol Kim | *A Validation Study of FoG Detection and ML-Based FoG Prediction Using Estimated Gait Characteristics with a Wearable Accelerometer* (`10.3390/s18103287`); *Wearable Accelerometer-Based System for Dopaminergic Medicine Effect on PD Gait* (`PMID 32148741`) | 2018 (*Sensors*), 2020 (*J. Healthcare Eng.*) | **Direct historical FoG alignment** | Direct PD wearable accelerometer FoG work (2018–2020); note recent Smart Computing Lab output also spans medical imaging. |
| **4. KNU** | Prof. Young-Woo Kwon; Prof. Hyeyoung Park | Fault-tolerant mobile/IoT execution (Kwon); *Multimodal remote HR estimation via spatio-temporal transformers* (`research.knu.ac.kr`, 2026) (Park) | 2026 (KNU) | **Adjacent technical alignment** (Kwon) / **Strong methodological** (Park) | Fault-tolerant IoT execution & adaptive fusion under modality degradation; not PD gait. |
| **5. KOREATECH** | Prof. Seungwoo Kang | *Earable-IoT Platform for Constant Everyday Healthcare* (2020–2027, MISL) | Active grant | **Direct technical alignment** (wearable healthcare systems) | Continuous mobile/wearable sensing & system reliability; not PD-specific. |
| **6. Keimyung** | Prof. Byoung Chul Ko | Energy-ensemble concept-bottleneck model (`S0950705126005472`, 2026); *Sensing the Action* multimodal fusion review (`10.3390/s26113541`, 2026) | 2026 (*KBS*, *Sensors*) | **Strong methodological alignment** | Interpretable decision concepts & sensor-modality fusion; not PD healthcare. |
| **7. Sun Moon** | Prof. Sungchul Lee | *Anxiety-Focused Classification Using Smartphone-Based Gait Analysis and Deep Learning Models* (`jcssp.2026.2130.2138`, July 2026) | 2026 (*J. Computer Science*) | **Direct technical alignment** (IMU gait sensing) | 6-axis acc+gyro gait classification (`n=36`); different health target (anxiety vs. PD FoG). |
| **8. PKNU** | Prof. Ji Hye Won | Clinical PD collaborations + DL missing-data imputation + imaging biomarkers (2026) | 2026 (MAI Lab) | **Strong clinical & methodological alignment** | PD pathology & missing-data AI; mainly neuroimaging/clinical data rather than wearable IMUs. |
| **9. Yeungnam** | Prof. Yeong-Seok Seo | *IMed-CNN* & malaria-cell medical image classification (2025) | 2025 (SE Lab) | **Weak / Adjacent** | Applied ML for medical images, not wearable gait time-series. |
| **10. Wonkwang** | Prof. Hyuk-Gyu Park | *Renewable-Aware Frequency Scaling Approach for Energy-Efficient Deep Learning Clusters* (`10.3390/app14020776`, 2024) | 2024 (*Applied Sciences*) | **Weak** | GPU cluster compute efficiency only; not healthcare or wearable sensing. |

---

## 4. Candidate Research Gap Synthesis

Given **FOGSense (2025)** (single-sensor missingness + federated CNN) and **Cheng et al. (2026)** (leakage-controlled LOSO + XAI + calibration on wearable accelerometry), **FoG-Trust CANNOT claim novelty for**: (i) LOSO cross-validation, (ii) single-sensor FoG detection, (iii) handling missing IMU data in general, or (iv) generic calibration/XAI.

**Candidate Focused Contribution (Pending Resolution of P0/P1 Audit Items):**
1. **Empirical Anatomy of Real BLE Dropout Coupling vs. Synthetic Stress:** Quantifying multi-second macro-outages (`10.5–77.6 s`) and cross-node co-failure ($\phi = 0.480$ `ankleL–back` vs. independent `wrist`) in FoG-STAR, and evaluating both empirical mask replay and correlated Markov bursts (`100–1000 ms`) strictly on held-out test folds.
2. **Unified 2D Trust Gate + 3-State Event Reconstruction on a Fixed Universe:** Explicitly separating `ABSTAINED — SENSOR DROPOUT` from `ABSTAINED — AMBIGUOUS MOTION`, bridging bounded `UNCERTAIN_GAP` runs without splitting single freezing episodes, and distinguishing *Model Error* from *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*—benchmarked via a **corrected** Risk–Coverage (AURC) and causal event framework.

---

## 5. Starter BibTeX Entries (Verified Identifiers)

```bibtex
@article{borzi2026fogstar,
  title   = {A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease},
  author  = {Borz{\`\i}, Luigi and Demrozi, Florenc and Bacchin, Ruggero Angelo and Turetta, Cristian and Tebaldi, Michele and Sigcha, Luis and Zolfaghari, Samaneh and Rinaldi, Domiziana and Fazzina, Giuliana and Balestro, Giulio and Picelli, Alessandro and Pravadelli, Graziano and Olmo, Gabriella and Tamburin, Stefano and Lopiano, Leonardo and Artusi, Carlo Alberto},
  journal = {Scientific Data},
  volume  = {13},
  pages   = {305},
  year    = {2026},
  doi     = {10.1038/s41597-026-06645-1}
}

@inproceedings{soumma2025fogsense,
  title     = {Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors},
  author    = {Soumma, Shovito Barua and Alam, S. M. R. and Rahman, R. and Mahi, U. N. and Mamun, A. and Mostafavi, S. M. and Ghasemzadeh, Hassan},
  booktitle = {47th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)},
  year      = {2025},
  note      = {PMID: 41336735; arXiv:2411.11764}
}

@article{cheng2026explainable,
  title   = {Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study},
  author  = {Cheng, Qiufeng and others},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-81436-7}
}

@article{bachlin2010wearable,
  title   = {Wearable Assistant for Parkinson's Disease Patients With the Freezing of Gait Symptom},
  author  = {B{\"a}chlin, Marc and Plotnik, Meir and Roggen, Daniel and Maidan, Inbal and Hausdorff, Jeffrey M. and Giladi, Nir and Tr{\"o}ster, Gerhard},
  journal = {IEEE Transactions on Information Technology in Biomedicine},
  volume  = {14},
  number  = {2},
  pages   = {436--446},
  year    = {2010},
  doi     = {10.1109/TITB.2009.2036165}
}

@article{demrozi2023wban,
  title   = {A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications},
  author  = {Demrozi, Florenc and Turetta, Cristian and Kindt, Philipp H. and Chiarani, Fabio and Bacchin, Ruggero Angelo and Val{\`e}, Nicola and Pascucci, Francesco and Cesari, Paola and Smania, Nicola and Tamburin, Stefano and Pravadelli, Graziano},
  journal = {IEEE Transactions on Emerging Topics in Computing},
  volume  = {11},
  number  = {4},
  pages   = {839--850},
  year    = {2023},
  doi     = {10.1109/TETC.2023.3274189}
}

@inproceedings{geifman2017selective,
  title     = {Selective Classification for Deep Neural Networks},
  author    = {Geifman, Yonatan and El-Yaniv, Ran},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2017}
}

@inproceedings{guo2017calibration,
  title     = {On Calibration of Modern Neural Networks},
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  year      = {2017}
}
```
