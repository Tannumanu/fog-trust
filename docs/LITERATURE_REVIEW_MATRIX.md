# FoG-Trust — Systematic Literature Review Matrix & Thematic Synthesis

**Canonical Project Root:** `C:\C\Tanusri Gorai's major project\Project\`  
**Phase 7 Verification Date:** `2026-12-11` *(frozen baseline `540e5a4` / release `v1.0.0` preserved untouched)*  
**Purpose:** Primary-source-verified academic reference register (`Refs 1–9`, aligned 1-to-1 with `docs/research_report_draft.md` §8) and nine-theme literature synthesis establishing honest research positioning without overstated novelty.  
**Verification Standard:** Every author list, DOI, PMID/PMCID, venue, page range, dataset, and methodological summary below was verified directly against publisher APIs (Crossref, PubMed/PMC), open-access full texts (Nature Portfolio OA, PMC `PMC13347412`, `arXiv:2411.11764`, NeurIPS 2017 PDF, PMLR 70 PDF), and official GitHub codebases (`CristianTuretta/FoG-STAR`, `Lu1g1n0/FoG-detection-using-a-single-ankle-mounted-sensor`, `shovito66/FOGSense`). Items behind publisher paywalls or awaiting Version of Record publication are explicitly marked **`PARTIALLY VERIFIED`** with the exact uninspected scope noted.

---

## 1. Core Wearable FoG, WBAN & Missing-Data Literature Matrix (`Refs 1–6`)

| Ref # | Full Title | Complete Authors | Year | Venue & Issue/Vol/Pages | Verified DOI / PMID / Official URLs | Research Problem | Datasets Used | Methodology | Verified Main Findings Relevant to FoG-Trust | Limitations & Verification Scope | Relationship to FoG-Trust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson’s disease* | Borzì, L.; Demrozi, F.; Bacchin, R. A.; Turetta, C.; Tebaldi, M.; Sigcha, L.; Zolfaghari, S.; Rinaldi, D.; Fazzina, G.; Balestro, G.; Picelli, A.; Pravadelli, G.; Olmo, G.; Tamburin, S.; Lopiano, L.; Artusi, C. A. *(16 authors)* | 2026 | *Scientific Data*, Vol. 13(1), Art. 305 *(26 Jan 2026; VoR 26 Feb 2026)* | DOI: `10.1038/s41597-026-06645-1` · PMID: `41588027` · PMCID: `PMC12946194` · Zenodo: `10.5281/zenodo.17838806` (README also lists `16989602`) · Data repo: `github.com/CristianTuretta/FoG-STAR` · CNN repo: `github.com/Lu1g1n0/FoG-detection-using-a-single-ankle-mounted-sensor` | Lack of public multi-IMU PD FoG datasets annotating activities, tasks, severity manifestations, and preserved BLE dropouts. | **FoG-STAR** ($n=22$ PD OFF-meds, 4 Nordic Thingy:52 / MPU-9250 6-axis IMUs @ 60 Hz, 7 tasks, 101 consensus episodes). | Synchronized BLE WBAN (`Δt` single-session offset) + dual-neurologist video rating @ 10 fps (`100 ms` resolution; ICC `0.80` episode count, `0.88` `%TF`); retains BLE drops as raw `NaN` with zero interpolation. | Paper Technical Validation reports `3.1%–8.2%` missingness stating *"most missing samples occurred in short, isolated bursts (typically < 100 ms)"* with no systematic activity/FoG/location association, plus rare multi-second gaps confined to `1–2` IMUs. Summarizes `11/5/6` RF vs. 1D-CNN benchmark citing Ref `[2]` and links 1D-CNN code (`120 × 3`, 2 s, 75% overlap). Table 9 reports `110` manifestation segments (`40` trembling, `37` akinesia, `33` shuffling) across 6 mixed-manifestation episodes. | Small OFF-meds lab cohort ($n=22$); `10 fps` annotation limits sub-`100 ms` precision. **`VERIFIED` (Full OA text + Crossref + GitHub).** Critical audit contrast: released Zenodo v3.0 `sensor_data.csv` retains `0.0% <= 100 ms` (`177` macro-outages `10.52–77.62 s`), elevated missingness during FoG (`17.69%` vs. `14.66%`), `ankleL–back` coupling ($\phi=0.480$), and `1.006%` 3-node simultaneous loss. | Primary benchmark dataset, `NaN` preservation origin, and empirical vs. published gap discrepancy motivator (`data_audit.json`). |
| **2** | *Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model* | Borzì, L.; Demrozi, F.; Bacchin, R. A.; Turetta, C.; Sigcha, L.; Rinaldi, D.; Fazzina, G.; Balestro, G.; Picelli, A.; Pravadelli, G.; Olmo, G.; Tamburin, S.; Lopiano, L.; Artusi, C. A. *(14 authors)* | 2025 | *Journal of Parkinson’s Disease*, Vol. 15(1), pp. 163–181 *(Feb 2025)* | DOI: `10.1177/1877718X241302766` · PMID: `40091409` · PMCID: `PMC13347412` | Lack of systematic cross-position, cross-modality, activity-stratified, and external-dataset validation in wearable FoG detection. | **FoG-STAR cohort** (`22` PD, `101` episodes, `11,280` windows) + external **O’Day et al.** (`7` PD, `211` episodes) & **Guo / Multimodal** (`12` PD, `334` episodes). | `0.5–20 Hz` 4th-order Butterworth filter, `2 s` windows / `75%` overlap (`0.5 s` slide), subject split **`11` train / `5` val / `6` test**; compares RF (`186` time/FFT + `30` PCA features, mRMR, train SMOTE) vs. 1D-CNN (Keras/AdamW, EER threshold); Mann–Whitney U on ROC. | 1D-CNN (`AUC 0.912 ± 0.019`) beats RF (`0.613 ± 0.014`); ankles beat back (`0.774`) & wrist (`0.638`); ankle `gyro` (`0.920`) significantly beats `acc` (`0.889`, $p<0.001$); `65.3%` false episodes (`23.4%` single-window) concentrate in **stance (`46%`)** and **turning (`36%`)** vs. walk (`4%`); detects `88–95%` external episodes; `35 KB` (`8.3 K` params), `60 ms` CNN window runtime. | Uses `11/5/6` fixed split (differs from 22-fold LOSO); no BLE dropout stress tests, signal quality gating, calibration, or Risk–Coverage curves. **`VERIFIED` (Full OA text via `PMC13347412` + PubMed + Crossref).** | Motivates FoG-Trust's 4-IMU ablations (`ankleR`, `ankleL`, `back`, `wrist`), single-ankle gyro protocol comparison, turning/stance FP anatomy, and `min_consecutive_fog_windows` persistence check. |
| **3** | *A Low-Cost Wireless Body Area Network for Human Activity Recognition in Healthy Life and Medical Applications* | Demrozi, F.; Turetta, C.; Kindt, P. H.; Chiarani, F.; Bacchin, R. A.; Valè, N.; Pascucci, F.; Cesari, P.; Smania, N.; Tamburin, S.; Pravadelli, G. *(11 authors)* | 2023 | *IEEE Trans. Emerging Topics in Computing*, Vol. 11(4), pp. 839–850 *(Oct 2023)* | DOI: `10.1109/TETC.2023.3274189` | Cost, synchronization, and wireless packet-transmission challenges across multi-node BLE body area networks. | Multi-node BLE WBAN recordings (HAR & clinical acquisition; corroborated via Refs `[1, 2]`). | Android smartphone gateway (`1–12` BLE nodes + synchronized video camera, corroborated in `[1, 2]`); single-session `Δt` offset alignment (`~2–5 ms` inter-IMU uncertainty in `[1]`). | Establishes the low-cost BLE WBAN acquisition architecture adopted by FoG-STAR (`Nordic Thingy:52` + smartphone gateway in `[1, 2]`) without external hardware sync. | **`PARTIALLY VERIFIED`** *(Crossref metadata verified; IEEE Xplore full text behind paywall; WBAN capabilities corroborated via `[1, 2]`).* Focuses on WBAN/HAR acquisition rather than selective FoG prediction or burst imputation. | Explains hardware/BLE gateway context behind `ankleL–back` co-failure and macro-outages observed in FoG-STAR. |
| **4** | *Wearable Assistant for Parkinson’s Disease Patients With the Freezing of Gait Symptom* | Bächlin, M.; Plotnik, M.; Roggen, D.; Maidan, I.; Hausdorff, J. M.; Giladi, N.; Tröster, G. *(7 authors)* | 2010 | *IEEE Trans. Inf. Technol. Biomed.*, Vol. 14(2), pp. 436–446 *(Mar 2010)* | DOI: `10.1109/TITB.2009.2036165` · PMID: `19906597` · UCI `Daphnet` dataset | Real-time ambulatory FoG detection for closed-loop rhythmic auditory cueing. | **Daphnet** (`10` PD patients, >`8` hrs, `8` experienced `237` FoG events; 3 body accelerometers @ `64 Hz`). | Online spectral Freeze Index (`3–8 Hz` vs. `0.5–3 Hz` power ratio) + energy thresholding on sliding windows to trigger real-time auditory cueing. | Demonstrated real-time online wearable FoG cueing feasibility (`73.1%` sensitivity, `81.6%` specificity) and established the spectral Freeze Index & Daphnet benchmark. | **`PARTIALLY VERIFIED`** *(Crossref DOI + PubMed `19906597` abstract verified; IEEE Xplore full text behind paywall).* Accelerometer-only, $n=10$, no gyroscope, no BLE dropout modeling. | Source of FoG-Trust's `acc_freeze_index` / `gyro_freeze_index` features (`extract.py`) and partial-window `NaN` integrity fix (`<75%` valid samples). |
| **5** | *Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors* (**FOGSense**) | Soumma, S. B.; Alam, S. M. R.; Rahman, R.; Mahi, U. N.; Mamun, A.; Mostafavi, S. M.; Ghasemzadeh, H. *(7 authors)* | 2025 | *47th Annual International Conference of the IEEE EMBS (EMBC 2025)*, pp. 1–7 *(Jul 2025, Copenhagen)* | DOI: `10.1109/EMBC58623.2025.11254302` · PMID: `41336735` · `arXiv:2411.11764` · Code: `github.com/shovito66/FOGSense` | Privacy concerns, multi-sensor failure points, and single-axis resilience in wearable FoG detection. | **Kaggle TLVMC `tdcsfog`** (`62` PD subjects, single lower-back tri-axial accelerometer `AccV, AccML, AccAP`, `128 -> 64 Hz`). | `4 s` windows, Differential Hopping Windowing (**DHWT**: `0%` non-FoG / `50%` FoG overlap), GASF image transform `(64,64,3)`, 3-branch Conv2D + FedAvg, `70/10/20%` shuffled-subject split; **Dynamic Weight Transfer (`Algorithm 1`)** loads pre-trained single-axis weights sorted by test F1 if another axis fails. | Single vertical channel `AccV` achieved `96.25%` accuracy & `96.27%` F1 on DHWT-balanced `tdcsfog` windows (vs. `87.23%` / `90.31%` for 3-channel CNN); federated FedAvg achieved `86.98%` acc / `90.47%` F1 with `11.3 s/epoch` single-axis training. | **`VERIFIED` (Full `arXiv:2411.11764` HTML + IEEE Crossref + PubMed + GitHub code).** DHWT oversamples FoG windows (`50%` overlap vs. `0%`), Algorithm 1 sorts by test F1 and operates across axes of one back accelerometer; GitHub notebooks show no BLE burst modeling, `NaN` time-series masking, AURC, or 2D abstention. | **Novelty guardrail:** FoG-Trust must NOT claim novelty for single-sensor FoG detection or generic channel-failure fallback; FoG-Trust instead targets multi-IMU BLE co-failure & Risk–Coverage abstention on an un-resampled LOSO universe. |
| **6** | *Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study* | Cheng, Q.; Zhang, G.; Wang, F.; Zhang, J. *(4 authors)* | 2026 | *Scientific Reports* *(Early Access Accepted Manuscript, 23 Nov 2026; vol/art pending VoR)* | DOI: `10.1038/s41598-026-81436-7` · Nature OA Preview + ESM DOCX (`MOESM4_ESM.docx` Tables S1–S6) | Optimistic single-dataset bias from window leakage and unverified cross-device / cross-cohort generalization. | **Daphnet** (`10` PD, `8` FoG-bearing, `64 Hz`, `180` episodes, LOSO) + external **TLVMC** (`100` subjects trunk acc: `62` lab `tdcsfog` [`664` ep], `38` home `defog` [`355` ep]). | Compares RF, XGBoost (`15` trunk features; `45` 9-ch in S1), 1D-CNN, and CNN-LSTM using train-only standardization, training-calibrated thresholds (`0.5`, `Youden`, `Spec90`), causal 5-window median filter, SHAP, and Integrated Gradients (`IG`). | Discrimination transfers across cohorts (`1D-CNN` AUROC `0.84` LOSO -> `0.80` `tdcsfog` / `0.61` `defog`), whereas **calibration/operating thresholds fail** externally (`0.5` threshold yields `0.001–0.136` sensitivity); causal median filtering (`k=5`) cuts false alarms `3–7×` while reducing episode recall and adding delay; `IG` attributes `58–61%` evidence to `3–8 Hz`. | **`PARTIALLY VERIFIED`** *(Crossref + Nature OA Abstract + complete ESM Tables S1–S6 verified; full main HTML/PDF body not yet typeset on Accelerated Article Preview — mark `[VERIFY MAIN BODY ON VERSION OF RECORD]` before citing full body text/any unreported Brier/ECE metrics).* Evaluates clean accelerometry only; no BLE dropout/coupling or abstention. | **Novelty guardrail:** FoG-Trust must NOT claim novelty for leakage-controlled LOSO, XAI, or calibration checks; supports need for localized calibration verification & causal post-processing delay reporting. |

---

## 2. Foundational Selective Prediction & Probability Calibration Literature (`Refs 7–9`)

| Ref # | Full Title | Complete Authors | Year | Venue & Issue/Vol/Pages | Verified DOI / Official URL / ISBN | Research Problem | Datasets Used | Methodology | Verified Findings Relevant to FoG-Trust | Verification Scope & Precision Notes | Relationship to FoG-Trust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **7** | *Selective Classification for Deep Neural Networks* | Geifman, Y.; El-Yaniv, R. *(2 authors)* | 2017 | *Advances in Neural Information Processing Systems* (`NeurIPS` / NIPS 2017), Vol. 30, pp. 4878–4887 | PDF: `proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf` · `arXiv:1705.08500` (`10.48550/arXiv.1705.08500`) | Controlling true error rate in deep classifiers via selective abstention `(f, g)` without ad-hoc misclassification cost heuristics. | `CIFAR-10`, `CIFAR-100`, `ImageNet` (`VGG-16`, `ResNet-50`), `MNIST` (Fig. 1). | Formalizes selective classifier $(f, g)$, coverage $\phi(f,g)=E_P[g(x)]$, selective risk $R(f,g)=E_P[\ell(f(x),y)g(x)]/\phi(f,g)$, and **risk–coverage curves** (tracing `El-Yaniv & Wiener, 2010`); introduces Selection with Guaranteed Risk (**SGR**) via binomial bounds `B*`, comparing Softmax Response (`SR`) vs. MC-Dropout. | Demonstrates substantial selective error reduction by trading moderate coverage (`SR` matches/outperforms MC-Dropout on ImageNet, reaching `2%` guaranteed top-5 error at `~60%` coverage). | **`VERIFIED` (Full 10-page NeurIPS OA PDF + BibTeX + OpenAlex page range `4878–4887`).** *Terminology note:* Paper formalizes selective risk & **risk–coverage curves**; scalar `AURC` integrates that empirical risk–coverage curve without appearing as the acronym `AURC` in this 2017 text. | Direct theoretical basis for FoG-Trust's selective abstention framing, `ABSTAINED — AMBIGUOUS MOTION`, and fixed-universe Risk–Coverage evaluation (`coverage_risk.py`). |
| **8** | **Published Chapter:** *Probabilities for SV Machines* *(Precursor MS Research manuscript: "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods", 1999)* | Platt, J. C. | 2000 *(preprint 1999)* | In Smola, A. J., Bartlett, P. L., Schölkopf, B., & Schuurmans, D. (Eds.), *Advances in Large-Margin Classifiers*, pp. 61–74, The MIT Press | DOI: `10.7551/mitpress/1113.003.0008` (Vol. `10.7551/mitpress/1113.001.0001`) · Print ISBN `9780262194488` · eISBN `9780262283977` | Converting uncalibrated classifier margins into posterior probabilities without losing SVM sparsity or altering rank order. | Benchmark UCI / SVM tasks *(preprint / chapter scope)*. | Parametric logistic sigmoid transformation fit by regularized NLL / logistic regression on out-of-sample / held-out classifier scores: $q_i = \sigma(a z_i + b)$. | Produces calibrated binary probabilities cleanly via 2 scalar parameters fitted on validation logits while keeping classifier weights fixed. | **`PARTIALLY VERIFIED`** *(MIT Press Crossref DOI, exact book title/editors/year `2000`, `pp. 61–74`, & ISBNs verified; official MIT Direct chapter page returned `HTTP 403` paywall — sigmoid equation & NLL fit corroborated via Ref `[9]` §4.1).* Keep paywalled chapter full-text status transparent. | Basis for FoG-Trust's grouped inner-OOF Platt sigmoid calibration (`LogisticRegression` on logits in `train.py`). |
| **9** | *On Calibration of Modern Neural Networks* | Guo, C.; Pleiss, G.; Sun, Y.; Weinberger, K. Q. *(4 authors)* | 2017 | *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, *PMLR* Vol. 70, pp. 1321–1330 *(Sydney, 06–11 Aug 2017)* | HTML: `proceedings.mlr.press/v70/guo17a.html` · PDF: `proceedings.mlr.press/v70/guo17a/guo17a.pdf` | Diagnosing and post-hoc correcting overconfident miscalibration in modern classifiers. | `6` vision (`Birds, Cars, ImageNet, CIFAR-10/100, SVHN`) & `4` NLP (`20 News, Reuters, SST-2/5`) datasets. | Formalizes **Reliability Diagrams**, binned **Expected Calibration Error (`ECE`, Eq. 3)**, **Maximum Calibration Error (`MCE`, Eq. 5)**, and **NLL (`Eq. 6`)**; benchmarks Histogram Binning, Isotonic Regression, BBQ, binary **Platt scaling** (§4.1), Matrix/Vector Scaling, and **Temperature Scaling**. | Increased capacity, BatchNorm, and low weight decay worsen NLL/ECE even while 0/1 classification accuracy rises; scalar Temperature Scaling / Platt scaling effectively restores calibration on validation logits without harming accuracy. | **`VERIFIED` (Full 10-page PMLR OA PDF & BibTeX).** *Implementation distinction:* Guo et al. uses `M = 15` bins and temperature scaling on multiclass DNNs; FoG-Trust computes `M = 10` bin ECE + Brier score for binary Platt-calibrated tabular models. | Basis for FoG-Trust's `expected_calibration_error`, Brier tracking, and raw-vs-Platt audit (`classification.py`). |

---

## 3. Verified Supervisor Reference Literature (Preserved for Phase 8 Department Verification)

*(Preserved cleanly from Phase 2; current institutional appointments, lab openings, and admission eligibility remain scheduled for explicit official verification in Phase 8 / Stage 7.7 prior to professor outreach.)*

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

## 4. Nine-Theme Literature Synthesis & Positioning Matrix (Responsibility B)

| Theme | Verified Evidence & Methods (`Refs 1–9`) | Established Findings & Literature Limitations | Relationship & Specific Empirical Position of FoG-Trust |
|---|---|---|---|
| **1. FoG Detection Using Wearable IMUs** | Classical Freeze Index spectral ratio + energy thresholds (`Bächlin 2010` `[4]`), time/FFT/PCA Random Forests (`Borzì 2025` `[2]`, `Cheng 2026` `[6]`), XGBoost (`[6]`), 1D-CNN & CNN-LSTM (`[2, 6]`), and GAF 2D-CNN (`Soumma 2025` `[5]`). | Deep models (`1D-CNN` AUROC `0.912` in `[2]`, `0.84` LOSO in `[6]`; `IG` `58–61%` on `3–8 Hz` band in `[6]`) improve discrimination over basic features under fixed training protocols, yet cross-source transfer degrades sharply (`0.84 -> 0.80 / 0.61` in `[6]`) and small cohort sizes ($n=10–22$ in `[1, 2, 4, 6]`) constrain statistical power. | Builds directly on `[4]` (`freeze_index`) and `[1, 2]` (`FoG-STAR`, `ankleL_gyro` ref), intentionally choosing interpretable tabular models (`RF`, `HistGB`) on a unified 22-subject LOSO protocol (`configs/default.yaml`) rather than claiming a novel deep detector. |
| **2. Multi-Sensor & Multi-Location Gait Monitoring** | Systematic body-location comparisons across ankles, thigh, lower back (`L3–L5`), and wrist (`Borzì 2025/2026` `[1, 2]`, `Cheng 2026` `[6]` 9-ch `S1` vs. trunk). | Ankle sensors outperform back and wrist in `[2]` (`AUC 0.911–0.924` vs. `0.774` back, `0.638` wrist), ankle gyro beats ankle acc (`p<0.001`), and `1` ankle sensor approaches 4-IMU accuracy in `[2]` (`p=0.10`), though single-ankle symmetry depends on turning direction. Single-sensor systems reduce wearability burden (`[5, 6]`) while trading off redundancy. | Quantifies 6-channel vs. 24-channel LOSO ablations at fixed model capacity (`150` RF trees), finding higher pooled F1 on `ankleR_only D` (`0.7597`) vs. `all_4_imus D` (`0.7074`) yet non-significant subject-level F1 ($p=0.3942$) and significantly higher false alarms (`105.04` vs. `63.68` FA/hr, $p=0.0176$). |
| **3. Sensor Missingness & Communication Failures** | BLE smartphone WBAN telemetry (`Demrozi 2023` `[3]`), raw `NaN` retention (`Borzì 2026` `[1]`), and multi-axis dropout resilience (`Soumma 2025` `[5]`). | `[1]` reports mostly `<100 ms` MCAR bursts (`3.1%–8.2%`) and rare multi-second gaps confined to `1–2` IMUs; `[5]` addresses single-axis loss via dynamic weight transfer on clean-resampled `tdcsfog` without modeling BLE temporal bursts or multi-node coupling. **Audit gap confirmed:** released Zenodo v3.0 `sensor_data.csv` exhibits `177` macro-outages (`10.52–77.62 s`), `0.0% <= 100 ms`, `ankleL–back` co-drop $\phi=0.480$, and `1.006%` 3-node simultaneous loss. | **Core positioning focus:** Empirically quantifies FoG-STAR's real co-failure structure (`data_audit.json`) and evaluates natural outages separately from leak-free, held-out-only Markov burst (`100–1000 ms`) and empirical dropout replay benchmarks. |
| **4. Sensor Reliability & Signal Quality Assessment** | Raw packet counts/rate checks (`[1]`); per-axis model F1 sorting (`[5]`). **Verified gap:** none of `[1–9]` define an explicit window-level structural/continuity/purity signal quality metric decoupled from predictive uncertainty. | Standard FoG pipelines (`[2, 5, 6]`) assume complete windows, silently extrapolate across missing intervals, or perform complete-case filtering, obscuring coverage loss behind survivorship bias. | Formulates a transparent `0–100` heuristic `sensor_quality_score` (`completeness`, `usable_channels`, `continuity`, `purity`) and structural channel guard (`minimum_usable_channels=6`), while transparently reporting its trade-offs (`AURC = 0.0903` `D` vs. `0.0852` `B` when `RF` tolerates minor gaps). |
| **5. Uncertainty-Aware Classification & Abstention** | Binary sigmoid Platt scaling (`Platt 2000` `[8]`), modern miscalibration & `ECE`/Reliability Diagrams (`Guo et al. 2017` `[9]`), selective rejection $(f,g)$ (`Geifman & El-Yaniv 2017` `[7]`), and cross-cohort threshold failure (`Cheng 2026` `[6]`). | `[6]` proves discrimination (`AUROC`) transfers externally far better than probability calibration/thresholds (`sensitivity 0.001–0.136` at fixed `0.5`). `[7]` introduces reject-option risk control on vision DNNs (`SR`, `MC-Dropout`), and `[9]` warns NLL/ECE diverges from 0/1 error, yet neither applies joint `quality × calibrated-confidence` abstention to wearable FoG. | Combines grouped inner-OOF Platt calibration (`Brier`, `10`-bin `ECE`) with a 2D Trust Gate explicitly distinguishing `ABSTAINED — SENSOR DROPOUT` from `ABSTAINED — AMBIGUOUS MOTION`, without claiming invention of Platt scaling or selective prediction. |
| **6. Hierarchical Sensor Fallback & Sensor Redundancy** | Multi-branch/multi-sensor evaluation (`[2, 6]`) and single-sensor Dynamic Weight Transfer (`Soumma 2025` `[5]`, Algorithm 1). | `[5]` switches among `3` single-axis CNN models (`AccV -> AccAP -> AccML`) trained independently on `tdcsfog`; `[2, 6]` benchmark fixed subsets separately rather than dynamic runtime fallback across 4 anatomical IMU nodes under packet loss. | Implements 7-tier empirical fallback (`all_4_imus -> ankles_and_back -> dual_ankle -> ankleR_only -> ankleL_only -> back_only -> wrist_only`) trained strictly on tier-available windows and proves **where** fallback helps: on severe empirical replay (`32.59%` miss), `C+D` recovers coverage (`80.09%` vs. `60.40%`, $p=0.0033$) and eliminates sensor-loss misses (`0/101` vs. `29/101`) at higher `FA/hr` (`111.60` vs. `68.27`), whereas natural `4-IMU D` needs no fallback. |
| **7. Event-Level FoG Detection & False Alarm Evaluation** | Online episode scoring (`[4]`), consecutive-window aggregation & causal/non-causal lag analysis (`Borzì 2025` `[2]`), episode detection `DFE` (`[5]`), and causal `5`-window median filter latency/FP sweeps (`Cheng 2026` `[6]` `Table S4/S6`). | Both `[2]` (`65.3%` false events; `46%` stance / `36%` turning FPs; `23.4%` single-window FPs) and `[6]` (causal median filter drops FPs `3–7×` while hurting episode recall & latency) prove high window discrimination still suffers clinically prohibitive `FA/hr` and that stance/turning closely mimics akinetic/freezing kinematics. | Replaces non-causal overlap latency with strict causal delay (`window_end_ms - gt_start_ms > 0 ms`, median `383.3–1083.3 ms`), builds a 3-state event engine (`NO_FOG` / `FOG` / bounded `UNCERTAIN_GAP`) attributing misses to `Model Error` vs. `Sensor Loss`, and confirms `Turn` (`16.2–16.4%`) / `Stand` (`15.6%`) FP sources + `k=2` persistence trade-off (`63.68 -> 45.30 FA/hr`). |
| **8. Risk–Coverage Analysis & Reliability-Aware Prediction** | Risk–coverage curves $\phi(f,g)$ vs. selective risk $R(f,g)$ and `SGR` bounds (`Geifman & El-Yaniv 2017` `[7]`, citing `El-Yaniv & Wiener 2010`). | Prior FoG evaluations (`[2, 5, 6]`) report metrics on static/filtered window sets without fixing a uniform denominator or plotting Risk–Coverage curves across missing-data policies. | Evaluates all missing-data policies on an identical fixed `10,599`-window universe (`AURC`, operating coverage %, and covered selective error), transparently exposing when `trust_2d` rank order matches or differs from `confidence_only` (`0.0903` vs. `0.0852`; natural `C=C+D=0.1092`). |
| **9. Edge Computing & Computational Efficiency** | Low-power Android BLE WBAN (`Demrozi 2023` `[3]`), compact Keras 1D-CNN (`35 KB`, `8.3 K` params, `60 ms` single-window inference in `Borzì 2025` `[2]`), and TFLite mobile sync (`Soumma 2025` `[5]`, `11.3 s/epoch`). | Existing FoG papers rarely separate pure classifier inference latency from preprocessing/feature-extraction latency and peak process RAM under unified single-thread CPU benchmarking. | Profiles `NumPy` inference, feature-extraction, total E2E single-window latency, serialized footprint, and 64-bit peak RSS (`1728–3152 MB`): `HistGB` achieves `1.889 ms` inference & `0.29 MB`, while honestly documenting that 24-ch feature extraction prevents `<10 ms` 4-IMU E2E (`10.19–22.84 ms`). |

---

## 5. Refined Research Gap Synthesis & Novelty Guardrails

### What FoG-Trust Does **NOT** Claim to Invent
Given **Bächlin et al. (2010)** `[4]`, **Demrozi et al. (2023)** `[3]`, **Borzì et al. (2025, 2026)** `[1, 2]`, **Soumma et al. (2025 / FOGSense)** `[5]`, **Cheng et al. (2026)** `[6]`, **Geifman & El-Yaniv (2017)** `[7]`, **Platt (2000)** `[8]`, and **Guo et al. (2017)** `[9]`, FoG-Trust explicitly **must NOT** claim to have invented:
1. Wearable IMU-based FoG detection or the spectral Freeze Index (`[4]`).
2. Multi-location wearable gait monitoring or sensor placement comparisons (`[1, 2, 6]`).
3. Leakage-controlled LOSO evaluation, calibration checks, or XAI attribution (`[2, 5, 6]`).
4. Handling missing sensor axes or single-sensor fallback in general (`[5]`).
5. Selective prediction / risk–coverage rejection or sigmoid/ECE calibration (`[7, 8, 9]`).

### Verified Focused Contribution of FoG-Trust (`v1.0.0` Audited Baseline)
FoG-Trust's verified contribution lies in the **leakage-controlled, systematic empirical synthesis and fixed-universe evaluation** of quality-aware abstention and hierarchical multi-IMU routing under **both natural macro-outages and correlated simulated BLE bursts**, specifically combining:
1. **Audit-Driven BLE Co-Failure Characterization:** Measuring real `NaN` macro-outage anatomy (`10.52–77.62 s`), elevated missingness during FoG (`17.69%` vs. `14.66%`), and `ankleL–back` coupling ($\phi=0.480$) in released FoG-STAR CSVs alongside controlled test-only Markov bursts (`100–1000 ms`) and leak-free empirical replay.
2. **Survivorship-Bias-Free Strategy Benchmarking:** Comparing observed-only (`A`), bounded short-gap recovery (`B`), calibrated 2D quality × confidence gating (`D`), and 7-tier hierarchical routing (`C` / `C+D`) over the identical `10,599`-window cohort with explicit coverage, Brier/ECE, and Risk–Coverage (`AURC`) reporting.
3. **Three-State Causal Event Reconstruction & Severity Attribution:** Keeping bounded dropouts in `UNCERTAIN_GAP` (preventing episode splitting or silent `NO_FOG` coercion), enforcing causal onset lag (`window_end_ms - gt_start_ms > 0 ms`), and separating *Model Error* from *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia* alongside complete E2E CPU profiling.

---

## 6. Verified BibTeX Register (`Refs 1–9`, Audit-Synchronized)

```bibtex
@article{borzi2026fogstar,
  title   = {A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease},
  author  = {Borz{\`\i}, Luigi and Demrozi, Florenc and Bacchin, Ruggero Angelo and Turetta, Cristian and Tebaldi, Michele and Sigcha, Luis and Zolfaghari, Samaneh and Rinaldi, Domiziana and Fazzina, Giuliana and Balestro, Giulio and Picelli, Alessandro and Pravadelli, Graziano and Olmo, Gabriella and Tamburin, Stefano and Lopiano, Leonardo and Artusi, Carlo Alberto},
  journal = {Scientific Data},
  volume  = {13},
  number  = {1},
  pages   = {305},
  year    = {2026},
  doi     = {10.1038/s41597-026-06645-1}
}

@article{borzi2025freezing,
  title   = {Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model},
  author  = {Borz{\`\i}, Luigi and Demrozi, Florenc and Bacchin, Ruggero Angelo and Turetta, Cristian and Sigcha, Luis and Rinaldi, Domiziana and Fazzina, Giuliana and Balestro, Giulio and Picelli, Alessandro and Pravadelli, Graziano and Olmo, Gabriella and Tamburin, Stefano and Lopiano, Leonardo and Artusi, Carlo Alberto},
  journal = {Journal of Parkinson's Disease},
  volume  = {15},
  number  = {1},
  pages   = {163--181},
  year    = {2025},
  doi     = {10.1177/1877718X241302766}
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

@inproceedings{soumma2025fogsense,
  title     = {Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors},
  author    = {Soumma, Shovito Barua and Alam, S M Raihanul and Rahman, Rudmila and Mahi, Umme Niraj and Mamun, Abdullah and Mostafavi, Sayyed Mostafa and Ghasemzadeh, Hassan},
  booktitle = {2025 47th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)},
  pages     = {1--7},
  year      = {2025},
  doi       = {10.1109/EMBC58623.2025.11254302},
  note      = {PMID: 41336735; arXiv:2411.11764}
}

@article{cheng2026explainable,
  title   = {Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study},
  author  = {Cheng, Qiufeng and Zhang, Guifeng and Wang, Fengyun and Zhang, Jingjing},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-81436-7},
  note    = {Early Access Accepted Manuscript Preview, published online 23 Nov 2026; volume/article number pending Version of Record}
}

@inproceedings{geifman2017selective,
  title     = {Selective Classification for Deep Neural Networks},
  author    = {Geifman, Yonatan and El-Yaniv, Ran},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  editor    = {I. Guyon and U. Von Luxburg and S. Bengio and H. Wallach and R. Fergus and S. Vishwanathan and R. Garnett},
  volume    = {30},
  pages     = {4878--4887},
  year      = {2017},
  publisher = {Curran Associates, Inc.},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf}
}

@incollection{platt2000probabilities,
  title     = {Probabilities for {SV} Machines},
  author    = {Platt, John C.},
  booktitle = {Advances in Large-Margin Classifiers},
  editor    = {Smola, Alexander J. and Bartlett, Peter L. and Sch{\"o}lkopf, Bernhard and Schuurmans, Dale},
  pages     = {61--74},
  year      = {2000},
  publisher = {The MIT Press},
  isbn      = {9780262194488},
  doi       = {10.7551/mitpress/1113.003.0008},
  note      = {Precursor 1999 manuscript circulated as "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods"}
}

@inproceedings{guo2017calibration,
  title     = {On Calibration of Modern Neural Networks},
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  editor    = {Precup, Doina and Teh, Yee Whye},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70},
  pages     = {1321--1330},
  year      = {2017},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v70/guo17a.html}
}
```
