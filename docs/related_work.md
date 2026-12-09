# Related Work and Research Positioning

## 1. Benchmark Dataset & Reference Baseline

1. **Borzì et al. (2026) — FoG-STAR Dataset & Paper**  
   *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease*, *Scientific Data* 13, 305. DOI: `10.1038/s41597-026-06645-1`; Zenodo record `17838806`.  
   - Introduces 4-IMU recordings (left ankle, right ankle, lower back, wrist; 60 Hz acc + gyro) from 22 people with Parkinson's disease across 7 mobility tasks, with 101 video-annotated FoG episodes and severity classes (*shuffling*, *trembling*, *akinesia*).  
   - Explicitly retains naturally occurring BLE packet drops as `NaN` rather than synthetically interpolating them (reported ~3.1%–8.2% missingness depending on stream, with most gaps <100 ms).  
   - Companion GitHub (`CristianTuretta/FoG-STAR`) includes a single-ankle gyroscope 1D-CNN reference implementation (120 samples, 2 s window, 75% overlap) evaluated on an 11-train / 5-val / 6-test split.

## 2. Prior Literature Preventing Overstated Novelty

2. **Soumma et al. (2025) — FOGSense**  
   *Freezing of Gait Detection Using Gramian Angular Fields and Federated Learning from Wearable Sensors*, IEEE EMBC.  
   - Investigates single-sensor wearable FoG detection, federated learning, and robustness to missing sensor values.  
   - **Positioning implication:** FoG-Trust must **not** claim novelty simply for handling missing IMU data or supporting single-sensor operation.

3. **Cheng et al. (2026) — Leakage-Controlled Cross-Dataset Evaluation**  
   *Explainable deep learning for freezing-of-gait detection from wearable accelerometry: a leakage-controlled cross-dataset external validation study*, *Scientific Reports*. DOI: `10.1038/s41598-026-81436-7`.  
   - Evaluates Random Forest, XGBoost, 1D-CNN, and CNN-LSTM using leakage-controlled LOSO evaluation, external validation, calibration, and explainability.  
   - **Positioning implication:** FoG-Trust must **not** claim novelty solely for using LOSO cross-validation, probability calibration, or explainability.

4. **Bächlin et al. (2010) / UCI Daphnet Dataset**  
   - Earlier foundational 3-accelerometer benchmark (10 participants, 64 Hz) often used for sanity checks, lacking FoG-STAR's four-IMU gyro+acc setup, severity subtypes, and documented BLE transmission dropouts.

## 3. Specific Niche & Focused Contribution of FoG-Trust

Rather than proposing a new deep neural architecture, FoG-Trust contributes a **reproducible, failure-aware evaluation workbench and empirical study** focused on four specific elements together:

1. **Empirical BLE Failure Characterization & Realistic Burst Simulation:** Measuring real inter-node dropout independence vs. co-failure in FoG-STAR and benchmarking both empirical dropout replay and fitted Markov burst corruption (rather than unrealistic i.i.d. random sample deletion).
2. **Survivorship-Bias-Free Strategy Comparison:** Evaluating observed-only, bounded short-gap interpolation + masks, hierarchical sensor-subset fallback, and selective abstention on a **fixed evaluation universe** using Risk–Coverage curves (AURC).
3. **Two-Dimensional Trust Gate & 3-State Event Reconstruction:** Separating `ABSTAINED — SENSOR DROPOUT` from `ABSTAINED — AMBIGUOUS MOTION`, and maintaining an explicit `UNCERTAIN_GAP` state during episode reconstruction so sensor dropouts neither split single freezing episodes nor masquerade as `NO_FOG`.
4. **Severity- & Task-Stratified Attribution:** Distinguishing episodes *missed due to model error* from episodes *uncertain due to sensor loss* across *shuffling*, *trembling*, and *akinesia*.
