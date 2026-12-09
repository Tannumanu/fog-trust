# FoG-Trust — 1-Page Research Summary for Prospective Supervisors

> **Scope Disclaimer:** Retrospective research prototype analyzing the public FoG-STAR dataset; not a clinical or diagnostic device.

## Core Problem
Wearable inertial monitoring of Freezing of Gait (FoG) in Parkinson's disease depends on wireless Bluetooth Low Energy (BLE) links that experience both short packet losses and prolonged node dropouts. Standard classifiers assume complete inputs or silently extrapolate across missing intervals—emitting confident `NO_FOG` outputs even when sensors disconnect.

## Empirical Discovery from FoG-STAR Audit (n = 22, 329,027 samples)
- **Timestamp & Schema Audit:** Released `sensor_data.csv` encodes timestamps in seconds (`1/60 s`, `60.0 Hz`) despite README summary documentation stating milliseconds.
- **Failure Anatomy:** All `177` natural `NaN` runs are prolonged multi-second dropouts (`10.5–77.6 s`), with strong co-failure between `ankleL` and `back` ($\phi = 0.480$), whereas `wrist` drops independently ($\phi = -0.041$). `0.0%` of samples lose all 4 IMUs simultaneously.

## Proposed Architecture & Evaluation Protocol
1. **Strict 22-Subject LOSO Cross-Validation:** Zero subject leakage; imputation, scaling, grouped Platt sigmoid calibration, and thresholds fit strictly on training participants.
2. **Two-Dimensional Trust Gate:** Separates `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, and `ABSTAINED — AMBIGUOUS MOTION` on a fixed test universe evaluated via Risk–Coverage curves (AURC).
3. **Hierarchical Sensor-Subset Routing:** Dynamically falls back across trained IMU subsets (`All 4` → `Ankles+Back` → `Dual-Ankle` → `Single-Ankle` / `Back` / `Wrist`) when peripheral nodes fail.
4. **Three-State Event Attribution:** Links `FOG → UNCERTAIN_GAP → FOG` without false episode splitting, attributing missed episodes to *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*.

## Headline Measured LOSO Outcomes
- **`stage1_random_forest_all_4_imus` / `strategy_a_observed_only`:** Coverage `84.8%` | Window F1 `0.624` | PR-AUC `0.634` | AURC `0.099` | Detected `67/101` (ModelErr=`11`, SensorLoss=`23`) | FA/hr `115.54`
- **`stage1_random_forest_all_4_imus` / `strategy_b_short_gap_interp`:** Coverage `100.0%` | Window F1 `0.626` | PR-AUC `0.645` | AURC `0.099` | Detected `88/101` (ModelErr=`13`, SensorLoss=`0`) | FA/hr `137.86`
- **`stage1_random_forest_all_4_imus` / `strategy_d_trust_gate`:** Coverage `78.5%` | Window F1 `0.710` | PR-AUC `0.687` | AURC `0.099` | Detected `78/101` (ModelErr=`18`, SensorLoss=`5`) | FA/hr `70.90`
- **`stage2_hierarchical_routing_rf` / `strategy_c_hierarchical_fallback`:** Coverage `100.0%` | Window F1 `0.618` | PR-AUC `0.660` | AURC `0.117` | Detected `87/101` (ModelErr=`14`, SensorLoss=`0`) | FA/hr `145.74`
- **`stage2_hierarchical_routing_rf` / `strategy_cd_fallback_plus_trust_gate`:** Coverage `82.8%` | Window F1 `0.699` | PR-AUC `0.702` | AURC `0.117` | Detected `81/101` (ModelErr=`20`, SensorLoss=`0`) | FA/hr `86.66`
- **`stage2_ablation_ankleR_rf` / `strategy_a_observed_only`:** Coverage `96.5%` | Window F1 `0.682` | PR-AUC `0.669` | AURC `0.136` | Detected `91/101` (ModelErr=`10`, SensorLoss=`0`) | FA/hr `170.69`
- **`stage2_ablation_ankleR_rf` / `strategy_b_short_gap_interp`:** Coverage `97.1%` | Window F1 `0.682` | PR-AUC `0.669` | AURC `0.136` | Detected `91/101` (ModelErr=`10`, SensorLoss=`0`) | FA/hr `170.69`
- **`stage2_ablation_ankleR_rf` / `strategy_d_trust_gate`:** Coverage `77.0%` | Window F1 `0.757` | PR-AUC `0.705` | AURC `0.136` | Detected `79/101` (ModelErr=`22`, SensorLoss=`0`) | FA/hr `100.44`
- **`stage2_synthetic_markov_100ms` / `strategy_a_observed_only`:** Coverage `0.0%` | Window F1 `N/A` | PR-AUC `N/A` | AURC `0.130` | Detected `0/101` (ModelErr=`0`, SensorLoss=`101`) | FA/hr `0.00`
- **`stage2_synthetic_markov_100ms` / `strategy_b_short_gap_interp`:** Coverage `98.6%` | Window F1 `0.617` | PR-AUC `0.640` | AURC `0.123` | Detected `89/101` (ModelErr=`12`, SensorLoss=`0`) | FA/hr `148.36`
- **`stage2_synthetic_markov_100ms` / `strategy_d_trust_gate`:** Coverage `65.8%` | Window F1 `0.697` | PR-AUC `0.706` | AURC `0.123` | Detected `66/101` (ModelErr=`12`, SensorLoss=`23`) | FA/hr `71.56`
