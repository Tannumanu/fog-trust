# Research Questions and Hypotheses — FoG-Trust

## Problem Statement

Wearable inertial measurement units (IMUs) support objective monitoring of Freezing of Gait (FoG) in Parkinson's disease outside short clinical consultations. In realistic multi-node Wireless Body Area Networks (WBANs) operating over Bluetooth Low Energy (BLE), packet loss and temporary node dropouts cause incomplete sensor streams. Standard FoG classifiers assume complete inputs or silently extrapolate across missing intervals—emitting confident predictions even when critical motion evidence is absent.

**FoG-Trust** investigates how naturally occurring BLE transmission losses in the multi-sensor **FoG-STAR** dataset affect FoG detection, and evaluates whether a quality-aware, failure-tolerant pipeline can improve reliability through short-gap recovery, sensor-subset fallback, and two-dimensional quality-and-confidence abstention.

---

## Core Research Questions

### RQ1 — Empirical Anatomy & Impact of Natural BLE Loss
> *What is the empirical structure of BLE packet loss in FoG-STAR (gap duration distribution, node independence vs. co-failure, and relationship to FoG state), and how does it degrade patient-independent window- and event-level FoG detection?*

- **H1:** Short BLE gaps (<100 ms) are frequent and largely recoverable, whereas longer or multi-node outages degrade recall—particularly for low-amplitude manifestations such as akinesia—if ignored or filled indiscriminately.

### RQ2 — Comparison of Missing-Data Handling Strategies
> *Under strict Leave-One-Subject-Out (LOSO) evaluation on a fixed test universe, how do observed-only filtering, bounded short-gap interpolation with missingness masks, available-sensor fallback, and quality-gated abstention compare on window-level PR-AUC/F1 and event-level sensitivity vs. false alerts per hour?*

- **H2:** Bounded short-gap interpolation paired with explicit missingness indicators outperforms naive deletion or unbounded filling, while hierarchical sensor-subset fallback preserves predictions when individual peripheral nodes drop out.

### RQ3 — Selective Prediction & Two-Dimensional Abstention (Risk–Coverage Trade-off)
> *Does combining an interpretable input-quality gate with grouped-calibrated model confidence reduce selective error on issued predictions, and what proportion of windows/episodes are left in `ABSTAINED — SENSOR DROPOUT` or `ABSTAINED — AMBIGUOUS MOTION`?*

- **H3:** A two-dimensional trust gate reduces selective error and separates *missed episodes due to model failure* from *uncertain episodes due to sensor loss*, creating a quantifiable Risk–Coverage trade-off measured via Area Under the Risk–Coverage Curve (AURC).

### RQ4 — Lightweight Edge Feasibility & Protocol-Aware Benchmarking
> *Can a lightweight tree-based quality-aware pipeline run within sub-10 ms single-window CPU latency and a compact memory footprint, and how does it compare against a single-ankle reference protocol under uniform LOSO evaluation?*

- **H4:** A compact Random Forest pipeline with interpretable time/spectral features can meet real-time laptop/edge latency budgets while offering transparent diagnostics prior to introducing heavier deep architectures.

---

## Research Scope Boundaries

- **Retrospective public benchmark only:** Experiments evaluate public FoG-STAR recordings ($n = 22$ OFF-medication participants in structured lab mobility tasks).
- **Non-clinical prototype:** FoG-Trust is not a diagnostic system, treatment recommender, or real-time patient-safety device.

---

## Post-Audit Empirical Outcome Mapping (`v1.0.0`, Baseline `540e5a4`)

- **H1 (`CE-04`, `CE-08`):** Published FoG-STAR text `[1]` describes short `<100 ms` BLE gaps, whereas the released Zenodo v3.0 `sensor_data.csv` retains exclusively `177` macro-outages (`10.52–77.62 s`, `0.0% <= 100 ms`, `ankleL–back` $\phi = 0.480$). Both natural macro-outages and held-out Markov bursts (`100–1000 ms`) were therefore evaluated separately.
- **H2 & H3 (`CE-17`–`CE-22`):** On natural data, fixed `4-IMU Strategy D` raises specificity (`0.9202`, $p = 0.0012$) and cuts `FA/hr` (`63.68`, $p = 0.0311$) without needing fallback (`Hier C+D` $p = 0.5446$ NS vs. `D`). Under held-out multi-node **Empirical Replay** (`32.59%` mean `raw_missing_fraction`), `Hier C+D` rescues coverage (`80.09%` vs. `60.40%`, $p = 0.0033$) and eliminates sensor-loss-attributed misses (`0/101` vs. `29/101`), at higher `FA/hr` (`111.60` vs. `68.27`, $p = 0.0111$).
- **H4 (`CE-13`, `CE-28`, `CE-31` `NOT SUPPORTED`):** Compact `HistGB` (`0.29 MB`) achieves `1.889 ms` NumPy inference, **but sub-`10 ms` 4-IMU end-to-end CPU latency is refuted (`10.19–22.84 ms` on clean 4-IMU pipelines due to `9.31–12.08 ms` feature extraction)**; 3-channel single-sensor `HistGB` remains an unbenchmarked hypothesis (`CE-34` `UNVERIFIED`).
