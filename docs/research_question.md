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

- **Retrospective public benchmark only:** Experiments evaluate public FoG-STAR recordings (n = 22 participants in structured lab mobility tasks).
- **Non-clinical prototype:** FoG-Trust is not a diagnostic system, treatment recommender, or real-time patient-safety device.
