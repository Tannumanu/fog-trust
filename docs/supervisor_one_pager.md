# FoG-Trust — 1-Page Research Summary for Prospective Supervisors

> **Scope Disclaimer:** Retrospective offline research prototype analyzing the public FoG-STAR dataset; not a clinical or diagnostic device.
> **Verification:** Post-audit verified across 22 participant-disjoint LOSO folds (`POST_AUDIT_VERIFICATION_REPORT.md`: **PASS**, `44/44` automated checks).

## Core Problem
Wearable Freezing-of-Gait (FoG) detectors operating over wireless Bluetooth Low Energy (BLE) experience both sub-second packet drops and prolonged node disconnections. Standard classifiers assume complete inputs or silently extrapolate across missing intervals—emitting confident `NO_FOG` decisions even when body-worn sensors drop out.

## Empirical Discovery from FoG-STAR Audit (n = 22, 329,027 samples, 101 episodes)
- **Timestamp & Schema Audit:** Released `sensor_data.csv` encodes timestamps in **seconds** (`1/60 s`, `60.0 Hz`) rather than milliseconds as stated in README documentation; all `177` natural `NaN` runs are multi-second macro-outages (`10.52–77.62 s`, `0.0% <= 100 ms`).
- **Cross-Node Failure Physics:** `ankleL` and `back` exhibit strong co-failure ($\phi = 0.480$), whereas `wrist` drops independently ($\phi = -0.041$). `0.0%` of samples lose all 4 IMUs simultaneously.

## Architecture & Verified Protocol
1. **Strict 22-Subject LOSO Cross-Validation:** Zero subject leakage across `10,599` fixed test windows (`2.0 s` windows, `0.5 s` stride); imputation, scaling, grouped Platt calibration, and thresholds fit strictly on training participants.
2. **Two-Dimensional Trust Gate:** Separates `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, and `ABSTAINED — AMBIGUOUS MOTION`, evaluated via Risk–Coverage curves (AURC) and strictly causal episode detection latency (`383.3–1083.3 ms`).
3. **Hierarchical Sensor-Subset Routing (`C` / `C+D`):** Dynamically routes across 7 trained IMU configurations ordered by empirical availability (`All 4` -> `Ankles+Back` -> `Dual-Ankle` -> `ankleR` -> `ankleL` -> `back` -> `wrist`), with test-only synthetic Markov (`100–1000 ms`) and held-out-excluded empirical replay stress tests.
4. **Three-State Episode Attribution:** Bridges `FOG -> UNCERTAIN_GAP -> FOG` across bounded interruptions without false episode splitting, attributing misses to *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*.

## Key Post-Audit Experimental Findings (`configs/default.yaml`: RF 150 trees; HistGB 60 iters)
- **Natural Stage 1 Trust Gate (`RF`, `all_4_imus`):** Strategy `D` lifts F1 (`0.6424 -> 0.7074`), PR-AUC (`0.6287 -> 0.6531`), and specificity (`0.8809 -> 0.9202`, $p=0.0012$) while cutting false alerts (`79.43 -> 63.68` FA/hr, Wilcoxon $p=0.0311$, `n=22`) at `80.68%` coverage (`78/101` events vs. `88/101` for `B`; `k=2` persistence further lowers `FA/hr` to `45.30`).
- **Compact Edge Inference (`HistGB`, `0.29 MB`):** `HistGB` (`60` iters) reaches **`1.89 ms`** NumPy classifier inference (`6.4x` faster, `18.8x` smaller than RF's `12.00 ms` / `5.50 MB`) with `0.7200` F1 / `0.7255` PR-AUC / `87/101` events (`D`, higher `FA/hr=107.66`). End-to-end 4-IMU CPU latency remains `13.74 ms` (`11.85 ms` 24-ch feature extraction), motivating future sub-10 ms single-sensor `HistGB` benchmarks.
- **Why Hierarchical Routing (`C+D`) Matters Under Severe Multi-Node Loss:** On clean natural data, fixed `4-IMU D` matches or outperforms Hierarchical `C+D` (`80.68%` vs. `78.43%` coverage, $p=0.5446$ n.s.; `63.68` vs. `93.22` FA/hr, $p=0.0100$). Under **held-out empirical multi-node dropout replay** (`32.59%` missing), monolithic Strategy `A` collapses (`9.43%` cov), Strategy `B` degrades (`F1=0.4517`, `ECE=0.1120`), and monolithic `D` loses `29/101` events (`60.40%` cov, `F1=0.5987`), whereas **Hierarchical `C+D` eliminates sensor-loss misses (`0/101`)**, recovering `80.09%` coverage ($p=0.0033$), `81/101` events ($p=0.0033$), and `F1=0.6590` (`111.60` FA/hr, $p=0.0111$).
- **Controlled Short-Burst Stress (`Markov 100 ms`, `26.44%` missing):** Naive complete-case `Strategy A` drops to `0.00%` coverage (`0/101`), while `Strategy B` preserves `98.02%` coverage (`89/101`) and `Strategy D` retains `F1=0.7043` (`73.29%` cov, `69/101`).
- **Single-Sensor & Scope Caveats:** `ankleR_only D` attains highest pooled window F1 (`0.7597`, non-sig vs. `4-IMU D` $p=0.3942$, higher `FA/hr=105.04`, $p=0.0176$); `22`-subject LOSO (`n=16` symptomatic) is distinct from the original FoG-STAR `11/5/6` split.
