# FoG-Trust — Supervisor Research Summary

> **Scope:** Offline research prototype on public `FoG-STAR` data; not a clinical/diagnostic device.
> **Audit (`POST_AUDIT_VERIFICATION_REPORT.md`):** **PASS** (44 pytest tests passed; 4 expected warnings).

## Problem & FoG-STAR Audit (n = 22, 329,027 samples, 101 episodes)
- **Failure Gap:** Standard classifiers extrapolate across BLE outages or drop bad frames; FoG-Trust pairs empirical outage replay with calibrated 2D abstention and fallback.
- **Dataset Audit:** CSV timestamps use **seconds** (`60.0 Hz`, not `ms` per README); all `177` `NaN` runs are multi-second macro-outages (`10.52–77.62 s`, `0% <= 100 ms`), with `ankleL–back` co-drop ($\phi=0.480$) vs. independent `wrist` ($\phi=-0.041$) and `0%` 4-node loss.

## Architecture & Leakage-Controlled Protocol
1. **Strict 22-LOSO (`10,599` windows, `2.0 s`/`0.5 s`):** Train-only scaling, imputation, Platt, & gates.
2. **2D Gate & Delay:** `TRUSTED PREDICTION`, `ABSTAINED — SENSOR DROPOUT`, `ABSTAINED — AMBIGUOUS MOTION`; `AURC`; lag (`window_end_ms - gt_start_ms`, 383.3–1083.3 ms across natural/gated runs).
3. **Hierarchical Fallback (`C`/`C+D`):** Routes 7 trained IMU tiers (`All 4` to `wrist`), bridges bounded `UNCERTAIN_GAP`s, & splits *Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, *Akinesia*.

## Post-Audit Findings (`configs/default.yaml`; pooled metrics, subj. Wilcoxon $p$, `n <= 22`)
- **Stage 1 (`RF`, `4-IMU`):** `D` raises F1 (`0.6424->0.7074`), PR-AUC (`0.6287->0.6531`), Spec (`0.8809->0.9202`; subj. $p=0.0012$), & cuts `FA/hr` (`79.43->63.68`; subj. $p=0.0311$) at `80.68%` cov (`78/101` vs. `88/101` `B`; `k=2` `FA/hr=45.30`).
- **Efficiency (`HistGB`, `0.29 MB`):** `1.89 ms` model (`6.4x` faster, `18.8x` smaller vs. RF `12.00 ms`/`5.50 MB`; `F1=0.7200`, `PR-AUC=0.7255`, `FA/hr=107.66`); 24-ch features leave CPU E2E `13.74 ms` (`>10 ms`).
- **Multi-Node Rescue:** Clean `4-IMU D` matches/beats `C+D` (`80.68%` vs. `78.43%`, subj. $p=0.5446$; `63.68` vs. `93.22` FA/hr, subj. $p=0.0100$). On **empirical replay** (`32.59%` miss), `A` (`9.43%`), `B` (`F1=0.4517, ECE=0.1120`), & `D` (`60.40%`, `29/101` sensor-loss) fall; **`C+D` yields `0/101` sensor-loss-attributed misses (`20/101` model-error; `81/101` detected)**, `80.09%` cov (subj. $p=0.0033$), & `F1=0.6590` (`111.60` FA/hr, subj. $p=0.0111$).
- **Burst Stress & Scope (`Markov 100ms`, `26.44%` miss):** `A` `0%`, `B` `98.02%` (`89/101`), `D` `F1=0.7043` (`73.29%`). `ankleR_only D` (`F1=0.7597`) vs. `4-IMU D` is n.s. (subj. $p=0.3942$; `105.04` FA/hr, subj. $p=0.0176$); $p$-values test paired subject diffs, not pooled metrics; 22-LOSO (`n=16` FoG) != `11/5/6`.

**Sources:** Borzì et al. (2026) *Sci. Data* 13:305 (`10.1038/s41597-026-06645-1`; Zenodo `17838806`); Demrozi et al. (2023) *IEEE TETC* (`10.1109/TETC.2023.3274189`); Bächlin et al. (2010) *IEEE TITB* (`10.1109/TITB.2009.2036165`); Geifman & El-Yaniv (2017, `arXiv:1705.08500`).
