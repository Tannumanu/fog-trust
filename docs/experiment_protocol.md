# Experimental Protocol — FoG-Trust

> **Status:** Locked after Step 1 FoG-STAR audit (`results/data_audit.json`, `docs/data_audit_report.md`) and traced against frozen baseline `540e5a4` / [CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md).

## Audit-Driven Protocol Decisions
1. **Timestamp Conversion:** `sensor_data.csv` stores `timestamp` in **seconds** (`dt = 1/60 s = 16.6667 ms`), not milliseconds; all duration/window calculations convert `timestamp * 1000` to milliseconds consistently.
2. **LOSO Fold Handling for 6 Non-FoG Participants:** Subjects `6, 7, 8, 10, 14, 18` have `0` FoG episodes. In those 6 LOSO folds, sensitivity/PR-AUC/F1 are marked `N/A` while **Specificity** and **False Alerts/Hour** are reported directly; overall metrics are computed on pooled out-of-fold predictions across all 22 participants.
3. **Why Both Short-Gap Recovery & Sensor Fallback Are Required:** Natural `NaN` runs in the released CSV are all multi-second macro-outages (`10.52 s – 77.62 s`), where short-gap interpolation recovers `0%`—proving sensor-subset fallback (`ankleR`, `wrist`, `back`, `ankleL`) and `INSUFFICIENT_DATA` abstention are essential naturally, while bounded short-gap interpolation (`<= 100 ms`) addresses realistic BLE burst stress tests (`100–1000 ms`).

## 1. Anti-Leakage Mandate
1. **Group Split First:** Every experiment groups by `subjectID` using Leave-One-Subject-Out (LOSO) cross-validation (`LeaveOneGroupOut`), or explicitly documented `GroupKFold`.
2. **No Cross-Fold Windows:** Windows are constructed strictly within contiguous `(subjectID, sessionID, taskID)` trials and never bridge trial or participant boundaries.
3. **Training-Fold-Only Fitting:** Imputers, feature scalers, probability calibrators (`CalibratedClassifierCV(method="sigmoid")` via inner grouped splits), probability decision thresholds, and 2D Trust Gate abstention thresholds are fitted strictly on training subjects in each fold.
4. **Clean Test Isolation:** Synthetic BLE corruption (when enabled in Failure Lab) is applied to the held-out participant copy only after fold splitting; natural missingness is preserved untouched as the natural-loss benchmark.

## 2. Windowing & Feature Representation
- **Sampling Rate:** 60 Hz (verified by `audit_timestamps`).
- **Window Length / Stride:** 2.0 s (120 samples) / 0.5 s (30 samples; 75% overlap).
- **Window Label Rule:** `fog == 1` fraction $\ge 0.25$ (with sensitivity checks at `0.10` and `0.50`).
- **Interpretable Feature Set:** Per-channel time-domain summaries (mean, std, min, max, range, RMS, signal energy, median, IQR, zero-crossing rate, mean abs first diff), tri-axial vector magnitude summaries, freeze-band spectral ratio (Freeze Index: 3–8 Hz / 0.5–3 Hz power where complete enough), plus explicit quality/missingness indicators (`missing_fraction`, `longest_gap_ms`, sensor availability flags).

## 3. Missing-Data Strategies (Evaluated on Fixed Test Universe)
- **Strategy A (Observed-Data Baseline):** Predicts only on strictly complete raw windows (`raw_missing_fraction = 0`, excluding `INSUFFICIENT` quality, `84.80%` / `8,988/10,599` on natural data); missing windows count as `ABSTAINED — SENSOR DROPOUT` so coverage is explicitly visible alongside selective risk.
- **Strategy B (Bounded Short-Gap Interpolation + Mask):** Interpolates gaps $\le \text{short\_gap\_limit\_ms}$ (e.g., 100 ms, informed by `data_audit.json`), retains long gaps as `NaN`, and exposes missingness/interpolation masks to the feature extractor.
- **Strategy C (Hierarchical Sensor-Subset Fallback — Stage 2):** Routes each window to the richest pre-trained fallback tier (`all_4_imus` $\rightarrow$ `ankles_and_back` $\rightarrow$ `dual_ankle` $\rightarrow$ `ankleR_only` $\rightarrow$ `ankleL_only` $\rightarrow$ `back_only` $\rightarrow$ `wrist_only`, `7` tiers requiring `minimum_usable_channels = 6`) whose required sensors pass quality checks.
- **Strategy D (Two-Dimensional Trust Gate):** Outputs `FOG`, `NO_FOG`, `ABSTAINED — SENSOR DROPOUT`, or `ABSTAINED — AMBIGUOUS MOTION` using input-quality score $\times$ grouped-calibrated confidence margin.

## 4. Three-State Event Reconstruction & Attribution
Consecutive window states (`NO_FOG`, `FOG`, `UNCERTAIN_GAP`) are converted to episode intervals with bounded bridging (`max_uncertain_bridge_ms`, `merge_gap_seconds`, `min_episode_seconds`). Ground-truth episodes are attributed to:
- `DETECTED`: overlapped by a predicted `FOG` episode.
- `MISSED_MODEL_ERROR`: adequate sensor evidence, predicted `NO_FOG` or `AMBIGUOUS_MOTION`.
- `UNCERTAIN_SENSOR_LOSS`: insufficient sensor evidence (`SENSOR_DROPOUT`) prevented evaluation.
