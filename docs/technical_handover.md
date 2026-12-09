# FoG-Trust — Technical Handover & Architecture Guide

## 1. End-to-End Data & Evaluation Pipeline

1. **Ingestion & Schema Validation (`src/fogtrust/data/`)**
   - `loader.py` & `schema.py` verify all 31 expected columns of `sensor_data.csv` (`timestamp`, 24 IMU axes across `ankleL`, `ankleR`, `back`, `wrist`, `activity`, `fog`, `fog_severity`, `subjectID`, `sessionID`, `taskID`) and the 10 verified columns of `clinical_data.csv` (using actual header names `fes-i`, `pdq8`).
   - `audit.py` computes SHA-256 checksums, auto-detects timestamp units (`seconds` in FoG-STAR, scaled `×1000` to ms), measures contiguous `NaN` gap run distributions, and computes cross-node Phi failure correlation matrices (`results/data_audit.json`, `docs/data_audit_report.md`).

2. **Quality & Preprocessing (`src/fogtrust/quality/`, `src/fogtrust/preprocessing/`)**
   - `imputation.py` implements `bounded_short_gap_interpolate`, which linearly fills **only** strictly interior `NaN` runs `<= short_gap_limit_ms` within each `(subjectID, sessionID, taskID)` trial and outputs a boolean `interpolated_mask_df`. Long outages remain `NaN` so they are never silently hallucinated.
   - `windowing.py` generates non-crossing sliding windows (`2.0 s` / `0.5 s` stride) strictly within contiguous trials and splits at any timestamp jump. Metadata columns are stored separately in `WindowDataset.metadata`.
   - `quality_score.py` & `availability.py` compute an auditable 0–100 `sensor_quality_score`, `usable_channel_count`, `available_imu_count`, and categorical states (`GOOD`, `DEGRADED`, `INSUFFICIENT`).

3. **Interpretable Feature Extraction (`src/fogtrust/features/extract.py`)**
   - Computes 11 per-channel time-domain statistics (`mean`, `std`, `min`, `max`, `range`, `rms`, `energy`, `median`, `iqr`, `madiff`, `zcr`), tri-axial vector magnitude summaries, and Freeze Index (`3–8 Hz / 0.5–3 Hz` power ratio) alongside explicit `missing_frac`, `interp_frac`, and `is_unavailable` flags.
   - Completely unavailable channels emit `NaN` so `SimpleImputer(strategy="median")` inside each LOSO training fold fits exclusively on training participants.
   - `FORBIDDEN_METADATA_COLUMNS` assertions enforce zero leakage of IDs, timestamps, or labels into `X`.

4. **Leakage-Free LOSO Training & Grouped Calibration (`src/fogtrust/models/`)**
   - `train.py` runs outer `LeaveOneGroupOut` grouped by `subjectID`. Within each outer training fold, `StratifiedGroupKFold` collects inner out-of-fold probabilities to fit a Platt sigmoid calibrator (`LogisticRegression` on logit scores) and tune `decision_threshold`, `confidence_margin`, and `quality_abstention_threshold`.
   - `predict.py` profiles serialized `.joblib` size and single-window CPU latency (`n_jobs=1`, `time.perf_counter()`, warm-up + 200 repeats).

5. **Strategies, Hierarchical Routing & Stress Testing (`src/fogtrust/robustness/`)**
   - `strategies.py` evaluates Strategy A (Observed-Only), Strategy B (Bounded Interpolation + Mask), and Strategy D (2D Trust Gate: `FOG`, `NO_FOG`, `ABSTAINED — SENSOR DROPOUT`, `ABSTAINED — AMBIGUOUS MOTION`) across the identical held-out test universe.
   - `hierarchical_routing.py` implements Strategy C (`All 4 IMUs` → `Ankles+Back` → `Dual-Ankle` → `Single-Ankle` / `Back` / `Wrist`), training specialist models per fold and routing each test window to the richest satisfied tier.
   - `synthetic_dropout.py` implements empirical dropout mask replay (Method A) and two-state Markov burst simulation with optional `ankleL–back` coupling (Method B), tagged `is_synthetic=True`.

6. **Three-State Event Engine & Risk–Coverage (`src/fogtrust/evaluation/`)**
   - `event_metrics.py` maps window predictions to `NO_FOG` / `FOG` / `UNCERTAIN_GAP`, bridging bounded `UNCERTAIN_GAP` runs without double-counting single freezing episodes and separating ground-truth episodes into `DETECTED`, `MISSED_MODEL_ERROR`, and `UNCERTAIN_SENSOR_LOSS` across `Shuffling`, `Trembling`, and `Akinesia`.
   - `coverage_risk.py` computes Risk–Coverage curves (AURC), 95% participant bootstrap CIs, and paired Wilcoxon comparisons.
