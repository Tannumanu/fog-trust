# FoG-Trust — Final UI Acceptance Test Plan & GitHub Packaging Assessment

**Scope & Baseline:** Phase 3 UI parity remediation and acceptance plan anchored on the verified `v1.0` scientific baseline at commit `540e5a4` (`POST_AUDIT_VERIFICATION_REPORT.md`: unconditional **PASS**). No `src/fogtrust/` modules, configs, saved CSVs, or the 19 frozen LOSO runs were altered.

---

## 1. Verified Windows PowerShell Launch Command

**Entry Point Confirmed:** `app/streamlit_app.py` (launches the 7-page Streamlit workbench spanning `app/streamlit_app.py` and `app/pages/1_..6_*.py`, verified live on `http://localhost:8501`).

### Option A — Standard Activated Virtual Environment (Recommended)

```powershell
Set-Location C:\Users\karan\.gemini\antigravity\scratch\fog-trust
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

### Option B — Direct Virtual-Environment Binary (One-Line / Fresh Shell)

```powershell
Set-Location C:\Users\karan\.gemini\antigravity\scratch\fog-trust ; .\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

> **Note:** Running `streamlit run app/streamlit_app.py` without first activating `.venv` or referencing `.\.venv\Scripts\streamlit.exe` requires Streamlit on the global `PATH` and editable `fog-trust` installed in that environment; use Option A or B to ensure exact dependency isolation.

---

## 2. Distinction Between Automated Tests and Interactive UI Acceptance

| Verification Layer | Method | What It Proves | What It Does **Not** Prove | Status |
|---|---|---|---|---|
| **1. Syntax / Compilation** | `pytest` (`test_streamlit_pages_compile_without_syntax_errors`) | All 7 `.py` files parse and compile cleanly via `py_compile`. | Runtime execution, widget wiring, data loading, Plotly charts, or browser layout. | **PASS** |
| **2. Automated UI Parity & `AppTest`** | `pytest` (`tests/test_ui_imports.py`) | `3_Model_Lab.py` exposes `"hist_gb"` and `configs/default.yaml` parity (`minimum_usable_channels=6`, `calibration_method`, `inner_cv_splits`, `min_consecutive_fog_windows`); `5_Reliability_Results.py` Track 2 renders `tier_quality_score` and fold-tuned `quality_threshold`. | Multi-page browser DOM navigation, visual responsiveness, scroll/overflow layout, or human click-through acceptance. | **PASS** *(non-browser runtime)* |
| **3. Live Browser Walkthrough** | Headless Chromium subagent against `http://localhost:8501` | All 7 pages load with zero Streamlit exceptions; controls switch modalities/simulations/runs/strategies; Track 2 displays `Fold Quality Gate (45)` on RF Subject 1 and `Tier Quality Score` + `Fold Quality Gate (55)` on `stage2_hierarchical_synthetic_markov_500ms`; Report Export HTML preview renders. *(Long LOSO training buttons intentionally unclicked to preserve the 19 frozen runs.)* | Final human usability sign-off or executing an optional ad-hoc UI training job end-to-end. | **PASS (Agent Walkthrough; LOSO Training Buttons Unclicked)** |
| **4. Manual User Acceptance** | Interactive walkthrough by the developer/researcher in browser | Full visual ergonomics, downloadable file verification in OS file explorer, and confirmation for portfolio/demo readiness. | Automated regression coverage across future commits. | **PENDING MANUAL SIGN-OFF** |

---

## 3. UI Parity Fixes Verified Before Acceptance Testing

1. **`app/pages/3_Model_Lab.py`:**
   - Added `"hist_gb"` to the `"Baseline Model"` selectbox (`["random_forest", "hist_gb", "logistic_regression", "dummy"]`).
   - Replaced hardcoded `minimum_usable_channels=3` on `hierarchical_4_imu_tiers` with `int(cfg["quality"]["minimum_usable_channels"])` (`6` in `configs/default.yaml`, matching `scripts/run_stage2_experiments.py`).
   - Passed `calibration_method`, `inner_cv_splits`, `n_jobs`, and `min_consecutive_fog_windows` from `cfg` into `ModelConfig` and `EventEvalConfig` to eliminate CLI-vs-UI parameter drift.
2. **`app/pages/5_Reliability_Results.py`:**
   - Corrected Track 2 of the synchronized 3-track Episode Replay to use `tier_quality_score` when inspecting hierarchical strategies (`strategy_c_hierarchical_fallback`, `strategy_cd_fallback_plus_trust_gate`) and updated the trace/subplot title accordingly.
   - Resolved the subject's applicable fold-tuned quality threshold from `window_predictions.csv` (`quality_threshold`) or `fold_thresholds.csv` (`quality_abstention_threshold`), replacing the unrelated fixed `55.0` default (`Fold Quality Gate (45)` vs. `Fold Quality Ref (...)` captioning un-gated strategies honestly).

---

## 4. Seven-Page Acceptance Test Plan (`PASS / FAIL / PENDING` Matrix)

### Page 1 — Overview (`app/streamlit_app.py`)
- **Required Inputs:** `configs/default.yaml`, `results/data_audit.json`, `results/runs/*/metrics_summary.csv`.
- **Interactive Features:** Left sidebar navigation across all 7 pages, live dataset/run counters, disclaimer banner.
- **Expected Outputs:** Research prototype warning banner; 5 KPI metrics (`Participants=22`, `Trials=106`, `IMU Positions=4 (24 ch)`, `Annotated FoG Episodes=101`, `FoG Samples=19.55%`); Audit Highlights (`329,027 × 31`, `seconds` @ `60.0 Hz`, `177` macro-outages, `ankleL–back` $\phi=0.480$, severity breakdown `36/35/30`); Recent Saved LOSO Experiments table; Sidebar showing `FoG-STAR loaded locally` and `Saved LOSO runs: 19`.
- **Acceptance Criteria:** Zero exceptions; metrics match `data_audit.json`; medical disclaimer clearly prominent.
- **Status:**
  - Automated Compile / Browser Walkthrough: **PASS**
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 2 — Dataset Explorer (`app/pages/1_Dataset_Explorer.py`)
- **Required Inputs:** `data/raw/FoG-STAR/sensor_data.csv` (or custom uploaded CSV), `data/raw/FoG-STAR/clinical_data.csv`, `results/data_audit.json`.
- **Interactive Features:** Mode toggle (`Use local FoG-STAR files` vs. `Upload custom sensor CSV`), file path text box, 4 tabs (`Columns & Types`, `Sample Rows`, `Clinical Metadata`, `Audit Report`), `Download data_audit_report.md` button.
- **Expected Outputs:** Dataset metrics (`Rows=329,027`, `Columns=31`, `Subjects=22`, `FoG Samples=64,327`, `FoG Rate=19.55%`), missingness summary table per column, cohort-only clinical table (`22` rows, explicitly marked excluded from prediction inputs), downloadable/rendered audit Markdown report.
- **Acceptance Criteria:** All 4 tabs switch cleanly without errors; custom CSV uploader handles schema validation errors gracefully; download delivers valid Markdown.
- **Status:**
  - Automated Compile / Browser Walkthrough: **PASS** *(local mode & tabs verified; custom uploader path covered by schema tests)*
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 3 — Sensor Quality (`app/pages/2_Sensor_Quality.py`)
- **Required Inputs:** `data/raw/FoG-STAR/sensor_data.csv`, `results/data_audit.json`.
- **Interactive Features:** `Subject ID`, `Session ID`, `Task ID` (labeled via `TASK_LABELS`), `IMU Position` (`ankleL`, `ankleR`, `back`, `wrist`) selectboxes; `Modality` radio (`acc` / `gyro`).
- **Expected Outputs:** Trial metrics (`Trial Samples`, `<pos>_<mod> Missing (%)`, `Trial FoG (%)`); Plotly raw tri-axial waveform chart with unbridged `NaN` gaps and shaded GT FoG intervals; cohort-wide node availability table, gap duration bucket bar chart, and Cross-Node BLE Failure Correlation ($\phi$) heatmap.
- **Acceptance Criteria:** Changing subject/session/task/position/modality updates metrics and waveform cleanly; `NaN` intervals are visible without fake straight-line bridging.
- **Status:**
  - Automated Compile / Browser Walkthrough: **PASS** *(`acc` and `gyro` switch verified live)*
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 4 — Model Lab (`app/pages/3_Model_Lab.py`)
- **Required Inputs:** `configs/default.yaml`, `data/raw/FoG-STAR/sensor_data.csv`.
- **Interactive Features:** `Baseline Model` selectbox (`random_forest`, `hist_gb`, `logistic_regression`, `dummy`), `Sensor Configuration / Routing` selectbox (including `hierarchical_4_imu_tiers`), `Window FoG Fraction Threshold` slider (`0.10`, `0.25`, `0.50`), `Window Duration (s)`, `Stride (s)`, `Short-Gap Interp Limit (ms)`, `"Run 22-Subject LOSO Evaluation"` button (creates a new timestamped bundle if clicked).
- **Expected Outputs:** Clean configuration controls aligned with `configs/default.yaml` (`minimum_usable_channels=6`, `inner_cv_splits=5`, `calibration_method="sigmoid"`, `min_consecutive_fog_windows=1`); when executed (optional manual check writing to a temporary/disposable test ID), active strategy table, confusion matrix, latency/size metrics, and per-fold table.
- **Acceptance Criteria:** Dropdown contains `"hist_gb"`; configuration parity matches CLI baseline/Stage 2 runners; does not crash on load. *(Recommended: leave frozen 19 runs unmodified or remove any exploratory UI test folder after manual check.)*
- **Status:**
  - Automated Compile / Config Parity `AppTest` / Browser Control Walkthrough: **PASS** *(LOSO button not clicked during walkthrough to preserve frozen runs)*
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 5 — Missing-Data Lab (`app/pages/4_Missing_Data_Lab.py`)
- **Required Inputs:** `configs/default.yaml`, `data/raw/FoG-STAR/sensor_data.csv`.
- **Interactive Features:** `Simulation Method` (`Method B: Markov Burst` / `Method A: Empirical Dropout Replay`), `Mean Burst Duration (ms)`, `Target Dropout Rate`, `Bounded Interpolation Limit (ms)`, `Preserve empirical ankleL → back co-failure coupling (80%)` checkbox, preview Subject/Task/IMU selectors, `"Run Synthetic Stress-Test LOSO"` button.
- **Expected Outputs:** Synthetic stress-test separation warning banner; live Plotly comparison of corrupted signal (`connectgaps=False`) vs. orange open-circle bounded short-gap interpolations; when executed, tagged `synthetic_` bundle written cleanly with held-out-only corruption.
- **Acceptance Criteria:** Switching between Markov Burst and Empirical Replay updates the `[SYNTHETIC STRESS TEST]` chart cleanly; long gaps remain `NaN`; pool excludes the preview subject (`subjectID != subj_preview`).
- **Status:**
  - Automated Compile / Browser Preview Walkthrough: **PASS** *(preview switch verified live; stress-test LOSO button intentionally unclicked)*
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 6 — Reliability & Results (`app/pages/5_Reliability_Results.py`)
- **Required Inputs:** `results/runs/<run_id>/{metrics_summary.csv, fold_metrics.csv, fold_thresholds.csv, window_predictions.csv, gt_event_attribution.csv}`, `data/raw/FoG-STAR/sensor_data.csv` (for Episode Replay Track 1 raw signal), optional `permutation_importance.csv`.
- **Interactive Features:** `Select Saved Experiment Run` (`19` runs), `Confusion Matrix Strategy`, Wilcoxon pair selectors (`Strategy A`, `Strategy B`, `Metric`), `Replay Subject` / `Replay Session` / `Replay Task` / `Signal Channel`.
- **Expected Outputs:** Strategy Comparison Table matching `metrics_summary.csv`; Risk–Coverage (`AURC`) plot matching saved CSVs; Covered Confusion Matrix; Severity Outcome bar chart (`DETECTED`, `MISSED_MODEL_ERROR`, `UNCERTAIN_SENSOR_LOSS`); Per-Subject LOSO bars & paired Wilcoxon delta/$p$; **Synchronized 3-Track Episode Replay** (`Track 1`: raw + NaNs, `Track 2`: `tier_quality_score` for hierarchical runs / `sensor_quality_score` otherwise + fold-tuned `Fold Quality Gate (...)`, `Track 3`: calibrated $P(\text{FoG})$ + 3-state outputs vs. GT shaded spans); plus Tier Usage & Top-15 Permutation Importance when available.
- **Acceptance Criteria:** `stage1_random_forest_all_4_imus` (`strategy_d_trust_gate`, Subject 1) displays `Fold Quality Gate (45)`; `stage2_hierarchical_synthetic_markov_500ms` (`strategy_cd_fallback_plus_trust_gate`) displays `Track 2: Active Tier Quality Score (0–100) & Available IMUs`, trace `Tier Quality Score`, and `Fold Quality Gate (55)`.
- **Status:**
  - Automated Compile / `AppTest` Parity / Browser Multi-Run Walkthrough: **PASS**
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

### Page 7 — Report Export (`app/pages/6_Report_Export.py`)
- **Required Inputs:** `results/runs/<run_id>/*`, `results/data_audit.json`.
- **Interactive Features:** `Select Run Bundle to Export`, `Download` buttons (`research_report.html`, `metrics_summary.csv`, `fold_metrics.csv`, `fold_thresholds.csv`, `window_predictions.csv`, `event_predictions.csv`, `gt_event_attribution.csv`, `run_metadata.json`, `data_audit.json`).
- **Expected Outputs:** Working download buttons for all available run files + `data_audit.json`; scrollable embedded `HTML Research Report Preview` (`st.components.v1.html`).
- **Acceptance Criteria:** All 9 download buttons render without error; embedded HTML report preview displays full disclaimer, run metadata cards, and strategy table.
- **Status:**
  - Automated Compile / Browser Walkthrough: **PASS** *(OS Save-As file verification deferred to manual user sign-off)*
  - Manual Human Sign-Off: `[ ] PASS` / `[ ] FAIL` (**PENDING**)

---

## 5. GitHub Packaging & Reproducibility Assessment (Task 5)

### 5.1 Audited Artifact Sizes & Actual Usage on Disk

| Artifact Group | Count / Location | Total Disk Size | Used By (Verified Paths) | Git Status Today |
|---|---|---|---|---|
| **Dataset Audit & Top-Level Summaries** | `5` files in `results/` (`data_audit.json`, `exp_r3_event_activity_clinical_analysis.json`, `exp_r3_fog_threshold_sensitivity.csv`, `permutation_importance_all_4_imus.csv`, `post_audit_all_metrics.csv`) | **`63.4 KB`** | Page 1, Page 2, Page 3, `scripts/generate_research_summary.py` | Only the `2` JSONs are tracked; the `3` CSVs are ignored by `.gitignore` (`results/*.csv`). |
| **Lightweight Per-Run Summaries & HTML (`runs/*`)** | `8` file types × `19` runs (`event_predictions.csv` `1.51 MB`, `gt_event_attribution.csv` `0.76 MB`, `run_metadata.json` `0.27 MB`, `fold_metrics.csv` `0.26 MB`, `research_report.html` `0.21 MB`, `metrics_summary.csv` `0.04 MB`, `fold_thresholds.csv` `0.02 MB`, `permutation_importance.csv` `<0.01 MB`) | **`3.07 MB`** | Page 1 (`metrics_summary.csv`), Page 6 (`metrics_summary`, `fold_metrics`, `fold_thresholds`, `gt_event_attribution`, `permutation_importance`), Page 7 downloads & HTML preview, `scripts/generate_research_summary.py` | Ignored (`results/runs/` in `.gitignore`). |
| **Per-Window Predictions (`window_predictions.csv`)** | `19` files (`~9.4 MB` max each) inside `results/runs/*/` | **`169.25 MB`** (`98.2%` of `results/runs/`) | **REQUIRED** by Page 6 (`L43`, Risk–Coverage `rc_dict`, Confusion Matrix, Episode Replay Tracks 2–3, Hierarchical Tier Counts), Page 7 download button, and `scripts/generate_research_summary.py` (`tier_quality_score == 100.0` safeguard check). **Not disposable.** | Ignored (`results/runs/` in `.gitignore`). |
| **Model Checkpoints (`.joblib` / `.pkl`)** | `0` files (`models/` does not exist) | **`0 MB`** | Models are fit & profiled in memory inside LOSO runs (`profile_model_efficiency`) and are not persisted per run. Running new UI/CLI training on Pages 4–5 requires `sensor_data.csv`, not `.joblib` files. | Ignored (`*.joblib`, `/models/`). |
| **Raw Dataset (`FoG-STAR`)** | `data/raw/FoG-STAR/` (`sensor_data.csv`, `clinical_data.csv`, docs) | **`114.09 MB`** | Pages 2–5, Page 6 Episode Replay Track 1 (`plot_three_track_episode_replay` reads `df_raw`), Page 4/5 retraining. Re-downloadable via `python scripts/download_fog_star.py` (Zenodo `17838806`). | Ignored (`data/raw/`). |
| **Deprecated Pre-Audit Archive** | `results/archive_pre_audit_v0/` | **`105.66 MB`** | Provenance reference only; never loaded by app or v1.0 report generator. | Ignored (`results/archive_pre_audit_v0/`). |

### 5.2 Capability Matrix on a Fresh GitHub Clone

1. **Code + Top-Level `results/` JSON/CSVs Only (No `results/runs/`, No `data/raw/`):**
   - Renders Page 1 cohort KPIs from `data_audit.json`, but shows *"No saved LOSO runs"* on Pages 1, 6, and 7 and cannot regenerate `docs/research_report_draft.md` or run Episode Replay.
2. **Recommended Minimal Git + Versioned GitHub Release Strategy:**
   - **Track directly in Git (`~3.1 MB` added under `results/`):**
     - All `5` top-level `results/` artifacts (`63.4 KB`: `data_audit.json`, `post_audit_all_metrics.csv`, `exp_r3_*`, `permutation_importance_all_4_imus.csv`).
     - Static PNG screenshots/figures (`docs/figures/` or `results/figures/` in Phase 5) so supervisors inspecting GitHub immediately see rendered 3-Track Replay & Risk–Coverage charts without executing anything.
     - *(Optional lean choice vs. full lightweight CSVs)*: Also un-ignoring and tracking the `3.07 MB` of lightweight run outputs (`metrics_summary.csv`, `fold_metrics.csv`, `fold_thresholds.csv`, `gt_event_attribution.csv`, `event_predictions.csv`, `research_report.html`, `run_metadata.json`, `permutation_importance.csv` across the 19 runs) lets Page 1 (`Overview`) and Page 7 (`Report Export` HTML preview & summary downloads) work immediately after `git clone`.
   - **Distribute in a Versioned GitHub Release Archive (`fog-trust-v1.0-results-runs.zip`):**
     - Package the full `results/runs/` directory (`172.33 MB` uncompressed, including all `19` `window_predictions.csv` files totaling `169.25 MB`, plus checksums `SHA256SUMS.txt`). Extracting this archive into `results/runs/` unlocks **full Page 6 (`Reliability Results`)**, **Page 7 `window_predictions.csv` downloads**, and `python scripts/generate_research_summary.py` (`_verify_frozen_v1_consistency`).
   - **Keep Out of Git & Reproducible via CLI:**
     - `data/raw/FoG-STAR/` (`114.09 MB` — downloaded cleanly via `python scripts/download_fog_star.py`, required for Pages 2–5 and Page 6 Track 1 raw signal waveforms).
     - `results/archive_pre_audit_v0/` (`105.66 MB` — keep excluded from main release archive or attach separately as historical pre-audit provenance).
