# FoG-Trust — Live Workbench Demonstration Guide (60–90 Seconds)

**Purpose:** Step-by-step walkthrough for live professor/supervisor demonstrations and short screen recordings against the frozen `v1.0` experimental baseline (`commit 540e5a4` core / `8485b5b` packaging).

---

## 1. Launch Command (Windows PowerShell)

```powershell
Set-Location C:\Users\karan\.gemini\antigravity\scratch\fog-trust
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in Microsoft Edge / Chrome (full-screen 16:9 recommended).

---

## 2. Walkthrough Sequence

### Step 1 — Overview & Problem Statement (`0:00 – 0:15`)
- **Navigate to:** `Overview` (`app/streamlit_app.py`, initial page).
- **Show:**
  - Top medical disclaimer (`Research prototype only — not a medical device...`).
  - Sidebar confirming `FoG-STAR loaded locally` and `Saved LOSO runs: 19`.
  - Audited dataset KPIs (`22` participants, `106` trials, `101` annotated episodes, `19.55%` FoG samples) and audit findings (`seconds` timestamps @ `60.0 Hz`, `177` contiguous macro `NaN` outages `10.52–77.62 s`, `ankleL–back` coupling $\phi = 0.480$).

### Step 2 — Sensor Quality & BLE Dropout Physics (`0:15 – 0:30`)
- **Navigate to:** `Sensor Quality` (`app/pages/2_Sensor_Quality.py`).
- **Action:** Select `Subject ID = 4`, `Session ID = 1`, `Task ID = 1 (Timed Up-and-Go)`, `IMU Position = back`, `Modality = gyro`.
- **Show:** Un-interpolated BLE macro-outage dropping cleanly to `NaN` in the raw waveform alongside shaded FoG spans, plus the Cohort-Wide Cross-Node Phi Correlation Heatmap ($\phi = 0.480$ `ankleL–back` vs. independent `wrist` $\phi = -0.041$).

### Step 3 — Controlled Failure Simulation & Model Parity (`0:30 – 0:45`)
- **Navigate to:** `Missing Data Lab` (`app/pages/4_Missing_Data_Lab.py`), switch `Simulation Method` between `Method B: Markov Burst` and `Method A: Empirical Dropout Replay` to show bounded interpolation (`<= 100 ms`, orange circles) vs. preserved long dropouts (`NaN`). *(Do not trigger a multi-minute LOSO retrain during a short live demo.)*
- Briefly open `Model Lab` (`app/pages/3_Model_Lab.py`) to confirm unified `configs/default.yaml` parity (`random_forest`, `hist_gb`, `logistic_regression`, `dummy`, and `hierarchical_4_imu_tiers` with `minimum_usable_channels=6`).

### Step 4 — Reliability, Risk–Coverage & 3-Track Episode Replay (`0:45 – 1:15`)
- **Navigate to:** `Reliability Results` (`app/pages/5_Reliability_Results.py`).
- **Show Clean vs. Empirical Multi-Node Rescue:**
  1. Select `stage1_random_forest_all_4_imus` → `strategy_d_trust_gate` → point to Risk–Coverage (`AURC = 0.0903`), severity attribution (`Shuffling`, `Trembling`, `Akinesia`), and Subject `4` / `1` Episode Replay with its fold-tuned `Fold Quality Gate`.
  2. Switch to `stage2_hierarchical_routing_rf` → `strategy_cd_fallback_plus_trust_gate` → `Subject 4, Session 1, Task 1, back_gyro_y` (or `stage2_hierarchical_synthetic_empirical_replay`) to show Track 2 plotting `Tier Quality Score` (`100.0` via `dual_ankle`) while Track 3 preserves detection across the `back+wrist` outage (`0/101` sensor-loss misses vs. `29/101` on monolithic 4-IMU D).

### Step 5 — Reproducible Bundle Export (`1:15 – 1:30`)
- **Navigate to:** `Report Export` (`app/pages/6_Report_Export.py`).
- **Show:** Self-contained HTML Evaluation Report preview (`metrics_summary.csv`, `fold_metrics.csv`, `fold_thresholds.csv`, `gt_event_attribution.csv`, `window_predictions.csv`, `run_metadata.json`, `data_audit.json`), then close with [supervisor_one_pager.pdf](pdf/supervisor_one_pager.pdf).
