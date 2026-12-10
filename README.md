# FoG-Trust

**Quality-Aware and Failure-Tolerant AI for Parkinson's Freezing-of-Gait Monitoring**

> **Research Prototype Disclaimer:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor recordings (**FoG-STAR**). It is **not** a medical device, diagnostic system, treatment selector, fall-prevention tool, or patient-monitoring service.

---

## Overview

Wearable inertial measurement units (IMUs) operating over Bluetooth Low Energy (BLE) experience both brief packet drops and prolonged sensor disconnections. Standard classifiers either fail silently—emitting confident `NO_FOG` or `FOG` outputs when sensor evidence is missing—or discard degraded windows and hide failure rates behind survivorship bias.

**FoG-Trust** audits natural and burst-simulated BLE missingness on **FoG-STAR** ($n = 22$ participants with Parkinson's disease, `329,027` synchronized 60 Hz samples across 4 IMUs, `101` annotated episodes) under strict **22-subject Leave-One-Subject-Out (LOSO)** validation (`10,599` fixed test windows):
- **Strategy A (`strategy_a_observed_only`):** Observed-data completeness gating (`raw_missing_fraction > 0` or insufficient quality abstains)
- **Strategy B (`strategy_b_short_gap_interp`):** Bounded short-gap interpolation ($\le 100\text{ ms}$) with explicit missingness masks
- **Strategy C (`strategy_c_hierarchical_fallback`):** Leakage-controlled hierarchical sensor-subset routing (`All 4 IMUs` $\rightarrow$ `Ankles+Back` $\rightarrow$ `Dual-Ankle` $\rightarrow$ `AnkleR` $\rightarrow$ `AnkleL` $\rightarrow$ `Back` $\rightarrow$ `Wrist`)
- **Strategy D (`strategy_d_trust_gate`) & `C+D`:** Calibrated 2D Trust Gate (`Signal Quality` $\times$ `Grouped Platt Confidence`) outputting `FOG`, `NO_FOG`, `ABSTAINED — SENSOR DROPOUT`, or `ABSTAINED — AMBIGUOUS MOTION`, scored via Risk–Coverage (`AURC`) and causal 3-state event attribution (*Model Error* vs. *Sensor Loss* across *Shuffling*, *Trembling*, and *Akinesia*)

---

## Architecture

```text
FoG-STAR CSVs (sensor_data.csv + clinical_data.csv)
          │
          ▼
Schema Validation + Timestamp/BLE Failure Audit (results/data_audit.json)
          │
          ▼
Trial-Safe Windowing (2.0 s / 0.5 s stride) + Bounded Interpolation (<= 100 ms)
          │
          ├──────────────────────────────────┐
          ▼                                  ▼
Window Quality Scorer             Interpretable Feature Extractor
(GOOD / DEGRADED / INSUFFICIENT)  (Time-domain + Freeze Index + Masks)
          │                                  │
          └──────────────┬───────────────────┘
                         ▼
       22-Subject LOSO Cross-Validation (`configs/default.yaml`)
   (Dummy / Logistic Regression / Random Forest / HistGB +
    Grouped Inner Platt Sigmoid Calibration +
    7-Tier Hierarchical Sensor-Subset Routing)
                         │
                         ▼
     2D Trust Gate + Causal 3-State Event Engine
       (NO_FOG / FOG / UNCERTAIN_GAP)
                         │
                         ▼
  Risk–Coverage (AURC) · 3-Track Episode Replay · HTML/CSV Reports
```

---

## Repository & Artifact Layout (`v1.0` Packaging)

| Path / Artifact | Tracked in Git | Purpose & Clone Availability |
|---|---|---|
| `src/fogtrust/` | Yes | Core modular pipeline (data audit, quality scoring, features, models, hierarchical routing, 2D Trust Gate, 3-state events, plotting) |
| `app/` (`streamlit_app.py`, `pages/1..6`) | Yes | 7-page local Streamlit research workbench |
| `configs/default.yaml`, `configs/experiments.yaml` | Yes | Unified experiment configuration & sensitivity grids |
| `scripts/` | Yes | Zenodo downloader, data audit, Stage 1/2 runners, `EXP-R3` sensitivity, summary generator, release packager |
| `results/` top-level summaries (`5` files, `63.4 KB`) & `v1_release_manifest.json` | Yes | Frozen `data_audit.json`, `post_audit_all_metrics.csv` (`54` rows), `exp_r3_*`, `permutation_importance_all_4_imus.csv`, SHA-256 manifest |
| `results/runs/*/` lightweight files (`134` files across `19` runs, `~3.07 MB`) | Yes | `metrics_summary.csv`, `fold_metrics.csv`, `fold_thresholds.csv`, `gt_event_attribution.csv`, `event_predictions.csv`, `research_report.html`, `run_metadata.json` — enables **Overview** (`Page 1`), summary/subject/severity views (`Page 6`), and HTML/summary exports (`Page 7`) immediately after `git clone` |
| `results/runs/*/window_predictions.csv` (`19` files, `169.25 MB` uncompressed / `23.18 MB` in zip) | No (`GitHub Release`) | Distributed via `fog-trust-v1.0-results-runs.zip` (`SHA256SUMS.txt` verified); **required** for `Page 6` Risk–Coverage (`AURC`), Confusion Matrix, Episode Replay Tracks 2–3, Hierarchical Tier counts, and `scripts/generate_research_summary.py` |
| `data/raw/FoG-STAR/` (`114.09 MB`) | No (`.gitignore`) | Downloaded directly from Zenodo record `17838806` via `python scripts/download_fog_star.py`; **required** for `Pages 2–5`, Track 1 raw waveforms in `Page 6`, and re-running CLI experiments |
| `results/archive_pre_audit_v0/` (`105.66 MB`) | No (`.gitignore`) | Deprecated preliminary pre-audit runs preserved locally for provenance only |

---

## Quick Start (Windows PowerShell)

**Requirements:** Windows PowerShell, Python `3.11` or `3.12` (`pyproject.toml`: `requires-python = ">=3.11,<3.13"`).

```powershell
# 1. Clone repository & enter workspace
git clone https://github.com/Tannumanu/fog-trust.git
Set-Location fog-trust

# 2. Create virtual environment, install dependencies & editable package
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Verify lightweight Git-tracked artifacts & SHA-256 release manifest
python scripts/package_release_artifacts.py --mode verify

# 4. Run automated verification suite (unit tests, leakage checks, UI AppTest parity)
pytest

# 5. Launch the 7-page local Streamlit workbench
streamlit run app/streamlit_app.py
```

### Unlock Full Episode Replay & Raw Signal Views (Recommended)
1. **Extract Release Prediction Archive (optional if reproducing from scratch):** Download `fog-trust-v1.0-results-runs.zip` from GitHub Releases and extract into the repo root so `results/runs/*/window_predictions.csv` is populated.
2. **Download Official FoG-STAR CSVs (`114.09 MB`, MD5-verified):**
   ```powershell
   python scripts/download_fog_star.py
   python scripts/package_release_artifacts.py --mode verify --strict-full
   ```

---

## Full Experimental Reproduction (From Scratch)

Once `data/raw/FoG-STAR/` is downloaded, regenerate every audit table, all `19` post-audit LOSO runs (`54` strategy rows), sensitivity sweeps, and verified reports:

```powershell
# Step 1: Mandatory dataset & BLE missingness audit (writes results/data_audit.json & docs/data_audit_report.md)
python scripts/run_data_audit.py

# Step 2: Stage 1 22-subject LOSO baselines (Dummy, Logistic Regression, Random Forest, HistGB)
python scripts/run_baseline.py --models dummy logistic_regression random_forest hist_gb

# Step 3: Stage 2 Hierarchical Routing, Single-Ankle Gyro Reference, Sensor Ablations, Burst/Replay Stress, & Permutation XAI
python scripts/run_stage2_experiments.py

# Step 4: EXP-R3 labeling/persistence sensitivity, activity FP anatomy, & exploratory clinical correlations
python scripts/run_sensitivity_r3.py

# Step 5: Verify frozen v1.0 narrative consistency & regenerate report + 1-page supervisor summary
python scripts/generate_research_summary.py
```

*(Note: `python scripts/package_release_artifacts.py --mode package` rebuilds `dist/fog-trust-v1.0-results-runs.zip`, `dist/SHA256SUMS.txt`, and `results/v1_release_manifest.json`.)*

---

## Visual Showcase & Standalone Deliverables

| Mechanistic 3-Track Episode Replay (Natural BLE Outage Rescue) | Selective Risk–Coverage (`AURC`) |
|---|---|
| ![Figure 1 Episode Replay](docs/figures/fig1_episode_replay_case_study.png) | ![Figure 2 Risk Coverage](docs/figures/fig2_risk_coverage_aurc.png) |

| Live Overview Workbench | Live Episode Replay (`Reliability Results`) |
|---|---|
| ![Live Overview UI](docs/screenshots/ui_overview.png) | ![Live Episode Replay UI](docs/screenshots/ui_episode_replay.png) |

- **Standalone PDFs:** [1-Page Supervisor Research Summary (PDF)](docs/pdf/supervisor_one_pager.pdf) · [Full Post-Audit Research Report (PDF)](docs/pdf/research_report_v1.pdf)
- **Additional Figures & Demo Guide:** [BLE Failure Anatomy (`Fig 3`)](docs/figures/fig3_ble_failure_anatomy.png) · [Outage Rescue & Latency (`Fig 4`)](docs/figures/fig4_outage_rescue_and_efficiency.png) · [Report Export UI](docs/screenshots/ui_report_export.png) · [60–90s Live Demo Script](docs/DEMO_GUIDE.md)

---

## Verification & Research Documentation

- **Independent Verification Report:** [POST_AUDIT_VERIFICATION_REPORT.md](docs/POST_AUDIT_VERIFICATION_REPORT.md) (`PASS`; updated with documentation closure verified at commit `540e5a4`)
- **Research Findings Draft:** [research_report_draft.md](docs/research_report_draft.md)
- **1-Page Supervisor Brief:** [supervisor_one_pager.md](docs/supervisor_one_pager.md)
- **Data Audit & Limitations:** [data_audit_report.md](docs/data_audit_report.md) · [limitations.md](docs/limitations.md)
- **UI Acceptance Plan & Packaging Audit:** [FINAL_UI_ACCEPTANCE_TEST_PLAN.md](docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md)
- **Release Freeze & History:** [CHANGELOG.md](CHANGELOG.md) · [Release Notes (v1.0.0)](docs/RELEASE_NOTES_v1.0.0.md)

---

## Dataset Attribution & License

FoG-Trust software code and documentation are released under the **MIT License** ([LICENSE](LICENSE)). The repository **does not redistribute** the raw FoG-STAR dataset, which remains subject to its original **CC BY 4.0** license:
- Borzì, L. et al. *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease*. *Scientific Data* **13**, 305 (2026). DOI: `10.1038/s41597-026-06645-1`
- Zenodo Repository: https://zenodo.org/records/17838806 (DOI: `10.5281/zenodo.17838806`)
