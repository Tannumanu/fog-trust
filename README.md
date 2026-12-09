# FoG-Trust

**Quality-Aware and Failure-Tolerant AI for Parkinson's Freezing-of-Gait Monitoring**

> **Research Prototype Disclaimer:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor recordings (**FoG-STAR**). It is **not** a medical device, diagnostic system, treatment selector, fall-prevention tool, or patient-monitoring service.

---

## Overview

Wearable inertial measurement units (IMUs) frequently experience Bluetooth Low Energy (BLE) transmission losses and temporary node dropouts. Standard classifiers either fail silently—emitting confident `NO_FOG` predictions when sensors drop—or discard corrupted windows and inflate scores via survivorship bias.

**FoG-Trust** evaluates how naturally occurring and burst-simulated BLE missingness affects Freezing-of-Gait (FoG) detection under strict **Leave-One-Subject-Out (LOSO)** validation, comparing:
- **Strategy A:** Observed-data completeness gating
- **Strategy B:** Bounded short-gap interpolation (`<= 100 ms`) with explicit missingness masks
- **Strategy C:** Hierarchical sensor-subset fallback routing (`All 4 IMUs` → `Ankles+Back` → `Dual-Ankle` → `Single-Ankle` / `Back` / `Wrist`)
- **Strategy D:** Two-dimensional trust gating (`Signal Quality` × `Grouped-Calibrated Confidence`) outputting `FOG`, `NO_FOG`, `ABSTAINED — SENSOR DROPOUT`, or `ABSTAINED — AMBIGUOUS MOTION`

---

## Architecture

```text
FoG-STAR CSVs (sensor_data.csv + clinical_data.csv)
          │
          ▼
Schema Validation + Timestamp/BLE Failure Audit (data_audit.json)
          │
          ▼
Trial-Safe Windowing (2.0 s / 0.5 s stride) + Bounded Interpolation
          │
          ├──────────────────────────────────┐
          ▼                                  ▼
Window Quality Scorer             Interpretable Feature Extractor
(GOOD / DEGRADED / INSUFFICIENT)  (Time-domain + Freeze Index + Masks)
          │                                  │
          └──────────────┬───────────────────┘
                         ▼
       22-Subject LOSO Cross-Validation
   (Dummy / Logistic Regression / Random Forest +
    Grouped Inner Platt Sigmoid Calibration +
    Hierarchical Sensor-Subset Routing)
                         │
                         ▼
     2D Trust Gate + 3-State Event Reconstruction
       (NO_FOG / FOG / UNCERTAIN_GAP)
                         │
                         ▼
  Risk–Coverage (AURC) · 3-Track Replay · HTML/CSV Research Reports
```

---

## Project Structure

```text
fog-trust/
├── configs/default.yaml       # Audit-verified experiment & schema config
├── data/raw/FoG-STAR/         # Local dataset directory (gitignored)
├── docs/                      # Academic research documentation & draft reports
├── scripts/                   # Downloader, audit, Stage 1/2 runners, report builder
├── src/fogtrust/              # Core modular pipeline (data, quality, features, models, robustness, evaluation, reporting)
├── app/                       # Streamlit 7-page local research workbench
├── tests/                     # Automated unit & zero-leakage tests
└── results/                   # Audit outputs and experiment run bundles
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies & package
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Download and MD5-verify FoG-STAR from Zenodo (record 17838806)
python scripts/download_fog_star.py

# 4. Run mandatory Step 1 dataset & BLE packet-loss audit
python scripts/run_data_audit.py

# 5. Run Stage 1 22-subject LOSO baselines (Dummy, Logistic Regression, Random Forest)
python scripts/run_baseline.py

# 6. Run Stage 2 experiments (Hierarchical Routing, Single-Ankle Ref, Synthetic BLE Stress, XAI)
python scripts/run_stage2_experiments.py

# 7. Compile draft academic report & 1-page supervisor brief
python scripts/generate_research_summary.py

# 8. Launch the 7-page local research workbench
streamlit run app/streamlit_app.py

# 9. Run automated tests (including zero-subject-leakage & 3-state event tests)
pytest
```

---

## Dataset Attribution

FoG-Trust analyzes the public **FoG-STAR** dataset (licensed **CC BY 4.0**):
- Borzì, L. et al. *A multi-level annotated sensor dataset of gait freezing manifestations and severity in Parkinson's disease*. *Scientific Data* 13, 305 (2026). DOI: `10.1038/s41597-026-06645-1`
- Zenodo Repository: https://zenodo.org/records/17838806 (DOI: `10.5281/zenodo.17838806`)
