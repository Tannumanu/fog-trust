# FoG-Trust `v1.0.0` Release Notes

> **Research Prototype Disclaimer:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`, Zenodo `17838806`, CC BY 4.0). It is **not** a medical device, diagnostic system, treatment selector, fall-prevention tool, or patient-safety service.

---

## Release Highlights

- **Verified 22-Subject LOSO Experimental Matrix (`19` Post-Audit Runs, `10,599` Fixed Test Windows):** Benchmarks observed-only (`Strategy A`), bounded short-gap recovery (`Strategy B`), 2D Trust Gating (`Strategy D`), and 7-tier hierarchical routing (`Strategy C` / `C+D`) across `RandomForest`, `HistGB`, `LogisticRegression`, and `Dummy` without training leakage.
- **Empirical BLE Failure Audit (`data_audit.json`):** Documents `seconds` timestamps (`60.0 Hz`), `177` multi-second natural `NaN` outages (`10.52–77.62 s`), and cross-node co-dropout ($\phi = 0.480$ `ankleL–back` vs. independent `wrist` $\phi = -0.041$).
- **Key Verified Findings (`configs/default.yaml`, $n \le 22$ caution):**
  - Clean/natural data: fixed `4-IMU Strategy D` improves specificity (`0.9202` vs. `0.8809`; paired subject-level Wilcoxon $p = 0.0012$) and cuts false alerts (`63.68` vs. `79.43` FA/hr; subject $p = 0.0311$) at `80.68%` coverage (`F1 = 0.7074`, `PR-AUC = 0.6531`).
  - Held-out empirical multi-node replay (`32.59%` missing): `Hierarchical C+D` eliminates sensor-loss-attributed misses (`0/101`, leaving `20/101` model-error-attributed misses with `81/101` episodes detected) and recovers `80.09%` coverage (subject $p = 0.0033$) vs. monolithic `4-IMU D` (`60.40%` coverage, `29/101` sensor-loss misses), trading off higher reduced-node `FA/hr` (`111.60` vs. `68.27`; subject $p = 0.0111$).
  - Edge compute profiling: `HistGB` (`0.29 MB`) reduces single-window classifier inference to `1.89 ms` (`6.4x` faster, `18.8x` smaller than RF), while 24-ch feature extraction leaves 4-IMU CPU E2E latency at `13.74 ms` (`>10 ms`).
- **7-Page Local Streamlit Workbench & Standalone Deliverables:** Synced `Model Lab` (`hist_gb`, `minimum_usable_channels=6`), Track 2 Replay (`tier_quality_score` + fold-tuned gate), 4 publication PNGs (`docs/figures/`), [supervisor_one_pager.pdf](pdf/supervisor_one_pager.pdf) (1 page), [research_report_v1.pdf](pdf/research_report_v1.pdf) (13 pages), and [DEMO_GUIDE.md](DEMO_GUIDE.md).

---

## Attached Binary Release Assets (`SHA-256` Verified)

Because `window_predictions.csv` spans `169.25 MB` across the `19` LOSO runs (`98.2%` of `results/runs/`), those window-level CSVs are excluded from Git and distributed cleanly here alongside lightweight summary artifacts already tracked in the repository:

| Asset | Size | SHA-256 | Purpose |
|---|---|---|---|
| `fog-trust-v1.0-results-runs.zip` | `23.18 MB` (compressed) | `9c1c36cc11395d3de15cfb2b2121e05885399107d210571266f443dc430b3cdb` | Restores all `19` run bundles (`153` files including `window_predictions.csv`) required for Page 6 Risk–Coverage / Episode Replay and `scripts/generate_research_summary.py`. |
| `SHA256SUMS.txt` | Text manifest | *(Matches zip + `139` tracked + `19` heavy files)* | Integrity verification checksums. |

---

## Quick Verification After Cloning & Extracting

```powershell
git clone https://github.com/Tannumanu/fog-trust.git
Set-Location fog-trust
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
# After extracting fog-trust-v1.0-results-runs.zip into repo root & running python scripts/download_fog_star.py:
python scripts/package_release_artifacts.py --mode verify --strict-full
pytest
streamlit run app/streamlit_app.py
```

---

## Honest Scope & Pre-Outreach Notes
- Core scientific code (`src/fogtrust/`), `configs/default.yaml`, and all frozen experimental results remain unchanged at commit `540e5a4`.
- Automated checks (`pytest`: `50 passed, 4 warnings`) and a headless browser walkthrough across all 7 Streamlit pages completed cleanly; final human manual click-through sign-off (`docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md`) and verification of the remaining literature `[VERIFY ...]` flags (`docs/research_report_draft.md` Section 8) before external professor outreach remain explicit user actions.
