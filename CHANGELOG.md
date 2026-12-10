# Changelog

All notable milestones for **FoG-Trust** are documented below. Notice that core scientific modules (`src/fogtrust/`) and experimental outputs (`results/`) remain anchored at the post-audit `540e5a4` / `4cecd20` baseline across Phases 3–6.

## [1.0.0] — 2026-12-10

### Audited Research Baseline (`2038ea4..540e5a4`)
- **FoG-STAR Empirical Audit (`data_audit.json`):** Verified `329,027 × 31` `sensor_data.csv` (`seconds` @ `60.0 Hz`, SHA-256 `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`), `177` contiguous multi-second `NaN` macro-outages (`10.52–77.62 s`), and `ankleL–back` failure coupling ($\phi = 0.480$ vs. independent `wrist` $\phi = -0.041$).
- **22-Subject Post-Audit LOSO Matrix (`19` runs, `54` strategy rows):** Executed leakage-controlled evaluation across `Dummy`, `LogisticRegression`, `RandomForest`, `HistGB`, 7-tier hierarchical sensor-subset fallback (`C` / `C+D`), single-position ablations, single-ankle gyroscope reference, `EXP-R3` sensitivity sweeps, correlated Markov bursts (`100–1000 ms`), and fold-isolated empirical dropout replay.
- **Independent Audit Sign-Off:** `POST_AUDIT_VERIFICATION_REPORT.md` **PASS** and unconditional closure at commit `540e5a4`, plus frozen `v1.0` consistency safeguard in `scripts/generate_research_summary.py`.

### Phase 3 — UI Parity & Acceptance Plan (`5958f77`)
- Aligned `app/pages/3_Model_Lab.py` (`hist_gb`, `minimum_usable_channels=6`, full `ModelConfig`/`EventEvalConfig` config pass-through).
- Fixed `app/pages/5_Reliability_Results.py` Track 2 Episode Replay to render `tier_quality_score` for hierarchical runs and display each subject's fold-tuned `quality_threshold`.
- Added Streamlit `AppTest` parity checks (`tests/test_ui_imports.py`) and created `docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md`.

### Phase 4 — GitHub Packaging & Reproducibility (`8485b5b`)
- Configured `.gitignore` to track all `139` lightweight results/metrics/audit/HTML files (`~3.1 MB`) directly in Git while shipping the `169.25 MB` `window_predictions.csv` bundle via GitHub Releases.
- Added graceful missing-`window_predictions.csv` handling to `app/pages/5_Reliability_Results.py`, updated `README.md`, and created `scripts/package_release_artifacts.py` + `results/v1_release_manifest.json` + `tests/test_packaging.py`.

### Phase 5 — Publication Figures, PDFs, Screenshots & Demo Guide (`089f697`)
- Generated 4 high-DPI Plotly figures (`docs/figures/fig1..4.png`), live Streamlit screenshots (`docs/screenshots/`), standalone PDFs (`docs/pdf/supervisor_one_pager.pdf` [1 page], `docs/pdf/research_report_v1.pdf` [13 pages]), and `docs/DEMO_GUIDE.md`.

### Phase 6 — `v1.0.0` Release Freeze (`HEAD`)
- Aligned package/citation metadata (`pyproject.toml`, `CITATION.cff`) to `1.0.0`, added `CHANGELOG.md` and `docs/RELEASE_NOTES_v1.0.0.md`, and tagged annotated release `v1.0.0`.
