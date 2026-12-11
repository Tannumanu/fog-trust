# FoG-Trust — Project Master Status & Continuity Document

**Canonical Project Root:** `C:\C\Tanusri Gorai's major project\Project\`  
**Legacy Relocated Path (Do Not Use):** `C:\Users\karan\.gemini\antigravity\scratch\fog-trust`  
**Document Date:** `2026-12-11`  
**Current Release State:** **`v1.0.0` Released & Frozen + Phase 7 Academic Documentation Complete (`Stage 7.8` Independent Audit `PASS`)** (`v1.0.0` release commit `d097d3a`, annotated tag `v1.0.0`, frozen scientific baseline `540e5a4` / `4cecd20`; Phase 7 docs verified cleanly atop `d097d3a`)  
**Next Pending Milestone:** **Commit Phase 7 Documentation -> Phase 8 (Live University/Supervisor Verification & Outreach)** *(awaiting explicit user approval)*  
**Scope Disclaimer:** FoG-Trust is an offline academic research prototype for retrospective analysis of public wearable-sensor data (`FoG-STAR`, Zenodo `17838806`, CC BY 4.0). It is **not** a medical device, diagnostic system, treatment selector, fall-prevention tool, or live patient-safety service.

---

## 1. Completed Phases & Deliverables Inventory

All completed phases below are directly verified in Git history (`0fcf298..d097d3a`) and workspace artifacts. *(No changes were made to `src/fogtrust/`, `configs/default.yaml`, or `results/` after `4cecd20` / `540e5a4`.)*

| Phase | Actual Phase Name | Key Commits | Core Deliverables & Verified Outcomes |
|---|---|---|---|
| **Pre-Audit Baseline & Initial Audit** | Prototype Build (`v0.1.0`) & Independent Pre-Audit Review | `0fcf298`, `b17ed5a` | Implemented `src/fogtrust/` pipeline, 7-page Streamlit workbench, initial 32 pytest tests, and 14 preliminary LOSO runs. Independent audit (`docs/FINAL_INDEPENDENT_AUDIT_REPORT.md`) returned **`CONDITIONAL HOLD`** (`6` P0 defects + P1 config/latency/hierarchical/calibration issues). All 14 preliminary runs were quarantined untouched in `results/archive_pre_audit_v0/` with `results/archive_pre_audit_v0/PRELIMINARY_PROVENANCE.md` (`105.66 MB`). |
| **Phase 1** | Scientific Research & Audited Post-Audit Experiments (`EXP-R1`–`EXP-R4`) | `2038ea4`, `146f5a1`, `2a0afc1`, `d328ab1`, `5263da0`, `65b5407`, `4cecd20` | Remediated all P0/P1 defects (`DEC-06`–`DEC-15`): causal detection delay, decoupled `quality_abstention_threshold`, strategy-specific AURC & per-window thresholds, Freeze Index `NaN` on `<75%` valid samples, 6-channel axis/modality availability, held-out-only synthetic dropout isolation & empirical mask exclusion, tier-filtered specialist training (`ankleR_only` ranked above `ankleL_only`), unified YAML (`n_estimators=150`, `inner_cv_splits=5`), `hist_gb` estimator, Brier/ECE calibration, 64-bit peak RSS & NumPy E2E profiling, and `fold_models_cache`. Executed `19` clean LOSO runs (`54` strategy rows) + `EXP-R3` sensitivity & clinical/activity breakdowns + `EXP-R4` unified permutation XAI. |
| **Phase 2** | Independent Verification & Research Documentation | `82aeafa`, `7d3ddb1`, `540e5a4` | Independent re-audit (`docs/POST_AUDIT_VERIFICATION_REPORT.md`) issued **`PASS`** (`44 passed, 4 warnings`). Created governance ledger docs (`docs/RESEARCH_DECISION_LOG.md`, `docs/RESEARCH_EVIDENCE_LEDGER.md`, `docs/EXPERIMENT_REGISTRY.md`, `docs/LITERATURE_REVIEW_MATRIX.md`, `docs/dataset_card.md`, `docs/experiment_protocol.md`, `docs/research_question.md`, `docs/related_work.md`, `docs/limitations.md`, `docs/technical_handover.md`, `docs/thesis_outline.md`, `docs/university_alignment.md`, `docs/professor_outreach_templates.md`). Rewrote and locked `docs/research_report_draft.md` and `docs/supervisor_one_pager.md`, fixed statistical/editorial notes (`Rahman, R.`, `p < 0.0001`, `0/101` sensor-loss attribution, `383.3–1083.3 ms` delay qualification, participant-level Wilcoxon wording), and locked `_verify_frozen_v1_consistency()` in `scripts/generate_research_summary.py` (`540e5a4` unconditional audit closure). |
| **Phase 3** | UI Parity Fixes & Final UI Acceptance Testing | `5958f77` | Aligned `app/pages/3_Model_Lab.py` (`hist_gb`, `minimum_usable_channels=6`, `calibration_method`, `inner_cv_splits`, `n_jobs`, `min_consecutive_fog_windows`) and `app/pages/5_Reliability_Results.py` (Track 2 renders `tier_quality_score` for hierarchical runs + per-subject fold-tuned threshold). Expanded `tests/test_ui_imports.py` (`AppTest` parity checks) and created `docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md` (7-page test matrix + fresh-clone GitHub packaging assessment). |
| **Phase 4** | GitHub Packaging & Reproducibility | `8485b5b` | Configured `.gitignore` to track all `139` lightweight artifacts (`5` top-level `results/` files + `134` lightweight run files across `19` runs, `~3.1 MB`) in Git while keeping heavy `window_predictions.csv` (`169.25 MB`), `data/raw/` (`114.09 MB`), and `results/archive_pre_audit_v0/` (`105.66 MB`) out of Git. Added graceful fallback to `app/pages/5_Reliability_Results.py` when `window_predictions.csv` is absent, added `scripts/package_release_artifacts.py`, `results/v1_release_manifest.json`, `tests/test_packaging.py`, updated `README.md`, and added `requests>=2.31,<3.0` / `pyproject.toml` dependencies. |
| **Phase 5** | Publication Figures, Standalone PDFs, Screenshots & Demo Guide | `089f697` | Added `scripts/generate_phase5_deliverables.py` and generated `4` publication figures (`docs/figures/fig1_episode_replay_case_study.png`, `fig2_risk_coverage_aurc.png`, `fig3_ble_failure_anatomy.png`, `fig4_outage_rescue_and_efficiency.png`), `3` live UI screenshots (`docs/screenshots/ui_overview.png`, `ui_episode_replay.png`, `ui_report_export.png`), standalone PDFs (`docs/pdf/supervisor_one_pager.pdf` [1 page], `docs/pdf/research_report_v1.pdf` [13 pages]), `docs/DEMO_GUIDE.md`, and visual showcase updates in `README.md`. |
| **Phase 6** | Final Git Release, `v1.0.0` Freeze & Permanent Relocation | `d097d3a` + tag `v1.0.0` + GitHub Release + Relocation | Bumped packaging/citation metadata to `1.0.0` (`pyproject.toml`, `CITATION.cff`), created `CHANGELOG.md` and `docs/RELEASE_NOTES_v1.0.0.md`, tagged annotated `v1.0.0`, pushed `master` & `v1.0.0` to `origin`, built SHA-256 verified `dist/fog-trust-v1.0-results-runs.zip` + `dist/SHA256SUMS.txt`, and user manually published the live GitHub `v1.0.0` release. Relocated permanent workspace to `C:\C\Tanusri Gorai's major project\Project\`, rebuilt clean Python `3.11.9` `.venv`, and passed full post-relocation verification (`386/386` SHA-256 baseline matches, `pytest` `50 passed, 4 warnings`, live Streamlit check). |
| **Phase 7** | Literature Verification, Claim-to-Evidence Ledger & Academic Manuscript Refinement | Stage `7.8` Independent Audit **`PASS`** *(Phase 7 docs atop `d097d3a`; `v1.0.0` frozen code/results/tag untouched)* | Verified `Refs [1, 2, 5, 7, 9]` via full primary OA texts/APIs (`Rahman, R.` fix in `[5]`, Table 6 `11/5/6` `p < 0.001` scope in `[2]`, `MOESM4_ESM.docx` in `[6]`) while preserving honest `PARTIALLY VERIFIED` / `[VERIFY MAIN BODY ON VERSION OF RECORD]` flags for paywalled/Early Access `[3, 4, 6, 8]`. Created `docs/CLAIM_EVIDENCE_LEDGER.md` (`36` claims `CE-01`–`CE-36`: `19 VERIFIED`, `10 PARTIALLY VERIFIED`, `4 NOT SUPPORTED`, `3 UNVERIFIED`), `docs/THREATS_TO_VALIDITY.md` (`4` axes / `12` dimensions), and `docs/PHASE_7_COMPLETION_REPORT.md`; refined `docs/LITERATURE_REVIEW_MATRIX.md`, `docs/research_report_draft.md`, `docs/supervisor_one_pager.md`, `docs/university_alignment.md`, `docs/professor_outreach_templates.md`, and synced downstream docs (`related_work.md`, `dataset_card.md`, `experiment_protocol.md`, `research_question.md`, `thesis_outline.md`, `limitations.md`). Fixed `scripts/generate_phase5_deliverables.py` math regex ordering (`P2-1`) and rebuilt `docs/pdf/supervisor_one_pager.pdf` (`1` US Letter page using `9.8pt` font / `0.52 in` margins; raw `docs/supervisor_one_pager.md` is not guaranteed to fit on `1` page under generic `11pt` / `0.75 in` / `1.5` line-height formatting) + `docs/pdf/research_report_v1.pdf` (`15` pages), while `docs/figures/fig1..4.png` remained unchanged and byte-identical to `v1.0.0`. Passed independent Antigravity 2 audit (`PASS`, `0` P0/P1 findings) and `50/50` `pytest`. |

---

## 2. Phase 6 GitHub Release & Repository Details

Verified against local Git repository and live public GitHub Releases API (`https://api.github.com/repos/Tannumanu/fog-trust/releases` -> `HTTP 200`):

- **GitHub Repository (`origin`):** `https://github.com/Tannumanu/fog-trust.git`
- **Release Branch & Commit:** `master` at `d097d3a2e9c88f850cc885f384dd8ee85de231e9` (`16` total commits from `0fcf298`)
- **Annotated Git Tag:** `v1.0.0` (tag object `bf01f937bb5f48088c4f3db42ca3824eba442d66` -> `d097d3a`)
  - Tag message: `"FoG-Trust v1.0.0: Post-audit verified research workbench and frozen LOSO release"`
- **Published GitHub Release:**
  - **Title:** `FoG-Trust v1.0.0 — Audited 22-Subject LOSO Research Workbench`
  - **Tag:** `v1.0.0` (`draft: False`, `prerelease: False`)
- **Uploaded Release Binary Assets (`dist/` is gitignored locally; archived on GitHub Release):**
  - `fog-trust-v1.0-results-runs.zip` — **`24,310,379` bytes** (`23.18 MB` compressed), `153` run files (`7` required files + optional `permutation_importance.csv` + `19` heavy `window_predictions.csv` files totaling `169.25 MB`), SHA-256:
    `9c1c36cc11395d3de15cfb2b2121e05885399107d210571266f443dc430b3cdb`
  - `SHA256SUMS.txt` — **`20,626` bytes** (`159` lines covering the release zip + `139` Git-tracked lightweight results + `19` heavy `window_predictions.csv` files)
- **Version Metadata Intentionally Preserved vs. Bumped:**
  - `pyproject.toml` and `CITATION.cff` (`date-released: 2026-12-10`, `repository-code: "https://github.com/Tannumanu/fog-trust"`) were bumped to `1.0.0`.
  - `src/fogtrust/__init__.py` (`__version__ = "0.1.0"`) and `configs/default.yaml` (`project.version: "0.1.0"`) were kept untouched so `src/fogtrust/` and `configs/default.yaml` remain bit-for-bit identical to the audited `540e5a4` scientific baseline.

---

## 3. Frozen Scientific Baseline & Verified Research Findings

### 3.1 Baseline Provenance & Frozen Dataset Ground Truth
- **Scientific Freeze Commits:** Code & config baseline anchored at **`540e5a4`** (`d097d3a` merges zero code/config/result changes after `540e5a4`; `POST_AUDIT_VERIFICATION_REPORT.md` audited runs generated at `2038ea4..4cecd20` on `2026-12-09T05:38:17Z`–`08:33:14Z`).
- **Frozen Dataset Checksums (`data/raw/FoG-STAR/` — Zenodo `17838806` v3.0, CC BY 4.0):**
  - `sensor_data.csv` (`329,027 × 31`): SHA-256 `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477` (MD5 `952a37ab147da35e6d4e7a1e9bac44cb`)
  - `clinical_data.csv` (`22 × 10`): SHA-256 `91aa90f70e25d33d395077d21f2291de202809fecae0ff680f1522f942f5ead5`
- **Unified Experimental Protocol (`configs/default.yaml` & `docs/experiment_protocol.md`):**
  - `22`-subject Leave-One-Subject-Out (`LeaveOneGroupOut`), `16` subjects with FoG (`101` contiguous episodes: `36` Akinesia [`68.95%` of FoG samples], `35` Trembling, `30` Shuffling), `6` subjects (`6, 7, 8, 10, 14, 18`) with `0` FoG episodes.
  - `106` contiguous trials (`~1.523` hours at `60.0 Hz`), `64,327` FoG-positive samples (`19.55%`), `10,599` fixed sliding windows (`2.0 s` / `120` samples, `0.5 s` / `30`-sample stride, default `fog_fraction_threshold=0.25`).
  - Unified models: `RandomForest` (`n_estimators=150, max_depth=14, min_samples_leaf=2, class_weight=balanced_subsample, inner_cv_splits=5, calibration_method=sigmoid`), `HistGB` (`max_iter=60, max_depth=5, max_leaf_nodes=15, max_bins=64`), `LogisticRegression`, `DummyClassifier`.
  - Pre-audit runs (`14` folders in `results/archive_pre_audit_v0/`) are **superseded and invalid** for citations (`docs/FINAL_INDEPENDENT_AUDIT_REPORT.md` & `results/archive_pre_audit_v0/PRELIMINARY_PROVENANCE.md`).

### 3.2 Audited Key Empirical & Modeling Findings (From `results/data_audit.json`, `results/post_audit_all_metrics.csv`, `docs/research_report_draft.md`, & `docs/RESEARCH_EVIDENCE_LEDGER.md`)
1. **FoG-STAR Dataset & BLE Audit (`results/data_audit.json`):**
   - **Timestamp & Schema Corrections:** `sensor_data.csv` encodes `timestamp` in **seconds** (`1/60 s = 16.6667 ms`, `0` duplicates/non-monotonic steps/jumps), contradicting `README.txt` (`ms`). `clinical_data.csv` uses `fes-i` and `pdq8` (with isolated `NaN`s), contrary to `README.txt` (`fes_i`, `pdq_8`).
   - **Natural Missingness Regime:** Overall sample missingness `15.255%` (`17.694%` during FoG vs. `14.6623%` non-FoG); per-node `any_channel_missing_pct` = `ankleL 3.111%`, `ankleR 3.578%`, `back 8.619%`, `wrist 4.900%`. Partial-axis missingness occurs on `ankleR` (`2,281` rows), `back` (`4,238`), and `wrist` (`5,911`).
   - **Macro-Outages & Co-Failure Coupling:** All `177` contiguous channel `NaN` runs (`135` full-trial, `42` partial-trial) last `10.52–77.62 s` (`0.0% <= 100 ms`), requiring both fallback/abstention naturally and synthetic Markov stress tests (`100–1000 ms`) to probe short bursts. `ankleL` and `back` exhibit co-failure $\phi = 0.480$ ($P(\text{back missing}\mid \text{ankleL missing}) = 83.8\%$), whereas `wrist` drops nearly independently ($\phi = -0.041$ with `ankleL`); `0.000%` of samples lose all 4 IMUs simultaneously.
2. **Stage 1 Selective Trust Gating on Natural Data (`4-IMU RF`, `150` trees):**
   - `Strategy B` (`100.00%` coverage): `F1 = 0.6424`, `PR-AUC = 0.6287`, `AURC = 0.0852`, `88/101` detected (`13` model-error / `0` sensor-loss), `79.43 FA/hr`, `483.3 ms` causal delay.
   - `Strategy D` (`2D Trust Gate`, `80.68%` coverage): improves pooled `F1 = 0.7074`, `PR-AUC = 0.6531`, `AUROC = 0.8835`, specificity (`0.9202` vs. `0.8809`; paired participant-level Wilcoxon $p = 0.0012, n = 22$), and lowers `FA/hr` (`63.68` vs. `79.43`; subject $p = 0.0311, n = 22$), detecting `78/101` episodes (`20` model-error / `3` sensor-loss, `783.3 ms` median causal delay). Paired subject F1/PR-AUC gains (`n = 16`) are not statistically significant ($p = 0.2719$ / $p = 0.9399$).
3. **Where Hierarchical Routing (`C+D`) Excels vs. Natural Performance (Mandatory Guardrail 1):**
   - On **natural** data, `4-IMU D` already beats/matches `Hierarchical C+D` (`80.68%` vs. `78.43%` coverage, subject $p = 0.5446$ n.s.; lower `FA/hr` `63.68` vs. `93.22`, subject $p = 0.0100$). The pre-audit `+2.61%` natural claim was an artifact of pre-audit P0 bugs and **does not hold**.
   - On **held-out empirical multi-node dropout replay (`32.59%` missing)**, monolithic `4-IMU A` (`9.43%` cov, `12/101`), `4-IMU B` (`F1 = 0.4517`, `ECE = 0.1120`, `64/101`), and `4-IMU D` (`60.40%` cov, `F1 = 0.5987`, `43/101`, `29` model-error / `29` sensor-loss) degrade sharply. **`Hierarchical C+D` eliminates sensor-loss-attributed misses (`0/101`, leaving `20/101` model-error misses with `81/101` detected)**, recovering `80.09%` coverage (subject $p = 0.0033$), `0.8020` event recall (subject $p = 0.0033$), and `F1 = 0.6590`, trading off higher reduced-node `FA/hr` (`111.60` vs. `68.27`; subject $p = 0.0111$). Similarly under `Markov 500 ms` stress (`26.76%` missing), `C+D` rescues coverage (`76.56%` vs. `64.35%`, $p = 0.0002$) and events (`87/101` vs. `69/101`, $p = 0.0418$) at higher `FA/hr` (`176.59` vs. `72.21`, $p < 0.0001$ [`3.34e-06`]).
4. **Edge Compute Feasibility (`HistGB` vs. `<10 ms` E2E Target — Guardrail 4):**
   - `HistGB` (`0.29 MB` = `306,601` bytes) achieves `1.889 ms` single-window NumPy classifier inference (`6.4×` faster and `18.8×` smaller than RF `12.000 ms` / `5.50 MB`) and `F1 = 0.7200`, `PR-AUC = 0.7255`, `87/101` detected on `D` (`107.66 FA/hr`, subject $p = 0.0003$ vs. RF).
   - However, **no 4-IMU pipeline meets `<10 ms` end-to-end CPU latency** (`10.19–22.84 ms` clean 4-IMU E2E) because 24-channel `extract_window_features` + `score_windows` takes `9.29–14.57 ms`. (`3`-ch `ankleL_gyro` extraction takes `3.278 ms`, making single-sensor 3-ch `HistGB` sub-10 ms E2E a plausible but unbenchmarked hypothesis.)
5. **Ablations, `EXP-R3` Error Anatomy & XAI (`EXP-R4`):**
   - `ankleR_only D` (`6` ch) records highest pooled F1 (`0.7597`, `PR-AUC = 0.7007`), yet paired participant-level comparison vs. `4-IMU D` (`n = 16`) is non-significant for F1 ($p = 0.3942$) and increases `FA/hr` (`105.04` vs. `63.68`, $p = 0.0176$).
   - `EXP-R3`: Raising `min_consecutive_fog_windows` from `1` to `2` cuts RF `D` `FA/hr` (`63.68 -> 45.30`, `EvRec 0.7723 -> 0.7228`, `delay 783.3 -> 983.3 ms`). Window FPs cluster in `Turn Right` (`16.37%`), `Turn Left` (`16.19%`), and `Stand` (`15.58%`) vs. `Walking` (`2.88%`).
   - Top XAI (`permutation_importance_all_4_imus.csv`): `ankleR_gyro_z_rms`, `ankleR_gyro_z_energy`, `ankleL_gyro_z_rms`, `ankleL_gyro_z_median`, `ankleR_acc_freeze_index`.
   - Grouped Platt scaling cuts `LogisticRegression` Brier (`0.1781 -> 0.1519`, `ECE 0.1458 -> 0.0963`) and slightly improves `HistGB` (`0.1113 -> 0.1108`), while RF stays nearly calibrated with slight Brier shift (`0.1140 -> 0.1168`, `ECE 0.0298 -> 0.0224`).

---

## 4. Completed Audits & Verification Record

| Audit / Verification Check | Executor & Date | Scope & Method | Observed Result |
|---|---|---|---|
| **Pre-Audit Independent Review** | Antigravity 2 (`2026-12-09`) | Inspection of `0fcf298` source, CSVs, UI, `32/32` pytest | **`CONDITIONAL HOLD`** (`docs/FINAL_INDEPENDENT_AUDIT_REPORT.md`) — identified 6 P0 & core P1 defects. |
| **Post-Audit Independent Verification** | Antigravity 2 (`2026-12-09`, `4cecd20`) | Verified commits `2038ea4..4cecd20`, `19` runs (`54` rows), `EXP-R3`, `XAI`, UI parity, `44/44` pytest | **`PASS`** (`docs/POST_AUDIT_VERIFICATION_REPORT.md`), followed by unconditional doc closure at **`540e5a4`**. |
| **Frozen Narrative Provenance Safeguard** | `scripts/generate_research_summary.py` (`2026-12-11` in new root) | `_verify_frozen_v1_consistency()` checks SHA-256, `19` runs, `20` run-strategy assertions, `10` Wilcoxon checks, `exp_r3` & `tier_quality_score` counts | **`[OK] Frozen v1.0 provenance & narrative consistency verified (19 runs, 20 run-strategy blocks, 10 Wilcoxon checks).`** |
| **Release & Packaging Checksum Verification** | `scripts/package_release_artifacts.py --mode verify --strict-full` (`2026-12-11` in new root) | Verifies Python runtime, dataset SHA-256, `139` lightweight artifacts, `19/19` `window_predictions.csv`, & `SHA256SUMS.txt` | **`[OK] Python 3.11.9 | Lightweight Git artifacts verified: 139 | Release window_predictions.csv present: 19/19 | FoG-STAR CSV: VERIFIED | Checksum mismatches: 0`** |
| **ZIP & Post-Relocation File Integrity** | `zipfile.ZipFile.testzip()` & 386-file SHA-256 diff (`2026-12-11`) | Compared all `386` non-cache files across `src, configs, results, docs, app, tests, scripts, dist, data` vs. original folder + full CRC test of zip | **`FILES_CHECKED: 386 DIFFS: []`**, **`ZIP_ENTRIES: 153 BAD_ENTRY: None`** |
| **Full Automated `pytest` Suite (Relocated `.venv`)** | `.\.venv\Scripts\pytest.exe` (`2026-12-11`) | `15` test modules (`tests/test_*.py`: schema, audit, windowing, gaps, imputation, features, leakage, synthetic dropout, hierarchical routing, metrics, explainability, reporting, config/clinical, UI `AppTest` parity, packaging) | **`50 passed, 4 warnings in 61.69s`** *(the 4 warnings are expected `SimpleImputer` missing-channel `UserWarning`s in `test_empirical_replay_inside_loso_excludes_held_out_subject`).* |
| **CLI & Streamlit Live Launch Check (Relocated)** | `--help` across all `7` pipeline CLI scripts + headless Chromium check on `http://127.0.0.1:8501` (`2026-12-11`) | Launched `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py` from new root; verified **Overview** & **Reliability Results** rendered cleanly with `0` exceptions | **PASS** *(Earlier Phase 3 walkthrough also covered all 7 pages; long LOSO training buttons intentionally unclicked to preserve frozen `19` runs.)* |
| **Live GitHub Release API Check** | `GET https://api.github.com/repos/Tannumanu/fog-trust/releases` (`2026-12-11`) | Verified `v1.0.0` release visibility and asset upload states | **`HTTP 200`**, `draft: False`, `prerelease: False`, both zip & checksums `uploaded`. |
| **Phase 7 Independent Audit (Stage 7.8)** | Antigravity 2 (`2026-12-11`) | Read-only audit across all `14` Phase 7 docs, BibTeX `[1]–[9]`, `CE-01`–`CE-36`, `scipy` Wilcoxon recomputation (`fold_metrics.csv`), `data_audit.json`, `window_predictions.csv`, & `generate_research_summary.py` determinism | **`PASS`** (`0` Critical / `0` Major findings; `4` non-blocking `P2` items resolved in Stage `7.9` with PDFs rebuilt cleanly to `1` page + `15` pages). |

---

## 5. Remaining Tasks & Open / Unresolved Items

No blocking bugs remain for the `v1.0.0` software release. The following verified open items remain explicitly tracked from project documents:

### 5.1 Pre-Outreach & Pre-Thesis Verification Items
1. **Manual Human UI Sign-Off (`[ ] PENDING`):** All `7` pages in `docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md` (§4 L52–116) have automated and agent-browser checks passing, but still hold `[ ] PASS / [ ] FAIL (PENDING)` checkboxes awaiting final human click-through and OS download verification.
2. **Literature Access Boundaries (`Refs [3, 4, 6, 8]` — Resolved & Scoped in Phase 7):** All `[1]–[9]` bibliographic IDs, DOIs/PMIDs, and open-access texts (`[1, 2, 5, 7, 9]`) are **`VERIFIED`** in `docs/LITERATURE_REVIEW_MATRIX.md` with zero uninvestigated `[VERIFY ...]` placeholders remaining. Four sources remain honestly marked **`PARTIALLY VERIFIED`** (`[3]` IEEE TETC, `[4]` IEEE TITB, `[8]` MIT Press paywalled full texts; `[6]` `Cheng et al. (2026)` Early Access preview verified via abstract + `MOESM4_ESM.docx`, tagged `[VERIFY MAIN BODY ON VERSION OF RECORD]` under `CE-35`) until institutional/VoR full-text access is obtained.
3. **Supervisor Eligibility & Exclusion Verification:** In `docs/university_alignment.md` / `docs/LITERATURE_REVIEW_MATRIX.md` / `docs/FOG_TRUST_MASTER_RESEARCH_CONTEXT.md` §4 item 13:
   - Verify Master's admission eligibility for **Prof. Hansung Lee (GKNU, Dept. of Computer Education)** and re-verify faculty status/URLs prior to sending outreach (`docs/university_alignment.md` explicitly advises verifying current supervision availability directly with each department).

### 5.2 Non-Blocking `P2` Technical & Documentation Notes (Preserve `v1.0.0` Untouched)
1. **Metadata Field Bug (`POST_AUDIT_VERIFICATION_REPORT.md` §5.1):** `cross_validation.py` L380–382 writes `test_only_mean_post_corruption_missing_pct = 0.0` in synthetic `run_metadata.json` files (missing lookup key). Always report true `26.44%–32.59%` test missingness from `window_predictions.csv` instead of that metadata field.
2. **Unbenchmarked Single-Sensor `HistGB` E2E Latency:** `3`-ch `ankleL_gyro` feature extraction (`3.278 ms`) + `HistGB` (`1.889 ms`) suggests plausible `<10 ms` single-sensor E2E CPU execution, but this exact combination (`reference_ankleL_gyro + hist_gb`) has not been empirically executed yet (`POST_AUDIT_VERIFICATION_REPORT.md` §4.4, §6.2).
3. **Optional `P2` Algorithmic Enhancements Deferred Beyond `v1.0.0`:** Gravity-removed dynamic acceleration features (`DEC-15`) and a calibration reliability diagram figure remain unimplemented future options.
4. **Old Workspace Example Paths in Two Pre-Relocation Docs:** `docs/FINAL_UI_ACCEPTANCE_TEST_PLAN.md` (L14, L22) and `docs/DEMO_GUIDE.md` (L10) still show `Set-Location C:\Users\karan\.gemini\antigravity\scratch\fog-trust` in example PowerShell commands.
5. **Windows PowerShell ExecutionPolicy & Old Scratch Folder:** Host `Restricted` execution policy blocks `.\.venv\Scripts\Activate.ps1` (Python's signed script itself is valid, `.venv\Scripts\activate.bat` works in `cmd`, and direct `.\.venv\Scripts\python.exe` / `.\.venv\Scripts\pytest.exe` / `.\.venv\Scripts\streamlit.exe` calls work without activating). The old folder `C:\Users\karan\.gemini\antigravity\scratch\fog-trust` still exists on disk until the user chooses to delete it.

---

## 6. Roadmap: Phase 7, Phase 8, and Future Extensions (Phase 9)

*(Work in Phases 7–8 is strictly documentation/academic preparation anchored to frozen `v1.0.0`. Any new modeling or app code in Phase 9 belongs on a separate Git branch, e.g. `feature/v1.1-*`, never mutating tag `v1.0.0`.)*

### Phase 7 — Literature Review, Claim Ledger & Manuscript Refinement (`✅ Complete — Stage 7.8 Audit PASS`)
- Delivered all Phase 7 documentation (`CLAIM_EVIDENCE_LEDGER.md`, `LITERATURE_REVIEW_MATRIX.md`, `THREATS_TO_VALIDITY.md`, refined `research_report_draft.md`, `supervisor_one_pager.md`, `university_alignment.md`, `professor_outreach_templates.md`, synced downstream docs, rebuilt PDFs, and `PHASE_7_COMPLETION_REPORT.md`). Pending optional clean documentation-only commit/push on top of `d097d3a` (keeping tag `v1.0.0` immutable).

### Phase 8 — Professor-Specific Research Alignment & Academic Outreach
1. Verify current faculty appointments, program/department M.S. eligibility (including GKNU Dept. of Computer Education), and exact lab URLs referenced in `docs/university_alignment.md` and `docs/LITERATURE_REVIEW_MATRIX.md`.
2. Prepare professor-specific inquiry emails grounded in `docs/professor_outreach_templates.md` without overclaiming PD specificity for adjacent gait/edge/healthcare labs (Chosun, GKNU, Inje, KNU, KOREATECH, Keimyung, Sun Moon, PKNU, etc.).
3. Package verified outreach attachments: `docs/pdf/supervisor_one_pager.pdf`, finalized thesis/report PDF, GitHub `v1.0.0` repository & Release link (`https://github.com/Tannumanu/fog-trust/releases/tag/v1.0.0`), and live demo script (`docs/DEMO_GUIDE.md`).

### Phase 9 — Future Technical Extensions (Post-`v1.0.0` Feature Branch Only)
- Optional Stage-2 1D-CNN single-ankle reference benchmark (`CristianTuretta/FoG-STAR` architecture comparison under LOSO), empirical 3-ch `HistGB` latency test (`<10 ms` E2E verification), gravity-removal dynamic features, or Android/wearable real-time BLE client & ONNX/TFLite export on a dedicated feature branch (`v1.1+`) without modifying `v1.0.0`.

---

## 7. Strict Operating Rules for Future AI Agents

Every future AI session working on this project **MUST** obey these rules without exception:

1. **Use Only the Canonical Workspace:** Always operate inside **`C:\C\Tanusri Gorai's major project\Project\`**. Never read, edit, run tests in, or cite `C:\Users\karan\.gemini\antigravity\scratch\fog-trust`. Start every new coding/doc session by inspecting `git status --short` and this `docs/PROJECT_MASTER_STATUS.md`.
2. **Treat `v1.0.0` Scientific Code, Configs & Results as Frozen & Immutable:**
   - **DO NOT** modify `src/fogtrust/`, `configs/default.yaml`, `results/data_audit.json`, `results/post_audit_all_metrics.csv`, `results/exp_r3_*`, `results/permutation_importance_all_4_imus.csv`, `results/runs/*`, or `results/v1_release_manifest.json` during Phases 7–8.
   - **DO NOT** rerun the `19` LOSO experiments or click the `"Run 22-Subject LOSO Evaluation"` / `"Run Synthetic Stress-Test LOSO"` buttons in Streamlit Pages 4–5 unless explicitly creating a separate post-`v1.0.0` `v1.1+` feature branch.
   - **DO NOT** amend, re-tag, delete, or force-push tag `v1.0.0` or commit `d097d3a` / `540e5a4`.
3. **Zero Hallucinations & Strict Source Traceability:**
   - Cite numbers **only** if observed directly in `results/post_audit_all_metrics.csv`, `results/data_audit.json`, `results/exp_r3_*`, `results/permutation_importance_all_4_imus.csv`, `results/runs/*/fold_metrics.csv`, `docs/CLAIM_EVIDENCE_LEDGER.md` (`CE-01`–`CE-36`), `docs/research_report_draft.md`, `docs/RESEARCH_EVIDENCE_LEDGER.md`, or `docs/POST_AUDIT_VERIFICATION_REPORT.md`.
   - **NEVER cite** `results/archive_pre_audit_v0/` outputs as research results.
   - **NEVER cite** `run_metadata.json`'s `test_only_mean_post_corruption_missing_pct = 0.0` (report `26.44%–32.59%` from `window_predictions.csv`).
   - **NEVER remove or contradict** the 6 mandatory interpretive guardrails (`POST_AUDIT_VERIFICATION_REPORT.md` §4): (1) natural `C+D` does not beat `4-IMU D` — `C+D` wins under multi-node failures; (2) AURC explanations; (3) ambiguity abstention splitting noisy FP runs; (4) `HistGB` model `<2 ms` vs. 4-IMU E2E `>10 ms`; (5) Platt RF vs. LR calibration nuance; (6) `ankleR_only` non-significant subject F1 (`p=0.3942`) + `n <= 22` / `n = 16` exploratory scope caveats.
   - **NEVER invent** DOIs, PMIDs, page numbers, paper claims, sample sizes, or professor research topics; preserve `[VERIFY MAIN BODY ON VERSION OF RECORD]` and `CE-34`/`CE-35`/`CE-36` `UNVERIFIED` markers until directly verified.
4. **Preserve & Run Consistency Safeguards After Edits:**
   - Never bypass or delete `_verify_frozen_v1_consistency()` in `scripts/generate_research_summary.py`.
   - Whenever touching documentation generators, packaging scripts, tests, or UI files, run from `C:\C\Tanusri Gorai's major project\Project`:
     ```powershell
     .\.venv\Scripts\python.exe scripts\package_release_artifacts.py --mode verify --strict-full
     .\.venv\Scripts\python.exe scripts\generate_research_summary.py
     .\.venv\Scripts\pytest.exe
     ```
5. **Windows PowerShell & Environment Hygiene:**
   - Invoke `.venv` binaries directly (`.\.venv\Scripts\python.exe`, `.\.venv\Scripts\pytest.exe`, `.\.venv\Scripts\streamlit.exe`) or activate via `.venv\Scripts\activate.bat` in `cmd` (`Restricted` host execution policy blocks `.ps1` activation scripts). Always quote `"C:\C\Tanusri Gorai's major project\Project"` in PowerShell commands because of spaces and the apostrophe in `Gorai's`.
   - Remember `.venv/`, `data/raw/`, `results/runs/*/window_predictions.csv`, `results/archive_pre_audit_v0/`, and `dist/` are intentionally gitignored.
6. **Prevent Duplicated Work & Respect User Approval Gates:**
   - Read existing `docs/` files (`CLAIM_EVIDENCE_LEDGER.md`, `LITERATURE_REVIEW_MATRIX.md`, `THREATS_TO_VALIDITY.md`, `PHASE_7_COMPLETION_REPORT.md`, `thesis_outline.md`, `university_alignment.md`, `professor_outreach_templates.md`, `research_report_draft.md`) before drafting new thesis chapters or outreach letters — extend the audited canonical drafts rather than creating competing duplicates.
   - Do not commit, push, modify scope, or transition between phases (e.g. starting Phase 7, 8, or 9) without explicit user approval.
