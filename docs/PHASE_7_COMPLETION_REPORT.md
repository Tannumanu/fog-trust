# FoG-Trust — Phase 7 Completion Report

**Project Root:** `C:\C\Tanusri Gorai's major project\Project\`  
**Software Baseline Preserved:** `v1.0.0` (commit `d097d3a`; frozen scientific baseline `540e5a4`)  
**Completion Date:** `2026-12-11`  
**Phase 7 Independent Audit Verdict (Antigravity 2 — Stage 7.8):** **`PASS`** (`0` Critical / `0` Major findings; all `4` minor `P2` housekeeping notes resolved in Stage 7.9)

---

## 1. Tasks Completed Across Stages 7.1–7.9

| Stage | Scope & Execution Summary | Key Verified Outputs |
|---|---|---|
| **Stage 7.1** | Audited `docs/PROJECT_MASTER_STATUS.md`, existing literature placeholders, and Git/`v1.0.0` baseline. | Cataloged all `7` flagged references (`Refs [1, 2, 5, 6, 7, 8, 9]`) plus `[3, 4]` and identified master-status discrepancies. |
| **Stage 7.2** | Executed primary-source bibliographic and methodological verification via publisher APIs, PMC, Crossref, arXiv, NeurIPS/PMLR OA PDFs, GitHub, and `MOESM4_ESM.docx`. | Verified `5` full OA texts (`Refs [1, 2, 5, 7, 9]`), corrected `Mahi, R.` -> `Rahman, R.` (`[5]`), resolved exact `Borzì (2025)` `11/5/6` Table 6 `p < 0.001` scope (`[2]`), and audited `Cheng et al. (2026)` abstract + Tables S1–S6 (`[6]`). |
| **Stage 7.3** | Completed and independently verified the `9`-theme literature positioning matrix & BibTeX register (`Refs [1]–[9]`). | [LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md) (`PASS` from Antigravity 2), explicitly guarding against overclaiming invention (`CE-32`). |
| **Stage 7.4** | Constructed the centralized claim-to-evidence ledger superseding Phase 2 `CLM-01..CLM-16` with full `4`-status classification and corrected audit metrics (`15.20%` vs. `4.46%`, `6,763`, `OFF-medication`). | [CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md) (`36` claims `CE-01`–`CE-36`, `PASS` from Antigravity 2) + pointer in [RESEARCH_EVIDENCE_LEDGER.md](RESEARCH_EVIDENCE_LEDGER.md). |
| **Stage 7.5** | Refined research manuscript, report generator consistency guard, and downstream narrative documents (`related_work.md`, `dataset_card.md`, `experiment_protocol.md`, `research_question.md`, `thesis_outline.md`). | [research_report_draft.md](research_report_draft.md) & [generate_research_summary.py](../scripts/generate_research_summary.py) with `_verify_frozen_v1_consistency()` intact. |
| **Stage 7.6** | Built four-axis threats-to-validity taxonomy (`12` §7 dimensions) and applied `P2-1` Table 6 (`p < 0.001`) clarification in draft report. | [THREATS_TO_VALIDITY.md](THREATS_TO_VALIDITY.md) & cross-link in [limitations.md](limitations.md). |
| **Stage 7.7** | Updated supervisor-facing brief and academic outreach planning files while enforcing pre-send hold and `CE-36` institutional verification rules. | [supervisor_one_pager.md](supervisor_one_pager.md), [university_alignment.md](university_alignment.md), [professor_outreach_templates.md](professor_outreach_templates.md). |
| **Stage 7.8** | Independent read-only audit by Antigravity 2 across all `14` Phase 7 docs, generator scripts, `results/`, `data_audit.json`, `fold_metrics.csv` (`scipy` Wilcoxon checks), and `window_predictions.csv`. | **Verdict: `PASS`** (`0` P0, `0` P1, `4` minor non-blocking `P2` items: `P2-1..P2-4`). |
| **Stage 7.9** | Resolved `P2-1` (`_inline_md_to_html` `$` regex order), `P2-2` (Option B: designated `docs/pdf/supervisor_one_pager.pdf` at `9.8pt` / `0.52 in` as the official `1`-page printable deliverable while clarifying raw `docs/supervisor_one_pager.md` is not guaranteed to fit on `1` page under generic `11pt` / `0.75 in` / `1.5` line-height formatting), `P2-3` (stale stage labels), rebuilt standalone PDFs, prepared completion report & master status (`P2-4` clean Git index check). | [research_report_v1.pdf](pdf/research_report_v1.pdf) (`15` pages), [supervisor_one_pager.pdf](pdf/supervisor_one_pager.pdf) (`1` page), [PHASE_7_COMPLETION_REPORT.md](PHASE_7_COMPLETION_REPORT.md), [PROJECT_MASTER_STATUS.md](PROJECT_MASTER_STATUS.md). |

---

## 2. Literature Verification Status (`Refs [1]–[9]`)

No uninvestigated legacy `[VERIFY FULL TEXT / DOI / PAGE RANGE]` placeholders remain. Every reference carries primary-source metadata and an explicit access scope in [LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md):

### Verified via Full Open-Access Text & Official Metadata (`5` of `9`)
1. **`[1]` Borzì et al. (2026)** — *Scientific Data* `13(1):305`, DOI: `10.1038/s41597-026-06645-1`, PMID `41588027`, PMCID `PMC12946194`, Zenodo `17838806`. (`16` authors; `VERIFIED` via Nature OA full text, PMC, Crossref & GitHub).
2. **`[2]` Borzì et al. (2025)** — *Journal of Parkinson's Disease* `15(1):163–181`, DOI: `10.1177/1877718X241302766`, PMID `40091409`, PMCID `PMC13347412`. (`14` authors; `VERIFIED` via PMC OA full text, PubMed & Crossref; confirms `Table 6` `p < 0.001` refers specifically to left-ankle gyroscope vs. accelerometer via `11/5/6` Mann–Whitney U ROC tests).
3. **`[5]` Soumma et al. (2025)** — *IEEE EMBC 2025*, pp. `1–7`, DOI: `10.1109/EMBC58623.2025.11254302`, PMID `41336735`, `arXiv:2411.11764`. (`7` authors; corrected `Rahman, R.`; `VERIFIED` via full `arXiv` HTML, IEEE Crossref, PubMed & GitHub).
4. **`[7]` Geifman & El-Yaniv (2017)** — *NeurIPS 2017*, Vol. `30`, pp. `4878–4887`, `arXiv:1705.08500`. (`VERIFIED` via full `10`-page NeurIPS OA PDF, BibTeX & OpenAlex).
5. **`[9]` Guo et al. (2017)** — *ICML 2017*, *PMLR* Vol. `70`, pp. `1321–1330`. (`VERIFIED` via full `10`-page PMLR OA PDF & BibTeX).

### Partially Verified / Explicitly Scoped Sources (`4` of `9`)
1. **`[3]` Demrozi et al. (2023)** — *IEEE TETC* `11(4):839–850`, DOI: `10.1109/TETC.2023.3274189`. **`PARTIALLY VERIFIED`:** Crossref metadata verified and WBAN timing (`~2–5 ms` inter-IMU sync) corroborated via `[1, 2]`; IEEE Xplore PDF paywalled.
2. **`[4]` Bächlin et al. (2010)** — *IEEE TITB* `14(2):436–446`, DOI: `10.1109/TITB.2009.2036165`, PMID `19906597`. **`PARTIALLY VERIFIED`:** Crossref DOI and PubMed `19906597` abstract verified; IEEE Xplore PDF paywalled.
3. **`[6]` Cheng et al. (2026)** — *Scientific Reports* (Early Access Accepted Manuscript Preview, `23 Nov 2026`), DOI: `10.1038/s41598-026-81436-7`. **`PARTIALLY VERIFIED`:** Crossref, Nature OA abstract, and complete supplementary Tables S1–S6 (`MOESM4_ESM.docx`) verified; flagged **`[VERIFY MAIN BODY ON VERSION OF RECORD]`** for body text or any unreported Brier/ECE details (`CE-35`).
4. **`[8]` Platt (2000 / 1999 preprint)** — *Advances in Large-Margin Classifiers*, pp. `61–74`, The MIT Press, ISBN `9780262194488`, DOI: `10.7551/mitpress/1113.003.0008`. **`PARTIALLY VERIFIED`:** MIT Press Crossref chapter DOI, editors, ISBN & `pp. 61–74` verified; MIT Direct PDF returned `HTTP 403` paywall, sigmoid formulation corroborated via `[9]` §4.1.

*(Additionally, `Phase 8` institutional verification remains intentionally open for co-listed faculty records and GKNU Dept. of Computer Education M.S. admission eligibility per `CE-36`.)*

---

## 3. Claim-to-Evidence Ledger Summary (`CE-01`–`CE-36`)

All quantitative, methodological, and positioning claims in [CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md) trace directly to primary experimental files (`results/data_audit.json`, `results/post_audit_all_metrics.csv`, `results/exp_r3_*`, `results/permutation_importance_all_4_imus.csv`, `results/runs/*/fold_metrics.csv`, `window_predictions.csv`, `gt_event_attribution.csv`) or verified literature:

- **`VERIFIED` (`19` claims — `CE-01..CE-07`, `CE-09..CE-11`, `CE-14`, `CE-17..CE-19`, `CE-21`, `CE-23..CE-25`, `CE-28`):** Audited FoG-STAR schema/timestamps/macro-outages (`177` runs `10.52–77.62 s`, $\phi=0.480$, `15.20%` test windows raw NaN / `4.46%` mean miss), leak-free LOSO thresholds, Strategy `D` natural specificity/`FA/hr` gains, `Hier C+D` `0/101` sensor-loss vs. `20/101` model-error attribution under Empirical Replay (`80.09%` cov, `p = 0.0033`), manifestation recall hierarchy (`Akinesia` > `Trembling` > `Shuffling`), activity FP clustering (`6,763` negative windows), `k=2` persistence trade-off (`63.68 -> 45.30 FA/hr`), and complete `4-IMU` CPU runtime/memory footprint.
- **`PARTIALLY VERIFIED` (`10` claims — `CE-08`, `CE-12..CE-13`, `CE-15..CE-16`, `CE-20`, `CE-22`, `CE-26..CE-27`, `CE-29`):** Scoped appropriately where Markov parameters reflect stress sweeps rather than fitted `<100 ms` CSV gaps (`CE-08`), Platt `ECE` vs. `RF` `Brier` trade-off (`CE-12`), `11/5/6` CNN vs. `22`-LOSO RF non-equivalence (`CE-13`), single-model label-threshold check (`CE-15`), offline causal delay scope (`CE-16`), `Hier C+D` `FA/hr` elevation under empirical replay/burst stress (`CE-20`), counterfactual `AURC` bounds (`CE-22`), exploratory uncorrected Spearman associations (`CE-26`), `27` unadjusted paired Wilcoxon tests (`CE-27`), and retrospective contribution boundaries (`CE-29`).
- **`NOT SUPPORTED` — Explicitly Rejected or Bounded (`4` claims — `CE-30..CE-33`):**
  - `CE-30`: Refuted pre-audit natural `Hier C+D` `+2.61%` (`p = 0.0392`) coverage claim (`results/archive_pre_audit_v0/`, actual `540e5a4` natural `C+D` vs. `4-IMU D` = `78.43%` vs. `80.68%`, `p = 0.5446`).
  - `CE-31`: Refuted `<10 ms` `4-IMU` end-to-end CPU latency (`10.1934–22.8406 ms` across all `4-IMU` pipelines due to `9.31–12.08 ms` `24`-ch feature extraction).
  - `CE-32`: Refuted claims of inventing wearable IMU FoG detection, multi-location monitoring, sensor fallback, selective prediction, or probability calibration, or performing PD diagnosis (`0` healthy controls).
  - `CE-33`: Refuted using `run_metadata.json`'s frozen `test_only_mean_post_corruption_missing_pct = 0.0` logger bug (`P2`) or treating counterfactual `Strategy A` `Markov 100 ms` `AURC = 0.1614*` (`0.00%` operational coverage) as active performance.
- **`UNVERIFIED` (`3` claims — `CE-34..CE-36`):**
  - `CE-34`: Combined `3`-channel `ankleL_gyro` (`3.2781 ms` features) + `HistGB` (`1.889 ms` classifier) sub-`10 ms` E2E hypothesis (unbuilt in `v1.0.0`).
  - `CE-35`: Uninspected Version-of-Record main-body text in `Cheng et al. (2026)` `[6]`.
  - `CE-36`: Prospective supervisor admissions/intake and **GKNU Dept. of Computer Education** M.S. eligibility.

---

## 4. Documents Created, Updated, and Verified (`v1.0.0` Code/Results Untouched)

- **Created in Phase 7:**
  - [docs/CLAIM_EVIDENCE_LEDGER.md](CLAIM_EVIDENCE_LEDGER.md)
  - [docs/THREATS_TO_VALIDITY.md](THREATS_TO_VALIDITY.md)
  - [docs/PHASE_7_COMPLETION_REPORT.md](PHASE_7_COMPLETION_REPORT.md) *(this document)*
- **Updated in Phase 7:**
  - [docs/LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md), [docs/RESEARCH_EVIDENCE_LEDGER.md](RESEARCH_EVIDENCE_LEDGER.md), [docs/research_report_draft.md](research_report_draft.md), [docs/supervisor_one_pager.md](supervisor_one_pager.md)
  - [docs/university_alignment.md](university_alignment.md), [docs/professor_outreach_templates.md](professor_outreach_templates.md), [docs/limitations.md](limitations.md)
  - [docs/related_work.md](related_work.md), [docs/dataset_card.md](dataset_card.md), [docs/experiment_protocol.md](experiment_protocol.md), [docs/research_question.md](research_question.md), [docs/thesis_outline.md](thesis_outline.md), [docs/PROJECT_MASTER_STATUS.md](PROJECT_MASTER_STATUS.md)
  - [scripts/generate_research_summary.py](../scripts/generate_research_summary.py) *(report & one-pager text aligned; `_verify_frozen_v1_consistency()` unchanged)*
  - [scripts/generate_phase5_deliverables.py](../scripts/generate_phase5_deliverables.py) *(`P2-1` `_inline_md_to_html` `$` regex fix before standalone PDF rebuild)*
  - Standalone PDFs rebuilt cleanly under project print CSS: [docs/pdf/supervisor_one_pager.pdf](pdf/supervisor_one_pager.pdf) (`1` US Letter page using `9.8pt` font / `0.52 in` margins; raw [supervisor_one_pager.md](supervisor_one_pager.md) is not guaranteed to fit on `1` page under generic `11pt` / `0.75 in` / `1.5` line-height formatting) and [docs/pdf/research_report_v1.pdf](pdf/research_report_v1.pdf) (`15` pages). The four figures `docs/figures/fig1..4.png` are unchanged and byte-identical to their `v1.0.0` (`d097d3a`) versions.
- **Frozen `v1.0.0` Scope Confirmed Immutable:** Zero changes to `src/fogtrust/`, `configs/default.yaml`, `results/`, `app/`, `tests/`, or tag `v1.0.0`.

---

## 5. Remaining Blockers / Open Items Deferred Beyond Phase 7 & Recommended Next Steps

1. **Outreach Governance Gate (`Phase 8`):** Do **not** send emails until live verification confirms official faculty appointments, publications (`SeongKi Kim`, `Armand Poupi`, `Young-Woo Kwon`, `SeungJae Lee`, `Hansung Lee`, `Ji Hye Won`, `Yeong-Seok Seo`), **GKNU Dept. of Computer Education** M.S. eligibility (`CE-36`), and active intake.
2. **Paywalled / Early Access Literature Access:** Obtain institutional full-text PDFs for `[3, 4, 8]` or Version of Record for `[6]` (`CE-35`) if full-body citations beyond their verified DOIs/abstracts/supplements are needed in a journal manuscript.
3. **Human UI Click-Through Checkboxes:** User sign-off checkboxes in [FINAL_UI_ACCEPTANCE_TEST_PLAN.md](FINAL_UI_ACCEPTANCE_TEST_PLAN.md) remain `[ ] PENDING` for convenient human walk-through prior to live demos.
4. **Optional Non-Blocking Housekeeping:** Two pre-relocation docs ([FINAL_UI_ACCEPTANCE_TEST_PLAN.md](FINAL_UI_ACCEPTANCE_TEST_PLAN.md), [DEMO_GUIDE.md](DEMO_GUIDE.md)) still mention the legacy scratch example path in PowerShell snippets, and `v1.1+` technical extensions (`3`-ch `ankleL_gyro + HistGB`, `1D-CNN`, Android BLE) remain isolated for **Phase 9** on a separate branch.
5. **Immediate Recommended Next Actions:** Review and commit these verified Phase 7 documentation changes on `master` (preserving tag `v1.0.0` at `d097d3a` untouched), then proceed cleanly to **Phase 8** when approved.
