# Professor Outreach Framing & Email Guide (Phase 7 Research-Aligned Draft)

> **PRE-SEND GOVERNANCE HOLD (Do Not Contact Yet):**  
> This guide prepares honest, evidence-grounded technical framing for post-`v1.0.0` academic outreach. **Do not send emails yet.** Live university/faculty verification, active M.S. admission eligibility checks (especially GKNU Dept. of Computer Education, `CE-36`), and confirmation of supervision availability are handled separately in **Phase 8**.
>
> **Strict Honesty Rules:**  
> 1. Never state or imply that a professor is accepting students or has funding without official Phase 8 confirmation.  
> 2. Never claim a professor works on Parkinson's disease or FoG unless their verified record demonstrates it (`Refs` in [LITERATURE_REVIEW_MATRIX.md](LITERATURE_REVIEW_MATRIX.md) §3).  
> 3. Never cite refuted pre-audit numbers (`archive_pre_audit_v0/`, natural `+2.61%` coverage `CE-30`, or `<10 ms` 4-IMU CPU E2E runtime `CE-31`), nor describe `FoG-Trust` as a clinical diagnostic or fall-prevention device (`CE-32`).

---

## 1. Audited Core Project Summary Paragraph (Consistent Across All Inquiries)

> I built **FoG-Trust** (`v1.0.0`, open-source at `https://github.com/Tannumanu/fog-trust`), a reproducible, leakage-controlled evaluation workbench examining how Bluetooth Low Energy (BLE) packet drops and prolonged sensor disconnections affect Freezing-of-Gait (FoG) monitoring on the public **FoG-STAR** dataset ($n = 22$ OFF-medication participants with Parkinson's disease, `4` IMUs at `60 Hz`, `101` clinician-annotated episodes). Direct auditing of the released dataset revealed that timestamp encoding uses seconds rather than milliseconds and that all `177` natural `NaN` gaps are multi-second macro-outages (`10.52–77.62 s`) with strong co-failure between left-ankle and lower-back nodes ($\phi = 0.480$). Rather than imputing across lost sensors or discarding corrupted frames, FoG-Trust pairs empirical dropout replay and held-out Markov burst stress with a two-dimensional Trust Gate (`Signal Quality` $\times$ `Platt-Calibrated Confidence`) and `7`-tier hierarchical fallback under strict `22`-subject Leave-One-Subject-Out (LOSO) validation (`10,599` windows). While clean natural performance favors monolithic `4-IMU` gating (`63.68` vs. `79.43` false alerts/hr ungated, subject Wilcoxon $p = 0.0311$), under held-out empirical multi-node outage replay hierarchical fallback eliminates sensor-loss-attributed episode misses (`0/101` vs. `29/101`, lifting coverage from `60.40%` to `80.09%`, $p = 0.0033$) while isolating `20/101` remaining model-error misses and transparently documenting higher reduced-node false alarms (`111.60 FA/hr`). FoG-Trust is strictly an offline retrospective research system rather than a clinical device.

---

## 2. Standard 5-Part Inquiry Structure (For Use After Phase 8 Verification)

1. **Subject Line:** `Prospective M.S. Applicant — Wearable Sensor Reliability / FoG-Trust Research Alignment` *(tailor last phrase to professor's verified topic).*
2. **Opening & Phase-8-Verified Hook (`2–3` sentences):** State academic background, target degree (`M.S.`), and cite **only** a verified paper/topic genuinely read from the professor's official lab page in Phase 8.
3. **Core FoG-Trust Summary:** Paste Section 1 verbatim (or lightly trimmed while keeping `FA/hr`, `v1.0.0`, and offline retrospective scope intact).
4. **Tailored Emphasis (`1` short paragraph from Section 3 below):** Explain the concrete methodological bridge without stretching alignment claims.
5. **Respectful Availability Question & Links:** Ask **whether the professor anticipates considering new M.S. applicants** for the upcoming intake, and attach/link the audited `1`-page [supervisor_one_pager.md](supervisor_one_pager.md) (`docs/pdf/supervisor_one_pager.pdf`), research report, and `v1.0.0` GitHub repository.

---

## 3. Tailored Emphasis Paragraphs (Highest-Fit Priorities `1–8` from [university_alignment.md](university_alignment.md))

### Priority 1 — Chosun University (Prof. Lismer Andres Caceres-Najarro)
- **Shared ground:** Multi-position wearable/smartphone gait analysis, sensor-placement effects, and compact low-latency inference (`ki-it.com` aidx `47732`, `49816`).
- **Tailored framing:** Emphasize the **sensor-position ablation** across `All 4 IMUs` vs. `Dual-Ankle` vs. `Single-Ankle / Back / Wrist` (`ankleR_only D` pooled `F1 = 0.7597` vs. `4-IMU D` `0.7074`, non-significant participant-level difference $p = 0.3942$ alongside higher false alerts `105.04` vs. `63.68 FA/hr`, $p = 0.0176$), hierarchical fallback when wearable nodes fail, and honest single-window CPU profiling (`1.889 ms` / `0.29 MB` `HistGB` model inference vs. `13.74 ms` 4-IMU end-to-end latency, explicitly documenting why `24`-channel feature extraction prevents `<10 ms` 4-IMU E2E execution). Frame Parkinson's FoG as a neurological gait-reliability case study adjacent to fall/gait analysis.
- **Phase 8 check before sending:** Verify latest `2025–2026` publications, lab openings, and whether co-listed faculty (`Prof. SeongKi Kim`) should be approached separately or omitted.

### Priority 2 — Gyeongkuk National University / GKNU (Prof. Hansung Lee)
- **Shared ground:** Physiological biosignal ML (`ECG/PPG`, `EEG`) and missing-data imputation workflows.
- **Tailored framing:** Highlight the quantitative contrast between recoverable short gaps (`<= 100 ms` linear interpolation) and prolonged multi-second IMU macro-outages (`10.52–77.62 s` in `FoG-STAR`) where blind imputation produces confident miscalibration (`ECE = 0.1120` under Empirical Replay `Strategy B`), showing why **selective abstention plus hierarchical subset routing** prevents silent extrapolation across missing biosignal channels (`0/101` sensor-loss misses).
- **Phase 8 check before sending (`CE-36` `UNVERIFIED`):** Confirm **Dept. of Computer Education** international M.S. admission eligibility, language requirements, active AnB Lab openings, and exact `2021–2026` DOIs before contacting.

### Priority 3 — Inje University (Prof. Hee-Cheol Kim)
- **Shared ground:** Wearable accelerometer FoG monitoring (`2018` *Sensors* `10.3390/s18103287`; `2020` *J. Healthcare Eng.* `PMID 32148741`) and digital healthcare AI.
- **Tailored framing:** Respectfully acknowledge his `2018–2020` wearable accelerometer FoG research directly, and position `FoG-Trust` around **failure-tolerant deployment and causal event evaluation**—enforcing strictly positive onset lag (`window_end_ms - gt_start_ms > 0 ms`, median `383.3–1083.3 ms`), retaining bounded `UNCERTAIN_GAP`s instead of splitting episodes across sensor blackouts, and separating episodes *missed due to model error* (`20/101` on `Hier C+D`, concentrated in *Shuffling* `53.3%–66.7%` recall) from *sensor loss* (`0/101`).
- **Phase 8 check before sending:** Verify current Smart Computing Lab research topics (`2022–2026`, including medical imaging balance), active M.S. intake, and co-listed `Prof. Armand Poupi`'s publication record.

### Priority 4 — Kyungpook National University / KNU (Prof. Young-Woo Kwon / Prof. Hyeyoung Park)
- **Shared ground:** Fault-tolerant edge/IoT software under interruption (`Kwon`) and multimodal physiological signal fusion under degradation (`Park`, `2026`).
- **Tailored framing:** Focus on **graceful degradation across `4` distributed IMU sensors**: characterizing correlated `ankleL–back` BLE link drops ($\phi = 0.480$) vs. independent `wrist` drops ($\phi = -0.041$), training independent per-subset specialists across `7` tiers (`all_4_imus` down to `wrist_only`) inside each LOSO fold, and quantifying the Risk–Coverage (`AURC`) and `FA/hr` trade-offs when operating on degraded sensor subsets.
- **Phase 8 check before sending:** Inspect both `research.knu.ac.kr` profiles to choose the stronger primary recipient (`Park` vs. `Kwon`) and verify recent papers/openings rather than emailing both identically.

### Priority 5 — KOREATECH (Prof. Seungwoo Kang)
- **Shared ground:** Wearable healthcare IoT architectures, continuous mobile sensing, and edge reliability (`Earable-IoT`, MISL).
- **Tailored framing:** Emphasize **multi-node WBAN packet-drop physics** (`0.0% <= 100 ms` vs. `177` macro-outages `10.52–77.62 s` and `1.006%` simultaneous `3`-node failure in released `FoG-STAR`), `7`-tier subset routing when body-worn links drop offline, and compact model footprints (`0.29 MB` `HistGB` vs. `43.68 MB` `7`-tier `Hier RF`), while candidly noting offline retrospective evaluation (`1.523` lab hours) vs. live hardware trials.
- **Phase 8 check before sending:** Verify recent `2023–2026` MISL wearable publications and graduate recruitment status.

### Priority 6 — Keimyung University (Prof. Byoung Chul Ko)
- **Shared ground:** Interpretable decision bottlenecks (`KBS` `2026`, `S0950705126005472`) and multimodal sensor availability/fusion (`Sensors` `2026`, `10.3390/s26113541`).
- **Tailored framing:** Highlight `FoG-Trust`'s transparent, auditable **2D Trust Gate** (`ABSTAINED — SENSOR DROPOUT` driven by heuristic signal quality vs. `ABSTAINED — AMBIGUOUS MOTION` driven by inner-OOF Platt-calibrated probability margin) and explicit Risk–Coverage evaluation (`AURC` paired with discrete operational coverage), plus transparent discussion of when blending quality with confidence helps specificity vs. slightly dilutes continuous rank order (`0.0903` vs. `0.0852`).
- **Phase 8 check before sending:** Confirm English-track M.S. supervision availability and inspect recent `2026` full texts if accessible.

### Priority 7 — Sun Moon University (Prof. Sungchul Lee)
- **Shared ground:** `6`-axis smartphone/wearable inertial gait-signal classification (`2026` *J. Computer Science*, `jcssp.2026.2130.2138`).
- **Tailored framing:** Emphasize shared multi-axis acc+gyro feature engineering (temporal summaries + `3–8 Hz / 0.5–3 Hz` spectral ratios), strict participant-independent `22`-fold LOSO hygiene (`SimpleImputer`, scalers, calibrators, and thresholds fit strictly on training subjects), and how structural signal-quality checks (`minimum_usable_channels = 6`) prevent corrupt windows from polluting gait predictions. Frame PD FoG reliability as an analogous wearable gait domain distinct from his anxiety gait task.
- **Phase 8 check before sending:** Verify `Prof. Sungchul Lee` / `Prof. SeungJae Lee` lab profiles and `2025` publication DOIs before deciding on recipient.

### Priority 8 — Pukyong National University / PKNU (Prof. Ji Hye Won)
- **Shared ground:** Parkinson's disease clinical research collaborations, DL missing-data imputation, and interpretable healthcare AI (`2026`, MAI Lab).
- **Tailored framing:** State explicitly at the outset that `FoG-Trust` models **wearable `60 Hz` IMU kinematics** rather than MRI neuroimaging or clinical tabular cohorts, while highlighting shared methodological principles: honest small-cohort non-parametric analysis (`N = 22`, `n = 16` FoG-positive), explicit reporting of severity confounding in exploratory Spearman correlations (`UPDRS-III`, `H&Y`), and missingness-aware selective prediction (`0/101` sensor-loss misses).
- **Phase 8 check before sending:** Verify official MAI Lab publications (`2024–2026`) and active M.S. intake.

> *(Note: Priorities `9` Yeungnam University and `10` Wonkwang University in [university_alignment.md](university_alignment.md) show weak/adjacent alignment with wearable IMU reliability and are therefore omitted from tailored primary outreach unless explicitly pursued as secondary options after Phase 8 review.)*

---

## 4. Audited Attachment Package Checklist (Post-Phase-8 Only)

- **1-Page Summary:** [supervisor_one_pager.md](supervisor_one_pager.md) / `docs/pdf/supervisor_one_pager.pdf` (strictly `1` printed page).
- **Full Technical Report:** [research_report_draft.md](research_report_draft.md) / `docs/pdf/research_report_v1.pdf` (`v1.0.0` audited tables, Figures `1–4`, verified references `[1]–[9]`).
- **Code & Interactive Demo:** GitHub Release `v1.0.0` (`https://github.com/Tannumanu/fog-trust/releases/tag/v1.0.0`) + [DEMO_GUIDE.md](DEMO_GUIDE.md).
