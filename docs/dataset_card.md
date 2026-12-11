# Dataset Card — FoG-STAR (Zenodo Record 17838806)

## Attribution & License
- **Title:** FoG-STAR: Freezing of Gait Severity, Tasks, Activities, and Ratings
- **Zenodo DOI:** `10.5281/zenodo.17838806` (https://zenodo.org/records/17838806)
- **Associated Paper:** Borzì et al., *Scientific Data* 13(1), 305 (2026), DOI `10.1038/s41597-026-06645-1` (PMID `41588027`, PMCID `PMC12946194`)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Repository Policy:** Raw dataset files (`data/raw/FoG-STAR/`) are **not** committed to Git; users fetch verified files via `scripts/download_fog_star.py` or place official Zenodo CSVs locally.

## Files & Integrity (Verified Against Zenodo API)
- `sensor_data.csv` (119,629,580 bytes, MD5 `952a37ab147da35e6d4e7a1e9bac44cb`) — 31 columns, 60 Hz synchronized IMU streams and annotations.
- `clinical_data.csv` (698 bytes, MD5 `8b9a2339c8fcb8eaa470bcb1784d31c5`) — 10 demographic/clinical columns across 22 participants (`subjectID` 1–22; actual header uses `fes-i` and `pdq8` rather than `fes`/`pdq_8` shown in Zenodo's summary table, and contains `NaN` entries on selected clinical scores).
- `README.txt` (4,734 bytes, MD5 `5b424641b0fcf2780037c0e9e838ae10`).

## Schema Summary (`sensor_data.csv` — Audited Against Actual File)
- **Total Size:** `329,027` rows × `31` columns across `22` subjects and `106` contiguous `(subjectID, sessionID, taskID)` trials (~`1.523` hours at 60 Hz).
- **Timestamp:** `timestamp` (float64, **in seconds**, strictly uniform `dt = 1/60 s ≈ 16.6667 ms`, 0 non-monotonic steps, 0 duplicate timestamps). *Note: Zenodo README summary table erroneously labels `timestamp` as `ms`, whereas the actual CSV records seconds.*
- **24 Sensor Columns (`[position]_[sensor]_[axis]`):**
  - Positions: `ankleL`, `ankleR`, `back`, `wrist`
  - Modalities: `acc` (`g`), `gyro` (`°/s`)
  - Axes: `x`, `y`, `z`
- **Context & Labels:**
  - `activity` (`0`=unlabeled/transition [5,197 rows, 0 FoG], `1`=Walking, `2`=Sit, `3`=Stand, `4`=Sit-to-Stand, `5`=Stand-to-Sit, `6`=Turn Right, `7`=Turn Left)
  - `fog` (`0`=No FoG [264,700 rows], `1`=FoG [64,327 rows, `19.55%`])
  - `fog_severity` (`0`=None, `1`=Shuffling, `2`=Trembling, `3`=Akinesia)
  - `subjectID` (1–22; **16 subjects have FoG episodes [101 total: 36 Akinesia, 35 Trembling, 30 Shuffling]; 6 subjects [6, 7, 8, 10, 14, 18] have 0 FoG**), `sessionID`, `taskID` (1–7 mobility tasks)

## Missingness Representation (Empirical Audit Findings)
Missing values arising from BLE transmission losses are preserved as `NaN` in `sensor_data.csv` on the uniform 60 Hz grid:
- **Two Failure Regimes Identified:** All `177` contiguous multi-channel `NaN` runs in the released CSV are **prolonged macro-outages (`10.52 s – 77.62 s`; `135` full-trial and `42` partial-trial dropouts)** affecting `15.255%` of samples overall (`11.309%` 1 node down, `2.940%` 2 nodes down, `1.006%` 3 nodes down, **`0.000%` all 4 nodes down**). Zero `NaN` runs are $\le 100\text{ ms}$ in the released synchronized CSV; at the `2.0 s` sliding-window scale (`N = 10,599` test windows), `84.80%` (`8,988`) are strictly complete, `15.20%` (`1,611`) contain raw `NaN`s (`4.46%` mean window-level `raw_missing_fraction`), and `97.66%` (`10,351`) pass Strategy D's quality gate. Short-gap BLE bursts ($100\text{–}1000\text{ ms}$) are evaluated via controlled held-out stress testing, while natural `NaN` outages require sensor fallback and abstention.
- **Cross-Node Correlation:** `ankleL` and `back` exhibit substantial co-failure ($\phi = 0.480$; $P(\text{back missing} \mid \text{ankleL missing}) = 83.8\%$), whereas `wrist` fails almost independently ($\phi \approx -0.04$).
- Full reproducible details live in `results/data_audit.json` and `docs/data_audit_report.md`.

## Known Dataset Limitations
1. Small single-center OFF-medication cohort ($n = 22$ participants with Parkinson's disease; no healthy controls).
2. Collected in structured laboratory motor tasks rather than multi-day unsupervised home living.
3. Inter-subject imbalance in FoG episode count and severity presentation; some folds may have sparse positive episodes.
4. Cannot substitute for prospective clinical validation.
