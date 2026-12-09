# FoG-STAR Dataset & BLE Packet-Loss Audit Report

> **Research integrity note:** All numbers in this report were computed directly from the verified local `sensor_data.csv` and `clinical_data.csv` files prior to model training.

## 1. File Integrity & Schema Verification
- **Dataset:** FoG-STAR
- **Sensor CSV SHA-256:** `888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`
- **Total Rows × Columns:** `329,027` × `31`
- **Schema Valid:** `True`
- **Subjects:** `22` (`1`–`22`)
- **Contiguous Trials (`subjectID, sessionID, taskID`):** `106`
- **Approx. Total Duration at 60 Hz:** `1.523` hours

## 2. Timestamp Continuity Audit
- **Expected Interval (60 Hz):** `16.6667` ms
- **Detected Timestamp Unit:** `seconds` (scale to ms: `×1000.0`)
- **Observed Median Interval:** `16.6667` ms (est. `60.0` Hz)
- **Observed Interval Range:** min `16.6667` ms, p95 `16.6667` ms, max `16.6667` ms
- **Non-monotonic intervals (`dt < 0`):** `0`
- **Duplicate timestamps (`dt == 0`):** `0`
- **Large timestamp jumps (`dt > 25.0 ms`):** `0`

## 3. Sensor Node Missingness & Intra-Node Coupling

| Position | Any Channel Missing (%) | All 6 Channels Missing (%) | Acc Missing (%) | Gyro Missing (%) | Acc & Gyro Simultaneous (%) | Partial-Axis Rows |
|---|---:|---:|---:|---:|---:|---:|
| `ankleL` | 3.111% | 3.111% | 3.111% | 3.111% | 3.111% | 0 |
| `ankleR` | 3.578% | 2.884% | 3.578% | 3.578% | 3.578% | 2281 |
| `back` | 8.619% | 7.331% | 7.739% | 8.211% | 7.331% | 4238 |
| `wrist` | 4.900% | 3.103% | 3.485% | 4.900% | 3.485% | 5911 |

### Simultaneous Missing Nodes Distribution

| Missing Nodes Count | Samples | Percentage |
|---|---:|---:|
| `0_nodes_missing` | 278,834 | 84.745% |
| `1_nodes_missing` | 37,209 | 11.309% |
| `2_nodes_missing` | 9,674 | 2.940% |
| `3_nodes_missing` | 3,310 | 1.006% |
| `4_nodes_missing` | 0 | 0.000% |

### Cross-Node Failure Correlation (Phi Coefficient)

| Node | `ankleL` | `ankleR` | `back` | `wrist` |
|---|---:|---:|---:|---:|
| `ankleL` | 1.000 | 0.278 | 0.480 | -0.041 |
| `ankleR` | 0.278 | 1.000 | 0.206 | -0.044 |
| `back` | 0.480 | 0.206 | 1.000 | 0.089 |
| `wrist` | -0.041 | -0.044 | 0.089 | 1.000 |

## 4. BLE Gap Duration Distribution (All 24 Sensor Channels)
- **Total NaN burst runs (across 24 channels):** `177` (`135` full-trial, `42` partial-trial)
- **Gaps ≤ 100 ms:** `0.0%`
- **Duration Percentiles (ms):** min `10516.67`, p50 `31833.33`, p75 `41083.33`, p90 `57300.0`, p95 `65733.33`, p99 `72616.67`, max `77616.67`
- **Buckets:** ≤50 ms (`0`), 50–100 ms (`0`), 100–250 ms (`0`), 250–500 ms (`0`), 500–1000 ms (`0`), >1000 ms (`177`)
- **Missingness during FoG vs. non-FoG (any channel missing):** `17.694%` vs. `14.6623%`

## 5. FoG Labels, Episodes, and Severity Breakdown
- **FoG-positive samples:** `64,327` (`19.5507%`)
- **Non-FoG samples:** `264,700`
- **Total contiguous FoG episodes:** `101` across `16` subjects
- **Episode duration (s):** min `0.6`, median `5.3`, mean `10.61`, p95 `40.2`, max `108.68`
- **Episodes by dominant severity:** `{'Akinesia': 36, 'Trembling': 35, 'Shuffling': 30}`
- **Sample severity during FoG (`fog==1`):** `{'Akinesia': 44355, 'Trembling': 13976, 'Shuffling': 5996}`

## 6. Per-Subject Summary (LOSO Fold Readiness)

| Subject | Samples | Duration (min) | FoG Samples (%) | FoG Episodes | Missing % (`ankleL` / `ankleR` / `back` / `wrist`) |
|---:|---:|---:|---:|---:|---|
| 1 | 21,489 | 6.0 | 10,583 (49.25%) | 5 | 0.0% / 0.0% / 0.0% / 0.0% |
| 2 | 34,215 | 9.5 | 18,129 (52.99%) | 13 | 0.0% / 0.0% / 0.0% / 0.0% |
| 3 | 20,270 | 5.6 | 5,226 (25.78%) | 7 | 0.0% / 0.0% / 0.0% / 0.0% |
| 4 | 19,370 | 5.4 | 642 (3.31%) | 2 | 0.0% / 0.0% / 16.4% / 16.4% |
| 5 | 9,445 | 2.6 | 354 (3.75%) | 1 | 17.6% / 0.0% / 0.0% / 0.0% |
| 6 | 8,703 | 2.4 | 0 (0.00%) | 0 | 0.0% / 7.2% / 0.0% / 0.0% |
| 7 | 18,734 | 5.2 | 0 (0.00%) | 0 | 0.0% / 0.0% / 0.0% / 29.6% |
| 8 | 7,442 | 2.1 | 0 (0.00%) | 0 | 0.0% / 16.6% / 16.6% / 0.0% |
| 9 | 16,231 | 4.5 | 2,435 (15.00%) | 12 | 8.3% / 0.0% / 0.0% / 0.0% |
| 10 | 16,020 | 4.5 | 0 (0.00%) | 0 | 0.0% / 0.0% / 0.0% / 0.0% |
| 11 | 13,855 | 3.9 | 3,450 (24.90%) | 9 | 0.0% / 0.0% / 0.0% / 0.0% |
| 12 | 17,287 | 4.8 | 3,102 (17.94%) | 4 | 0.0% / 0.0% / 16.8% / 0.0% |
| 13 | 11,000 | 3.1 | 1,178 (10.71%) | 3 | 0.0% / 0.0% / 0.0% / 13.6% |
| 14 | 10,684 | 3.0 | 0 (0.00%) | 0 | 0.0% / 0.0% / 0.0% / 11.7% |
| 15 | 14,847 | 4.1 | 3,620 (24.38%) | 10 | 0.0% / 0.0% / 0.0% / 0.0% |
| 16 | 13,346 | 3.7 | 78 (0.58%) | 1 | 0.0% / 32.3% / 0.0% / 0.0% |
| 17 | 8,237 | 2.3 | 333 (4.04%) | 5 | 87.8% / 40.2% / 87.8% / 0.0% |
| 18 | 16,093 | 4.5 | 0 (0.00%) | 0 | 0.0% / 14.2% / 0.0% / 0.0% |
| 19 | 21,928 | 6.1 | 9,926 (45.27%) | 9 | 0.0% / 0.0% / 0.0% / 21.2% |
| 20 | 12,590 | 3.5 | 1,032 (8.20%) | 6 | 0.0% / 0.0% / 0.0% / 0.0% |
| 21 | 10,992 | 3.0 | 2,814 (25.60%) | 10 | 0.0% / 0.0% / 82.2% / 0.0% |
| 22 | 6,249 | 1.7 | 1,425 (22.80%) | 4 | 0.0% / 0.0% / 55.0% / 0.0% |
