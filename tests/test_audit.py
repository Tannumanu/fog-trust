"""End-to-end unit test for dataset audit report generation on synthetic fixture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fogtrust.data.audit import format_audit_markdown, run_dataset_audit, save_audit_outputs
from fogtrust.data.schema import EXPECTED_ALL_SENSOR_CSV_COLUMNS


def test_run_dataset_audit_and_markdown_export(tmp_path: Path) -> None:
    n = 180  # 3 seconds at 60 Hz
    data = {col: np.sin(np.linspace(0, 6.0, n)) for col in EXPECTED_ALL_SENSOR_CSV_COLUMNS}
    data["timestamp"] = np.arange(n, dtype=float) * (1000.0 / 60.0)
    data["activity"] = np.ones(n, dtype=int)
    data["fog"] = np.zeros(n, dtype=int)
    data["fog"][60:120] = 1  # one 1.0s FoG episode
    data["fog_severity"] = np.zeros(n, dtype=int)
    data["fog_severity"][60:120] = 2  # Trembling
    data["subjectID"] = np.ones(n, dtype=int)
    data["sessionID"] = np.ones(n, dtype=int)
    data["taskID"] = np.ones(n, dtype=int)

    df = pd.DataFrame(data)
    # Inject a 3-sample (50 ms) BLE gap on ankleL
    for ax in ("x", "y", "z"):
        df.loc[70:72, f"ankleL_acc_{ax}"] = np.nan
        df.loc[70:72, f"ankleL_gyro_{ax}"] = np.nan

    sensor_csv = tmp_path / "sensor_data.csv"
    df.to_csv(sensor_csv, index=False)

    audit = run_dataset_audit(sensor_csv, expected_hz=60.0)
    assert audit["schema"]["is_valid"] is True
    assert audit["counts"]["subjects"] == 1
    assert audit["labels_and_episodes"]["episodes"]["total_episodes"] == 1
    assert audit["missingness"]["overall_stream_gap_summary"]["pct_gaps_le_100ms"] == 100.0

    md = format_audit_markdown(audit)
    assert "FoG-STAR Dataset & BLE Packet-Loss Audit Report" in md

    json_out = tmp_path / "data_audit.json"
    md_out = tmp_path / "data_audit.md"
    save_audit_outputs(audit, json_out, md_out)
    assert json_out.exists()
    assert md_out.exists()
