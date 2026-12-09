"""CLI script to execute the mandatory Step 1 FoG-STAR dataset & BLE audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from fogtrust.data.audit import run_dataset_audit, save_audit_outputs
from fogtrust.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FoG-STAR data quality and BLE gap audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = cfg["dataset"]
    rep = cfg["reporting"]

    audit = run_dataset_audit(
        sensor_csv_path=ds["sensor_csv"],
        clinical_csv_path=ds.get("clinical_csv"),
        expected_hz=float(ds["expected_sampling_hz"]),
    )
    save_audit_outputs(
        audit=audit,
        json_path=rep["audit_json"],
        markdown_path=rep["audit_markdown"],
    )
    print(f"[OK] Wrote {rep['audit_json']} and {rep['audit_markdown']}")
    print(
        f"Rows: {audit['schema']['row_count']:,} | Subjects: {audit['counts']['subjects']} | "
        f"FoG episodes: {audit['labels_and_episodes']['episodes']['total_episodes']} | "
        f"Gaps <=100ms: {audit['missingness']['overall_stream_gap_summary'].get('pct_gaps_le_100ms')}%"
    )


if __name__ == "__main__":
    main()
