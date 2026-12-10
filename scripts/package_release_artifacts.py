"""Package and verify FoG-Trust frozen v1.0 release artifacts for reproducible GitHub clones."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

from fogtrust.utils.config import load_config

TOP_LEVEL_RESULT_FILES: tuple[str, ...] = (
    "results/data_audit.json",
    "results/exp_r3_event_activity_clinical_analysis.json",
    "results/exp_r3_fog_threshold_sensitivity.csv",
    "results/permutation_importance_all_4_imus.csv",
    "results/post_audit_all_metrics.csv",
)

FROZEN_V1_RUN_IDS: tuple[str, ...] = (
    "exp_r3_fog_thr_010_rf",
    "exp_r3_fog_thr_050_rf",
    "stage1_dummy_all_4_imus",
    "stage1_hist_gb_all_4_imus",
    "stage1_logistic_regression_all_4_imus",
    "stage1_random_forest_all_4_imus",
    "stage2_ablation_ankleL_rf",
    "stage2_ablation_ankleR_rf",
    "stage2_ablation_back_rf",
    "stage2_ablation_wrist_rf",
    "stage2_hierarchical_routing_rf",
    "stage2_hierarchical_synthetic_empirical_replay",
    "stage2_hierarchical_synthetic_markov_500ms",
    "stage2_ref_ankleL_gyro_rf",
    "stage2_synthetic_empirical_replay",
    "stage2_synthetic_markov_1000ms",
    "stage2_synthetic_markov_100ms",
    "stage2_synthetic_markov_250ms",
    "stage2_synthetic_markov_500ms",
)

REQUIRED_LIGHTWEIGHT_RUN_FILES: tuple[str, ...] = (
    "event_predictions.csv",
    "fold_metrics.csv",
    "fold_thresholds.csv",
    "gt_event_attribution.csv",
    "metrics_summary.csv",
    "research_report.html",
    "run_metadata.json",
)

OPTIONAL_RUN_FILES: tuple[str, ...] = ("permutation_importance.csv",)
HEAVY_RUN_FILE = "window_predictions.csv"
MANIFEST_PATH = Path("results/v1_release_manifest.json")
EXPECTED_DATASET_SHA256 = "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477"
EXPECTED_DATASET_MD5 = "952a37ab147da35e6d4e7a1e9bac44cb"


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def collect_frozen_file_paths(root: Path = Path(".")) -> list[Path]:
    """Return sorted relative Paths for all frozen top-level and 19-run artifacts."""
    paths: list[Path] = []
    for rel in TOP_LEVEL_RESULT_FILES:
        p = root / rel
        if p.exists():
            paths.append(Path(rel))
    for rid in FROZEN_V1_RUN_IDS:
        rdir = root / "results" / "runs" / rid
        if not rdir.is_dir():
            continue
        for fname in (*REQUIRED_LIGHTWEIGHT_RUN_FILES, *OPTIONAL_RUN_FILES, HEAVY_RUN_FILE):
            fpath = rdir / fname
            if fpath.exists():
                paths.append(Path("results") / "runs" / rid / fname)
    return sorted(paths, key=lambda x: x.as_posix())


def build_release_bundle(
    root: Path = Path("."),
    output_dir: Path = Path("dist"),
    archive_name: str = "fog-trust-v1.0-results-runs.zip",
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Build deterministic v1.0 release archive, SHA256SUMS.txt, and tracked JSON manifest."""
    audit_path = root / "results/data_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"Missing {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["dataset"]["sensor_csv_sha256"] != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Dataset SHA-256 mismatch in data_audit.json; refusing to package.")

    # Verify all 19 frozen runs and all required files (including window_predictions.csv) exist
    missing: list[str] = []
    for rel in TOP_LEVEL_RESULT_FILES:
        if not (root / rel).exists():
            missing.append(rel)
    for rid in FROZEN_V1_RUN_IDS:
        for fname in (*REQUIRED_LIGHTWEIGHT_RUN_FILES, HEAVY_RUN_FILE):
            rel = f"results/runs/{rid}/{fname}"
            if not (root / rel).exists():
                missing.append(rel)
    if missing:
        raise FileNotFoundError("Cannot package incomplete v1.0 results; missing:\n- " + "\n- ".join(missing))

    all_rel_paths = collect_frozen_file_paths(root)
    manifest_files: dict[str, dict[str, Any]] = {}
    for rel_p in all_rel_paths:
        abs_p = root / rel_p
        tier = "release_archive_heavy" if rel_p.name == HEAVY_RUN_FILE else "git_tracked_lightweight"
        manifest_files[rel_p.as_posix()] = {
            "bytes": int(abs_p.stat().st_size),
            "sha256": _sha256_file(abs_p),
            "tier": tier,
        }

    out_dir_abs = root / output_dir
    out_dir_abs.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir_abs / archive_name
    run_rel_paths = [p for p in all_rel_paths if p.as_posix().startswith("results/runs/")]
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_p in run_rel_paths:
            zf.write(root / rel_p, arcname=rel_p.as_posix())

    zip_sha256 = _sha256_file(zip_path)
    zip_bytes = int(zip_path.stat().st_size)

    manifest = {
        "release_version": "1.0.0",
        "baseline_git_reference": "540e5a4",
        "dataset_sensor_csv_sha256": EXPECTED_DATASET_SHA256,
        "dataset_sensor_csv_md5": EXPECTED_DATASET_MD5,
        "run_count": len(FROZEN_V1_RUN_IDS),
        "frozen_run_ids": list(FROZEN_V1_RUN_IDS),
        "archive": {
            "filename": archive_name,
            "bytes": zip_bytes,
            "sha256": zip_sha256,
            "packaged_file_count": len(run_rel_paths),
        },
        "files": manifest_files,
    }
    (root / manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sums_lines = [f"{zip_sha256}  {archive_name}"]
    for posix_rel, meta in sorted(manifest_files.items()):
        sums_lines.append(f"{meta['sha256']}  {posix_rel}")
    (out_dir_abs / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return manifest


def verify_reproducibility(
    root: Path = Path("."),
    manifest_path: Path = MANIFEST_PATH,
    strict_full: bool = False,
) -> dict[str, Any]:
    """Verify environment, tracked artifacts, optional release window predictions, and optional raw CSV."""
    cfg = load_config(root / "configs/default.yaml")
    mp = root / manifest_path
    if not mp.exists():
        raise FileNotFoundError(f"Missing release manifest at {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    lightweight_missing: list[str] = []
    heavy_missing: list[str] = []
    checksum_mismatches: list[str] = []

    for rel_posix, meta in manifest["files"].items():
        abs_p = root / rel_posix
        is_heavy = meta.get("tier") == "release_archive_heavy"
        if not abs_p.exists():
            (heavy_missing if is_heavy else lightweight_missing).append(rel_posix)
            continue
        actual_sha = _sha256_file(abs_p)
        if actual_sha != meta["sha256"]:
            checksum_mismatches.append(f"{rel_posix} (expected {meta['sha256'][:12]}..., got {actual_sha[:12]}...)")

    sensor_csv = root / str(cfg["dataset"]["sensor_csv"])
    dataset_status = "MISSING"
    if sensor_csv.exists():
        actual_md5 = _md5_file(sensor_csv)
        dataset_status = "VERIFIED" if actual_md5 == EXPECTED_DATASET_MD5 else f"MD5_MISMATCH ({actual_md5})"

    if lightweight_missing:
        raise RuntimeError("Missing lightweight Git-tracked result files:\n- " + "\n- ".join(lightweight_missing))
    if checksum_mismatches:
        raise RuntimeError("SHA-256 checksum mismatches detected:\n- " + "\n- ".join(checksum_mismatches))
    if strict_full and (heavy_missing or dataset_status != "VERIFIED"):
        raise RuntimeError(
            f"Strict verification failed: heavy_missing={len(heavy_missing)}, dataset_status={dataset_status}"
        )

    return {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "lightweight_files_verified": sum(1 for m in manifest["files"].values() if m["tier"] != "release_archive_heavy"),
        "heavy_files_present": sum(1 for m in manifest["files"].values() if m["tier"] == "release_archive_heavy") - len(heavy_missing),
        "heavy_files_missing": len(heavy_missing),
        "checksum_mismatches": len(checksum_mismatches),
        "dataset_status": dataset_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package or verify FoG-Trust v1.0 reproducibility artifacts.")
    parser.add_argument("--mode", choices=["verify", "package"], default="verify")
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--archive-name", default="fog-trust-v1.0-results-runs.zip")
    parser.add_argument("--strict-full", action="store_true", help="Fail if release archive or raw CSV is missing.")
    args = parser.parse_args()

    if args.mode == "package":
        m = build_release_bundle(output_dir=args.output_dir, archive_name=args.archive_name)
        arch = m["archive"]
        print(
            f"[OK] Packaged {arch['packaged_file_count']} run files into {args.output_dir / arch['filename']} "
            f"({arch['bytes'] / (1024 * 1024):.2f} MB compressed, sha256={arch['sha256'][:16]}...)"
        )
        print(f"[OK] Updated {MANIFEST_PATH} and wrote {args.output_dir / 'SHA256SUMS.txt'}")
    else:
        res = verify_reproducibility(strict_full=args.strict_full)
        print(
            f"[OK] Python {res['python_version']} | Lightweight Git artifacts verified: {res['lightweight_files_verified']} | "
            f"Release window_predictions.csv present: {res['heavy_files_present']}/{res['heavy_files_present'] + res['heavy_files_missing']} | "
            f"FoG-STAR CSV: {res['dataset_status']} | Checksum mismatches: {res['checksum_mismatches']}"
        )


if __name__ == "__main__":
    main()
