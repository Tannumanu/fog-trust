"""Tests for frozen v1.0 release manifest and reproducibility verification script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_pkg_module():
    spec = importlib.util.spec_from_file_location(
        "package_release_artifacts",
        Path("scripts/package_release_artifacts.py").resolve(),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v1_release_manifest_verifies_tracked_artifacts() -> None:
    mod = _load_pkg_module()
    res = mod.verify_reproducibility(root=Path("."), strict_full=False)
    assert res["lightweight_files_verified"] == 139
    assert res["checksum_mismatches"] == 0


def test_verify_reproducibility_detects_missing_and_tampered_files(tmp_path: Path) -> None:
    mod = _load_pkg_module()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/default.yaml").write_text(
        "dataset:\n  sensor_csv: data/raw/FoG-STAR/sensor_data.csv\n", encoding="utf-8"
    )
    (tmp_path / "results").mkdir()
    tracked = tmp_path / "results/data_audit.json"
    tracked.write_text('{"ok": true}', encoding="utf-8")

    manifest = {
        "files": {
            "results/data_audit.json": {
                "bytes": tracked.stat().st_size,
                "sha256": mod._sha256_file(tracked),
                "tier": "git_tracked_lightweight",
            },
            "results/runs/sample/window_predictions.csv": {
                "bytes": 10,
                "sha256": "0" * 64,
                "tier": "release_archive_heavy",
            },
        }
    }
    mpath = tmp_path / "results/v1_release_manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    # Passes when heavy file is absent and strict_full=False
    res = mod.verify_reproducibility(root=tmp_path, manifest_path=Path("results/v1_release_manifest.json"), strict_full=False)
    assert res["lightweight_files_verified"] == 1
    assert res["heavy_files_missing"] == 1

    # Fails cleanly when strict_full=True
    with pytest.raises(RuntimeError, match="Strict verification failed"):
        mod.verify_reproducibility(root=tmp_path, manifest_path=Path("results/v1_release_manifest.json"), strict_full=True)

    # Fails cleanly if tracked file is modified
    tracked.write_text('{"ok": false}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatches"):
        mod.verify_reproducibility(root=tmp_path, manifest_path=Path("results/v1_release_manifest.json"), strict_full=False)
