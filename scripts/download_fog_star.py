"""Download and verify the official FoG-STAR dataset from Zenodo (record 17838806)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import requests

ZENODO_FILES: dict[str, dict[str, object]] = {
    "README.txt": {
        "url": "https://zenodo.org/api/records/17838806/files/README.txt/content",
        "md5": "5b424641b0fcf2780037c0e9e838ae10",
        "size": 4734,
    },
    "clinical_data.csv": {
        "url": "https://zenodo.org/api/records/17838806/files/clinical_data.csv/content",
        "md5": "8b9a2339c8fcb8eaa470bcb1784d31c5",
        "size": 698,
    },
    "sensor_data.csv": {
        "url": "https://zenodo.org/api/records/17838806/files/sensor_data.csv/content",
        "md5": "952a37ab147da35e6d4e7a1e9bac44cb",
        "size": 119629580,
    },
}


def compute_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hexadecimal MD5 checksum for a file."""
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str, destination: Path, expected_md5: str, expected_size: int) -> None:
    """Stream a single Zenodo file to a temporary path and verify its MD5."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual_md5 = compute_md5(destination)
        if actual_md5 == expected_md5:
            print(f"[SKIP] {destination.name} already exists and MD5 matches ({actual_md5}).", flush=True)
            return
        print(f"[REDOWNLOAD] {destination.name} MD5 mismatch (got {actual_md5}).", flush=True)

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    tmp_path.unlink(missing_ok=True)
    print(f"[DOWNLOAD] Fetching {destination.name} ({expected_size:,} bytes) from {url} ...", flush=True)

    headers = {"User-Agent": "FoG-Trust/0.1 (Python requests; Academic Research)"}
    with requests.get(url, stream=True, timeout=(15, 60), headers=headers) as resp:
        resp.raise_for_status()
        downloaded = 0
        last_pct = -10
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if expected_size > 0:
                        pct = int(downloaded * 100 / expected_size)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            print(
                                f"  {destination.name}: {downloaded / (1024 * 1024):.1f} MB ({pct}%)",
                                flush=True,
                            )

    actual_md5 = compute_md5(tmp_path)
    if actual_md5 != expected_md5:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checksum mismatch for {destination.name}: expected {expected_md5}, got {actual_md5}"
        )
    tmp_path.replace(destination)
    print(f"[OK] Saved {destination} ({destination.stat().st_size:,} bytes, md5={actual_md5}).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FoG-STAR dataset from Zenodo.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw/FoG-STAR"),
        help="Target directory for downloaded dataset files.",
    )
    args = parser.parse_args()

    for filename, meta in ZENODO_FILES.items():
        download_file(
            url=str(meta["url"]),
            destination=args.dest / filename,
            expected_md5=str(meta["md5"]),
            expected_size=int(meta["size"]),
        )


if __name__ == "__main__":
    main()
