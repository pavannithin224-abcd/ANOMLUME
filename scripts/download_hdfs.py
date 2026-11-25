"""Download and verify LogHub HDFS_v1 (Zenodo record 8196385).

Usage: uv run python scripts/download_hdfs.py [--dest datasets/raw]
Idempotent: skips download if a verified zip exists; resumes partial downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/8196385/files/HDFS_v1.zip/content"
ZIP_NAME = "HDFS_v1.zip"
EXPECTED_SIZE = 186_645_559
EXPECTED_MD5 = "76a24b4d9a6164d543fb275f89773260"
WANTED = ("HDFS.log", "anomaly_label.csv")


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected_size: int) -> None:
    """Download with HTTP Range resume."""
    have = dest.stat().st_size if dest.exists() else 0
    if have == expected_size:
        return
    if have > expected_size:
        dest.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"User-Agent": "anomlume-downloader/0.1"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if have and resp.status == 206 else "wb"
        done = have if mode == "ab" else 0
        with dest.open(mode) as out:
            while block := resp.read(1 << 20):
                out.write(block)
                done += len(block)
                print(f"\r{done / 1e6:7.1f} / {expected_size / 1e6:.1f} MB", end="", flush=True)
    print()


def extract(zip_path: Path, dest: Path) -> list[Path]:
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as z:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        for want in WANTED:
            if want not in names:
                raise FileNotFoundError(f"{want} not in archive; has {sorted(names)}")
            target = dest / want
            if not target.exists() or target.stat().st_size != z.getinfo(names[want]).file_size:
                with z.open(names[want]) as src, target.open("wb") as dst:
                    while block := src.read(1 << 20):
                        dst.write(block)
            out.append(target)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="datasets/raw")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / ZIP_NAME

    for attempt in range(1, 61):
        have = zpath.stat().st_size if zpath.exists() else 0
        if have == EXPECTED_SIZE:
            break
        try:
            fetch(URL, zpath, EXPECTED_SIZE)
        except (
            OSError,
            http.client.HTTPException,
        ) as exc:  # network drop: resume from the partial file
            print(f"\nattempt {attempt} interrupted: {exc!r}; resuming", file=sys.stderr)
    size = zpath.stat().st_size
    if size != EXPECTED_SIZE:
        print(f"SIZE MISMATCH: {size} != {EXPECTED_SIZE}", file=sys.stderr)
        return 1
    got = md5_of(zpath)
    if got != EXPECTED_MD5:
        print(f"MD5 MISMATCH: {got} != {EXPECTED_MD5}", file=sys.stderr)
        return 2
    print(f"md5 OK {got}")
    for p in extract(zpath, dest):
        print(f"extracted {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
