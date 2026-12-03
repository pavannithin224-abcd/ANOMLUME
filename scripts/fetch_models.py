#!/usr/bin/env python3
"""Fetch ANOMLUME models listed in models/MANIFEST.json, verifying SHA-256.

Usage:
    python scripts/fetch_models.py            # fetch every model with a url
    python scripts/fetch_models.py qwen2.5-1.5b-q4km   # fetch one by name

SHA-256 is authoritative: a download whose hash does not match the manifest is
rejected and deleted. Models already present with the correct hash are skipped.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(model: dict) -> None:
    name = model["name"]
    dest = ROOT / model["dest"]
    want = model["sha256"]

    if dest.exists() and sha256(dest) == want:
        print(f"[ok]   {name}: already present and verified")
        return

    url = model.get("url")
    if not url:
        print(f"[skip] {name}: no url in manifest (ship from release assets) -> {model['dest']}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get]  {name}: {url}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()

    got = sha256(tmp)
    if got != want:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"[FAIL] {name}: sha256 mismatch\n  want {want}\n  got  {got}\n"
            "  The hash is authoritative — fix the manifest url to the exact source."
        )
    tmp.replace(dest)
    print(f"[ok]   {name}: verified -> {model['dest']}")


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    for model in manifest["models"]:
        if wanted and model["name"] not in wanted:
            continue
        fetch(model)


if __name__ == "__main__":
    main()
