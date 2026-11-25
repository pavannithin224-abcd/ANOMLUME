"""Build events.parquet / templates.parquet / masked_map.parquet from HDFS.log.

Usage: PYTHONPATH=. uv run python scripts/build_events.py [--limit N] [--config configs/stage1.yaml]
Reads paths and Drain settings from the config; nothing is written outside ``paths.*``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from backend.ingestion.pipeline import build_events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N lines (smoke test)")
    ap.add_argument("--out-dir", default=None, help="override output dir (e.g. for smoke tests)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    paths = cfg["paths"]
    if args.out_dir:
        d = Path(args.out_dir)
        events, templates, mmap = (
            d / "events.parquet",
            d / "templates.parquet",
            d / "masked_map.parquet",
        )
    else:
        events = Path(paths["events"])
        templates = Path(paths["templates"])
        mmap = Path(paths["interim"]) / "masked_map.parquet"

    stats = build_events(
        cfg["dataset"]["raw_log"],
        events,
        templates,
        mmap,
        sim_th=cfg["drain"]["sim_th"],
        limit=args.limit,
        progress_every=1_000_000,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
