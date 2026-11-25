"""Mine templates from the first N lines of HDFS.log (sample run; nothing is written to disk).

Usage: PYTHONPATH=. uv run python scripts/sample_templates.py --n 1000000
"""

from __future__ import annotations

import argparse
import itertools
import re
import time

from backend.ingestion.log_reader import iter_records
from backend.ingestion.parser import LogParser
from backend.ingestion.redaction import mask_content

LEAK = re.compile(r"blk_|\d+\.\d+\.\d+\.\d+|\d")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--path", default="datasets/raw/HDFS.log")
    ap.add_argument("--sim-th", type=float, default=None, help="default: LogParser's default")
    args = ap.parse_args()

    parser = LogParser() if args.sim_th is None else LogParser(sim_th=args.sim_th)
    leaks = 0
    t0 = time.perf_counter()
    for rec in itertools.islice(iter_records(args.path), args.n):
        masked = mask_content(rec.content)
        if LEAK.search(masked):
            leaks += 1
        parser.parse(masked)
    dt = time.perf_counter() - t0

    tpl = parser.templates()
    print(f"lines={parser.lines:,} elapsed={dt:.1f}s ({parser.lines / dt:,.0f} lines/s)")
    print(f"distinct masked strings reaching Drain3: {parser.drain_calls:,}")
    print(f"templates: {len(tpl)}   masked lines still containing digits/ips/blk: {leaks}")
    for t in tpl:
        print(f"E{t['event_id']:<3} {t['count']:>9,}  {t['template']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
