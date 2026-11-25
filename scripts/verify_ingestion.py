"""Stream the full HDFS.log once and report ingestion statistics (no data is kept on disk).

Checks the reader against published LogHub counts and the label CSV.
Usage: uv run python scripts/verify_ingestion.py
"""

from __future__ import annotations

import csv
import resource
import time
from collections import Counter
from pathlib import Path

from backend.ingestion.log_reader import iter_records

RAW = Path("datasets/raw")


def main() -> int:
    stats: dict = {}
    seen: set[str] = set()
    n_blocks_per_line: Counter[int] = Counter()
    levels: Counter[str] = Counter()
    comps: Counter[str] = Counter()
    ts_min = ts_max = None
    monotonic_breaks = 0
    prev_ts = None
    t0 = time.perf_counter()
    for r in iter_records(RAW / "HDFS.log", stats=stats):
        n_blocks_per_line[len(r.block_ids)] += 1
        seen.update(r.block_ids)
        levels[r.level] += 1
        comps[r.component] += 1
        ts_min = r.ts if ts_min is None else min(ts_min, r.ts)
        ts_max = r.ts if ts_max is None else max(ts_max, r.ts)
        if prev_ts is not None and r.ts < prev_ts:
            monotonic_breaks += 1
        prev_ts = r.ts
    dt = time.perf_counter() - t0

    with (RAW / "anomaly_label.csv").open(newline="") as f:
        labelled = {row["BlockId"] for row in csv.DictReader(f)}

    print(f"stats            : {stats}")
    print(f"elapsed          : {dt:.1f}s ({stats['lines'] / dt:,.0f} lines/s)")
    print(f"peak RSS         : {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    print(f"distinct blocks  : {len(seen):,}")
    print(f"labelled blocks  : {len(labelled):,}")
    print(f"log - labels     : {len(seen - labelled):,}")
    print(f"labels - log     : {len(labelled - seen):,}")
    print(f"blocks per line  : {dict(sorted(n_blocks_per_line.items()))}")
    print(f"levels           : {dict(levels)}")
    print(f"components      : {len(comps)} -> {dict(comps.most_common())}")
    print(f"ts range         : {ts_min} .. {ts_max}")
    print(f"ts order breaks  : {monotonic_breaks:,} (lines whose ts < previous line's ts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
