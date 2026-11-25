"""Stream a raw log into events.parquet (+ templates and a replayable masked map).

One pass, constant memory: lines are read lazily, masked, mined (Drain3, memoized) and written to
Parquet in row-group chunks. Outputs are written to ``*.tmp`` and renamed on success so an
interrupted run never leaves a half-written file under the final name.

A line mentioning several distinct blocks yields one row per block (never happens in HDFS v1).
Lines without a block id are counted (``no_block``) and excluded; unparseable lines are counted
(``malformed``).
"""

from __future__ import annotations

import itertools
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from backend.ingestion.log_reader import iter_records
from backend.ingestion.parser import LogParser
from backend.ingestion.redaction import mask_content

EVENTS_SCHEMA = pa.schema(
    [
        ("line_no", pa.int64()),
        ("ts", pa.int64()),
        ("block_id", pa.string()),
        ("event_id", pa.int32()),
    ]
)
TEMPLATES_SCHEMA = pa.schema(
    [("event_id", pa.int32()), ("template", pa.string()), ("count", pa.int64())]
)
MAP_SCHEMA = pa.schema([("order", pa.int32()), ("masked", pa.string()), ("event_id", pa.int32())])


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def build_events(
    raw_log: str | Path,
    out_events: str | Path,
    out_templates: str | Path,
    out_map: str | Path,
    *,
    sim_th: float | None = None,
    chunk_rows: int = 500_000,
    limit: int | None = None,
    progress_every: int = 0,
) -> dict:
    """Run the full pass and return statistics."""
    out_events, out_templates, out_map = Path(out_events), Path(out_templates), Path(out_map)
    for p in (out_events, out_templates, out_map):
        p.parent.mkdir(parents=True, exist_ok=True)

    parser = LogParser() if sim_th is None else LogParser(sim_th=sim_th)
    read_stats: dict = {}
    rows = no_block = 0
    cols: dict[str, list] = {"line_no": [], "ts": [], "block_id": [], "event_id": []}
    t0 = time.perf_counter()

    def flush(writer: pq.ParquetWriter) -> None:
        if cols["line_no"]:
            writer.write_table(pa.table(cols, schema=EVENTS_SCHEMA))
            for v in cols.values():
                v.clear()

    tmp_events = _tmp(out_events)
    records = iter_records(raw_log, stats=read_stats)
    if limit is not None:
        records = itertools.islice(records, limit)
    with pq.ParquetWriter(tmp_events, EVENTS_SCHEMA, compression="zstd") as writer:
        seen_lines = 0
        for rec in records:
            seen_lines = rec.line_no
            if not rec.block_ids:
                no_block += 1
                continue
            eid = parser.parse(mask_content(rec.content))
            for blk in rec.block_ids:
                cols["line_no"].append(rec.line_no)
                cols["ts"].append(rec.ts)
                cols["block_id"].append(blk)
                cols["event_id"].append(eid)
                rows += 1
            if len(cols["line_no"]) >= chunk_rows:
                flush(writer)
            if progress_every and rec.line_no % progress_every == 0:
                dt = time.perf_counter() - t0
                print(
                    f"[{dt:7.1f}s] line {rec.line_no:,} rows {rows:,} "
                    f"templates {len(parser.templates())} drain_calls {parser.drain_calls}",
                    file=sys.stderr,
                    flush=True,
                )
        flush(writer)

    templates = parser.templates()
    tmp_tpl, tmp_map = _tmp(out_templates), _tmp(out_map)
    pq.write_table(
        pa.table(
            {
                "event_id": [t["event_id"] for t in templates],
                "template": [t["template"] for t in templates],
                "count": [t["count"] for t in templates],
            },
            schema=TEMPLATES_SCHEMA,
        ),
        tmp_tpl,
    )
    mmap = parser.masked_map()
    pq.write_table(
        pa.table(
            {
                "order": list(range(len(mmap))),
                "masked": [m for m, _ in mmap],
                "event_id": [e for _, e in mmap],
            },
            schema=MAP_SCHEMA,
        ),
        tmp_map,
    )
    for tmp, final in ((tmp_events, out_events), (tmp_tpl, out_templates), (tmp_map, out_map)):
        os.replace(tmp, final)

    # read_stats is only final once the generator is exhausted; with ``limit`` it is not.
    lines = read_stats.get("lines", 0) if limit is None else seen_lines
    malformed = read_stats.get("malformed", 0) if limit is None else seen_lines - rows - no_block
    return {
        "lines": lines,
        "malformed": malformed,
        "no_block": no_block,
        "rows": rows,
        "templates": len(templates),
        "drain_calls": parser.drain_calls,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
