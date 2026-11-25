"""Group per-line events into one ordered sequence per block and attach labels.

Done in DuckDB (disk-backed, memory-capped) - never an 11M-row DataFrame. Order within a block is
(ts, line_no); ties on the second-resolution timestamp are broken by file position, so the result
does not depend on the order rows were stored in.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb


def _q(path: str | Path) -> str:
    """SQL string literal for a path (DuckDB cannot bind parameters in CREATE VIEW / COPY)."""
    return "'" + str(path).replace("'", "''") + "'"


def build_block_sequences(
    events_path: str | Path,
    labels_path: str | Path,
    out_path: str | Path,
    *,
    memory_limit: str = "4GB",
) -> dict:
    """Write one row per block: block_id, label, n_events, t_start, t_end, event_ids, line_nos,
    timestamps, seq_hash. Raises ValueError if events and labels do not cover the same blocks."""
    events_path, labels_path, out_path = Path(events_path), Path(labels_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(
        f"CREATE VIEW labels AS SELECT BlockId, Label FROM read_csv({_q(labels_path)}, "
        "header=true, columns={'BlockId': 'VARCHAR', 'Label': 'VARCHAR'})"
    )
    con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet({_q(events_path)})")

    bad = con.execute(
        "SELECT DISTINCT Label FROM labels WHERE Label NOT IN ('Normal', 'Anomaly')"
    ).fetchall()
    if bad:
        raise ValueError(f"unexpected label values: {bad}")
    no_label = con.execute(
        "SELECT count(*) FROM (SELECT DISTINCT block_id FROM ev) e "
        "LEFT JOIN labels l ON e.block_id = l.BlockId WHERE l.BlockId IS NULL"
    ).fetchone()[0]
    if no_label:
        raise ValueError(f"{no_label} blocks in events have no label")
    no_events = con.execute(
        "SELECT count(*) FROM labels l LEFT JOIN (SELECT DISTINCT block_id FROM ev) e "
        "ON e.block_id = l.BlockId WHERE e.block_id IS NULL"
    ).fetchone()[0]
    if no_events:
        raise ValueError(f"{no_events} labelled blocks have no events")

    con.execute(
        f"""
        COPY (
          SELECT *, hash(event_ids) AS seq_hash FROM (
            SELECT e.block_id AS block_id,
                   (CASE l.Label WHEN 'Anomaly' THEN 1 ELSE 0 END)::TINYINT AS label,
                   count(*)::INTEGER AS n_events,
                   min(e.ts) AS t_start,
                   max(e.ts) AS t_end,
                   list(e.event_id ORDER BY e.ts, e.line_no) AS event_ids,
                   list(e.line_no ORDER BY e.ts, e.line_no) AS line_nos,
                   list(e.ts ORDER BY e.ts, e.line_no) AS timestamps
            FROM ev e JOIN labels l ON e.block_id = l.BlockId
            GROUP BY e.block_id, l.Label
          ) ORDER BY block_id
        ) TO {_q(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    blocks = con.execute("SELECT count(*) FROM read_parquet(?)", [str(tmp)]).fetchone()[0]
    con.close()
    os.replace(tmp, out_path)
    return {"blocks": blocks}
