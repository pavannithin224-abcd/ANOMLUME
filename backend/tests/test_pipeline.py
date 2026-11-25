"""Tests for the events pipeline (log -> events.parquet + templates.parquet + masked map)."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from backend.ingestion.parser import LogParser
from backend.ingestion.pipeline import build_events

RECV = "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_{b} src: /10.0.0.{i}:5 dest: /10.0.0.{i}:6"
TERM = "081109 203519 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_{b} terminating"
DEL = "081109 203520 19 INFO dfs.FSDataset: Deleting block blk_{b} file /mnt/hadoop/dfs/data/current/subdir3/blk_{b}"
NOBLK = "081109 203521 19 INFO dfs.DataNode: heartbeat ok"


def make_log(path: Path, n: int = 6) -> None:
    lines = []
    for k in range(n):
        b = -(k + 1) if k % 2 else k + 1
        lines += [RECV.format(b=b, i=k), TERM.format(b=b), DEL.format(b=b)]
    lines.insert(2, NOBLK)
    lines.insert(5, "garbage line")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())


def run(tmp_path: Path, **kw):
    log = tmp_path / "x.log"
    make_log(log)
    out = {
        "out_events": tmp_path / "events.parquet",
        "out_templates": tmp_path / "templates.parquet",
        "out_map": tmp_path / "masked_map.parquet",
    }
    stats = build_events(log, **out, **kw)
    return stats, out


def test_events_rows_and_columns(tmp_path: Path):
    stats, out = run(tmp_path)
    t = pq.read_table(out["out_events"])
    assert t.column_names == ["line_no", "ts", "block_id", "event_id"]
    assert t.num_rows == 18  # 6 blocks x 3 lines; no-block and garbage lines excluded
    assert stats["rows"] == 18
    assert stats["no_block"] == 1
    assert stats["malformed"] == 1
    assert stats["lines"] == 20


def test_events_preserve_file_order_and_line_numbers(tmp_path: Path):
    _, out = run(tmp_path)
    ln = pq.read_table(out["out_events"]).column("line_no").to_pylist()
    assert ln == sorted(ln)
    assert 3 not in ln  # line 3 is the no-block line
    assert 6 not in ln  # line 6 is the garbage line


def test_event_ids_consistent_per_template(tmp_path: Path):
    _, out = run(tmp_path)
    rows = pq.read_table(out["out_events"]).to_pylist()
    first_block = rows[0]["block_id"]
    seq = [r["event_id"] for r in rows if r["block_id"] == first_block]
    assert seq == [2, 3, 4]  # RECV, TERM, DEL in first-seen order; reserved 0/1 untouched
    assert all(r["event_id"] >= 2 for r in rows)


def test_templates_counts_sum_to_rows(tmp_path: Path):
    stats, out = run(tmp_path)
    t = pq.read_table(out["out_templates"]).to_pylist()
    assert [r["event_id"] for r in t] == [2, 3, 4]
    assert sum(r["count"] for r in t) == stats["rows"] == 18
    assert stats["templates"] == 3


def test_chunking_does_not_change_output(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _, oa = run(a, chunk_rows=1_000_000)
    _, ob = run(b, chunk_rows=2)
    assert pq.read_table(oa["out_events"]).equals(pq.read_table(ob["out_events"]))


def test_masked_map_replays_to_identical_parser(tmp_path: Path):
    _, out = run(tmp_path)
    m = pq.read_table(out["out_map"]).to_pylist()
    assert [r["order"] for r in m] == list(range(len(m)))
    replay = LogParser.from_masked_map([(r["masked"], r["event_id"]) for r in m])
    t = pq.read_table(out["out_templates"]).to_pylist()
    assert [(x["event_id"], x["template"]) for x in t] == [
        (x["event_id"], x["template"]) for x in replay.templates()
    ]
    # exact-match lookup works for a known masked string
    assert replay.match(m[0]["masked"]) == m[0]["event_id"]


def test_no_sensitive_values_in_outputs(tmp_path: Path):
    _, out = run(tmp_path)
    blob = " ".join(r["masked"] for r in pq.read_table(out["out_map"]).to_pylist())
    blob += " ".join(r["template"] for r in pq.read_table(out["out_templates"]).to_pylist())
    assert "10.0.0." not in blob
    assert "blk_" not in blob
    assert "/mnt/hadoop" not in blob


def test_limit_and_atomic_outputs(tmp_path: Path):
    stats, _out = run(tmp_path, limit=5)
    assert stats["lines"] == 5
    assert not list(tmp_path.glob("*.tmp"))
