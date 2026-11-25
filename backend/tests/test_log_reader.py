"""Tests for streaming HDFS log reader and block-id extraction."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from backend.ingestion.log_reader import (
    LogRecord,
    extract_block_ids,
    iter_records,
    parse_line,
)

L1 = (
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block "
    "blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
)
L2 = (
    "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: "
    "/mnt/hadoop/mapred/system/job_200811092030_0001/job.jar. blk_-1608999687919862906"
)
L_DEL = (
    "081109 204524 19 INFO dfs.FSDataset: Deleting block blk_-8213344449220111733 "
    "file /mnt/hadoop/dfs/data/current/subdir39/blk_-8213344449220111733"
)


def test_parse_line_fields():
    rec = parse_line(L1, 1)
    assert isinstance(rec, LogRecord)
    assert rec.line_no == 1
    assert rec.pid == 143
    assert rec.level == "INFO"
    assert rec.component == "dfs.DataNode$DataXceiver"
    assert rec.content.startswith("Receiving block blk_-1608999687919862906 src:")
    assert rec.block_ids == ("blk_-1608999687919862906",)


def test_timestamp_is_epoch_seconds_utc():
    rec = parse_line(L1, 1)
    # 2008-11-09 20:35:18 UTC
    assert rec.ts == 1226262918
    assert parse_line(L2, 2).ts == rec.ts


def test_timestamp_orders_correctly():
    a = parse_line("081109 235959 1 INFO dfs.X: a", 1)
    b = parse_line("081110 000000 1 INFO dfs.X: b", 2)
    assert b.ts - a.ts == 1


def test_parse_line_malformed_returns_none():
    assert parse_line("", 1) is None
    assert parse_line("not a log line", 2) is None
    assert parse_line("081109 203518 INFO dfs.X: missing pid", 3) is None


def test_parse_line_strips_cr():
    rec = parse_line(L1 + "\r", 1)
    assert rec is not None
    assert not rec.content.endswith("\r")


def test_extract_block_ids_single_and_negative_and_positive():
    assert extract_block_ids("x blk_-12 y") == ("blk_-12",)
    assert extract_block_ids("x blk_34 y") == ("blk_34",)


def test_extract_block_ids_dedup_preserves_order():
    assert extract_block_ids(L_DEL) == ("blk_-8213344449220111733",)
    assert extract_block_ids("blk_2 then blk_1 then blk_2") == ("blk_2", "blk_1")


def test_extract_block_ids_none():
    assert extract_block_ids("no block here") == ()


def test_multi_distinct_block_line_keeps_all():
    rec = parse_line("081109 203518 1 INFO dfs.X: replicate blk_1 to blk_2", 1)
    assert rec.block_ids == ("blk_1", "blk_2")


def test_iter_records_is_lazy_generator(tmp_path: Path):
    p = tmp_path / "a.log"
    p.write_bytes(b"")
    assert inspect.isgenerator(iter_records(p))


def test_iter_records_yields_every_line_once_with_1based_numbers(tmp_path: Path):
    p = tmp_path / "a.log"
    p.write_bytes((L1 + "\r\n" + L2 + "\r\n" + L_DEL + "\r\n").encode())
    recs = list(iter_records(p))
    assert [r.line_no for r in recs] == [1, 2, 3]
    assert all("\r" not in r.content for r in recs)


def test_iter_records_counts_malformed_and_keeps_line_numbers(tmp_path: Path):
    p = tmp_path / "a.log"
    p.write_bytes((L1 + "\r\ngarbage\r\n" + L2 + "\r\n").encode())
    stats = {}
    recs = list(iter_records(p, stats=stats))
    assert [r.line_no for r in recs] == [1, 3]
    assert stats == {"lines": 3, "parsed": 2, "malformed": 1}


def test_iter_records_handles_lf_and_missing_final_newline(tmp_path: Path):
    p = tmp_path / "a.log"
    p.write_bytes((L1 + "\n" + L2).encode())
    assert [r.line_no for r in iter_records(p)] == [1, 2]


def test_iter_records_tolerates_bad_utf8(tmp_path: Path):
    p = tmp_path / "a.log"
    p.write_bytes(L1.encode() + b" \xff\xfe\n")
    assert len(list(iter_records(p))) == 1


REAL = Path(__file__).resolve().parents[2] / "datasets" / "raw" / "HDFS.log"


@pytest.mark.skipif(not REAL.exists(), reason="HDFS.log not downloaded")
def test_real_file_first_lines():
    it = iter_records(REAL)
    first = next(it)
    assert first.line_no == 1
    assert first.block_ids == ("blk_-1608999687919862906",)
    assert first.ts == 1226262918
