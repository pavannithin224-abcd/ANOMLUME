"""Streaming reader for HDFS-format logs.

Line format: ``yyMMdd HHmmss <pid> <LEVEL> <component>: <content>``
Reads lazily (one line in memory), tolerates CRLF/LF, bad bytes, and malformed lines.
Timestamps are tz-naive in the source; we treat them as UTC epoch seconds, which is
sufficient for ordering and range display.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_LINE_RE = re.compile(
    r"^(?P<d>\d{6}) (?P<t>\d{6}) (?P<pid>\d+) (?P<level>[A-Z]+) (?P<comp>[^:\s]+): (?P<msg>.*)$"
)
_BLOCK_RE = re.compile(r"blk_-?\d+")

_ts_cache: dict[tuple[str, str], int] = {}


@dataclass(frozen=True, slots=True)
class LogRecord:
    line_no: int  # 1-based position in the source file
    ts: int  # epoch seconds (UTC)
    pid: int
    level: str
    component: str
    content: str
    block_ids: tuple[str, ...]  # distinct, in order of first appearance


def extract_block_ids(text: str) -> tuple[str, ...]:
    """Distinct HDFS block ids in ``text``, in order of first appearance."""
    return tuple(dict.fromkeys(_BLOCK_RE.findall(text)))


def _epoch(d: str, t: str) -> int:
    key = (d, t)
    v = _ts_cache.get(key)
    if v is None:
        dt = datetime(
            2000 + int(d[0:2]),
            int(d[2:4]),
            int(d[4:6]),
            int(t[0:2]),
            int(t[2:4]),
            int(t[4:6]),
            tzinfo=UTC,
        )
        v = int(dt.timestamp())
        if len(_ts_cache) < 500_000:
            _ts_cache[key] = v
    return v


def parse_line(line: str, line_no: int) -> LogRecord | None:
    """Parse one line; return None if it does not match the HDFS format."""
    m = _LINE_RE.match(line.rstrip("\r\n"))
    if m is None:
        return None
    try:
        ts = _epoch(m["d"], m["t"])
    except ValueError:  # impossible calendar values
        return None
    msg = m["msg"]
    return LogRecord(
        line_no=line_no,
        ts=ts,
        pid=int(m["pid"]),
        level=m["level"],
        component=m["comp"],
        content=msg,
        block_ids=extract_block_ids(msg),
    )


def iter_records(path: str | Path, stats: dict | None = None) -> Iterator[LogRecord]:
    """Lazily yield parsed records. Malformed lines are skipped but counted.

    If ``stats`` is given it is filled with ``lines``, ``parsed``, ``malformed``
    (final values are valid once the generator is exhausted).
    """
    lines = parsed = 0
    if stats is not None:
        stats.update(lines=0, parsed=0, malformed=0)
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for lines, raw in enumerate(f, start=1):
            rec = parse_line(raw, lines)
            if rec is not None:
                parsed += 1
                yield rec
            if stats is not None and lines % 100_000 == 0:
                stats.update(lines=lines, parsed=parsed, malformed=lines - parsed)
    if stats is not None:
        stats.update(lines=lines, parsed=parsed, malformed=lines - parsed)
