"""Inference-time ingestion: parse an arbitrary HDFS log into block sequences using the FROZEN
training template state, so event ids match what the model was trained on.

Unknown messages (no matching trained template) map to UNK — the model then sees them as novel, which
is exactly how real anomalies containing unseen events are handled. No new templates are learned.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq

from backend.ingestion.log_reader import iter_records
from backend.ingestion.parser import LogParser
from backend.ingestion.redaction import mask_content

ROOT = Path(__file__).resolve().parents[2]
_RES = Path(os.environ["ANOMLUME_RESOURCES"]) if os.environ.get("ANOMLUME_RESOURCES") else ROOT
MASKED_MAP = _RES / "datasets/interim/masked_map.parquet"
VOCAB = _RES / "datasets/processed/vocab.json"


def load_frozen_parser(masked_map_path: str | Path = MASKED_MAP) -> LogParser:
    t = pq.read_table(masked_map_path).to_pylist()
    t.sort(key=lambda r: r["order"])  # replay in first-seen order for identical cluster ids
    rows = [(r["masked"], int(r["event_id"])) for r in t]
    return LogParser.from_masked_map(rows)


def load_vocab(vocab_path: str | Path = VOCAB) -> tuple[dict[int, int], int]:
    v = json.loads(Path(vocab_path).read_text())
    emap = {int(e["event_id"]): int(e["token_id"]) for e in v["events"]}
    return emap, int(v["unk_id"])


def ingest_file(
    path: str | Path,
    parser: LogParser,
    vocab_map: dict[int, int],
    unk_id: int,
    progress_cb: Callable[[int], None] | None = None,
) -> dict[str, dict]:
    """Return block_id -> {'token_ids': [...], 'event_ids': [...]} in line order.

    A line referencing several block ids contributes its event to each (matches training grouping).
    If ``progress_cb`` is given it is called with the running line count every ~20k records (and
    once at the end), so a caller can report ingest progress without blocking the parse.
    """
    blocks: dict[str, dict] = {}
    n = 0
    for rec in iter_records(str(path)):
        n += 1
        if progress_cb is not None and n % 20000 == 0:
            progress_cb(n)
        if not rec.block_ids:
            continue
        eid = parser.match(mask_content(rec.content))
        if eid is None:
            eid = unk_id
        tok = vocab_map.get(eid, unk_id)
        for bid in rec.block_ids:
            b = blocks.setdefault(bid, {"token_ids": [], "event_ids": []})
            b["token_ids"].append(tok)
            b["event_ids"].append(eid)
    if progress_cb is not None:
        progress_cb(n)
    return blocks
