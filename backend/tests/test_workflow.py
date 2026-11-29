"""Tests for the desktop workflow: SQLite job store and frozen-parser ingestion."""

from __future__ import annotations

import pytest

from backend.api.jobstore import JobStore
from backend.ingestion.inference import ingest_file

SYNTH_LOG = (
    "081109 203615 148 INFO dfs.DataNode: Receiving block blk_-1111 src: /10.0.0.1:5000 dest: /10.0.0.2:5010\n"
    "081109 203616 149 INFO dfs.PacketResponder: PacketResponder for block blk_-1111 terminating\n"
    "081109 203617 150 INFO dfs.DataNode: Receiving block blk_2222 src: /10.0.0.3:5000 dest: /10.0.0.4:5010\n"
    "081109 203618 151 WARN dfs.DataNode: zzz unknown gibberish for block blk_2222\n"
)


class FakeParser:
    def match(self, masked: str):
        if "Receiving" in masked:
            return 2
        if "terminating" in masked:
            return 4
        return None  # -> UNK


def test_ingest_groups_blocks_and_maps_unk(tmp_path):
    p = tmp_path / "sample.log"
    p.write_text(SYNTH_LOG)
    blocks = ingest_file(p, FakeParser(), vocab_map={2: 2, 4: 4}, unk_id=1)
    assert set(blocks) == {"blk_-1111", "blk_2222"}
    assert blocks["blk_-1111"]["event_ids"] == [2, 4]
    assert blocks["blk_-1111"]["token_ids"] == [2, 4]
    assert blocks["blk_2222"]["event_ids"] == [2, 1]  # 2nd line unknown -> UNK
    assert blocks["blk_2222"]["token_ids"] == [2, 1]


def test_jobstore_roundtrip(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    blocks = {
        "blk_1": {"token_ids": [2, 3, 4], "event_ids": [2, 3, 4]},
        "blk_2": {"token_ids": [2, 1], "event_ids": [2, 1]},
    }
    job = store.create_job("sample.log", blocks)
    assert job["n_blocks"] == 2 and job["n_lines"] == 5
    assert store.get_job(job["job_id"])["source"] == "sample.log"
    assert len(store.iter_blocks(job["job_id"])) == 2
    assert store.get_block(job["job_id"], "blk_1")["token_ids"] == [2, 3, 4]


def test_jobstore_incidents(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    job = store.create_job("s", {"blk_1": {"token_ids": [2], "event_ids": [2]}})
    jid = job["job_id"]
    store.set_incidents(
        jid,
        threshold=3.0,
        incidents=[
            {"block_id": "blk_1", "score": 5.5, "n_events": 1, "per_event": [{"nll": 5.5}]},
        ],
    )
    assert store.get_job(jid)["analyzed"] == 1
    lst = store.list_incidents(jid)
    assert lst[0]["block_id"] == "blk_1" and lst[0]["score"] == 5.5
    assert store.get_incident(jid, "blk_1")["per_event"][0]["nll"] == 5.5


@pytest.mark.integration
def test_ingest_with_real_frozen_parser(tmp_path):
    from backend.ingestion.inference import load_frozen_parser, load_vocab

    parser = load_frozen_parser()
    vmap, unk = load_vocab()
    p = tmp_path / "s.log"
    p.write_text(SYNTH_LOG)
    blocks = ingest_file(p, parser, vmap, unk)
    assert set(blocks) == {"blk_-1111", "blk_2222"}
    # a 'Receiving block' line should map to a known (non-UNK) trained event
    assert any(t != unk for t in blocks["blk_-1111"]["token_ids"])
