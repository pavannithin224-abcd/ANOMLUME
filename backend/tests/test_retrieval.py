"""Tests for document chunking and the SQLite FTS5 BM25 retrieval store."""

from __future__ import annotations

from pathlib import Path

from backend.retrieval.chunking import Chunk, chunk_document
from backend.retrieval.store import RetrievalStore

DOC = """# HDFS DataNode

The DataNode stores block replicas. When a write fails, the client retries on another node.

## Block replication

The NameNode schedules replication when a block is under-replicated. Common causes include a
DataNode going offline or network partitions. Check the NameNode log for 'addStoredBlock'.

## Exceptions

A 'writeBlock received exception' usually means the stream to the mirror DataNode was lost.
"""


def test_chunk_document_metadata_and_offsets():
    chunks = chunk_document(DOC, doc_id="hdfs-datanode", source="docs/hdfs.md", max_chars=200)
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.doc_id == "hdfs-datanode" for c in chunks)
    # offsets must point back into the original text exactly
    for c in chunks:
        assert DOC[c.start : c.end] == c.text
    # section headings captured
    assert any("Block replication" in c.section for c in chunks)
    assert len(chunks) >= 2


def test_chunk_respects_max_chars():
    chunks = chunk_document(DOC, doc_id="d", source="s", max_chars=120)
    assert all(len(c.text) <= 120 for c in chunks)


def test_chunk_ids_unique_and_stable():
    a = chunk_document(DOC, doc_id="d", source="s", max_chars=200)
    b = chunk_document(DOC, doc_id="d", source="s", max_chars=200)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)


def test_store_index_and_bm25_search(tmp_path: Path):
    store = RetrievalStore(tmp_path / "r.sqlite")
    chunks = chunk_document(DOC, doc_id="hdfs", source="s", max_chars=200)
    store.add(chunks)
    assert store.count() == len(chunks)
    hits = store.search_bm25("writeBlock exception mirror", k=3)
    assert hits and hits[0].chunk_id  # returns Chunk-like hits
    assert "exception" in hits[0].text.lower()
    # scores present and ordered (higher = better)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_store_search_returns_empty_on_no_match(tmp_path: Path):
    store = RetrievalStore(tmp_path / "r.sqlite")
    store.add(chunk_document(DOC, doc_id="hdfs", source="s"))
    assert store.search_bm25("zzzznotpresenttoken", k=5) == []


def test_store_get_chunk_by_id_round_trip(tmp_path: Path):
    store = RetrievalStore(tmp_path / "r.sqlite")
    chunks = chunk_document(DOC, doc_id="hdfs", source="s")
    store.add(chunks)
    got = store.get(chunks[0].chunk_id)
    assert got.text == chunks[0].text and got.doc_id == "hdfs"


def test_store_persists_across_instances(tmp_path: Path):
    p = tmp_path / "r.sqlite"
    RetrievalStore(p).add(chunk_document(DOC, doc_id="hdfs", source="s"))
    assert RetrievalStore(p).count() > 0
