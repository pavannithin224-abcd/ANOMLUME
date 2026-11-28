"""Tests for semantic vector search and hybrid (BM25 + vector) RRF fusion."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest

from backend.retrieval.hybrid import reciprocal_rank_fusion
from backend.retrieval.vector_search import VectorIndex


def test_rrf_basic_order():
    # chunk 'b' is high in both lists -> should win
    bm25 = ["a", "b", "c"]
    vec = ["b", "d", "a"]
    fused = reciprocal_rank_fusion({"bm25": bm25, "vec": vec}, k=60)
    assert fused[0][0] == "b"
    # every id present, scores descending
    ids = [i for i, _ in fused]
    assert set(ids) == {"a", "b", "c", "d"}
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_single_list_preserves_order():
    fused = reciprocal_rank_fusion({"only": ["x", "y", "z"]}, k=60)
    assert [i for i, _ in fused] == ["x", "y", "z"]


def test_rrf_empty():
    assert reciprocal_rank_fusion({"a": [], "b": []}, k=60) == []


def test_rrf_k_smoothing_monotonic():
    # a appears once at rank1, b appears twice at rank2,3 -> with small k, two mid hits beat one top
    fused = reciprocal_rank_fusion({"l1": ["a", "b"], "l2": ["c", "b"]}, k=1)
    assert fused[0][0] == "b"


def test_vector_index_add_and_search():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(5, 8)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    idx = VectorIndex(dim=8)
    idx.add([f"c{i}" for i in range(5)], vecs)
    hits = idx.search(vecs[2], k=3)
    assert hits[0][0] == "c2"  # closest to itself
    assert abs(hits[0][1] - 1.0) < 1e-4
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_vector_index_persist(tmp_path):
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(3, 8)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    idx = VectorIndex(dim=8)
    idx.add(["a", "b", "c"], vecs)
    idx.save(tmp_path / "v")
    idx2 = VectorIndex.load(tmp_path / "v")
    assert idx2.search(vecs[0], k=1)[0][0] == "a"


def test_vector_index_empty_search():
    assert VectorIndex(dim=8).search(np.zeros(8, "float32"), k=3) == []


@pytest.mark.integration
def test_real_embedder_semantic_match():
    # synonym query with no shared keywords should still retrieve the right chunk
    from backend.retrieval.embeddings import Embedder

    emb = Embedder()
    texts = [
        "The NameNode enters Safemode, a read-only maintenance state, on startup.",
        "A DataNode forwards packets down the write pipeline to the mirror node.",
    ]
    vecs = emb.encode(texts)
    idx = VectorIndex(dim=vecs.shape[1])
    idx.add(["safemode", "pipeline"], vecs)
    q = emb.encode(["cluster will not accept writes during maintenance mode"])[0]
    assert idx.search(q, k=1)[0][0] == "safemode"


class _FakeEmbedder:
    """Deterministic 3-dim embedder for wiring tests (no model download)."""

    _MAP: ClassVar[dict] = {
        "pipeline write": [1.0, 0.0, 0.0],
        "safemode": [0.0, 1.0, 0.0],
        "block missing": [0.0, 0.0, 1.0],
        "mirror node failed during write": [0.95, 0.1, 0.0],
    }

    def encode(self, texts):
        return np.array([self._MAP.get(t, [0.0, 0.0, 0.0]) for t in texts], dtype="float32")


def test_hybrid_retriever_fuses_bm25_and_vector(tmp_path):
    from backend.retrieval.chunking import Chunk
    from backend.retrieval.hybrid import HybridRetriever
    from backend.retrieval.store import RetrievalStore

    store = RetrievalStore(tmp_path / "r.sqlite")
    chunks = [
        Chunk("pipe", "d", "s", "pipeline", 0, 10, "write pipeline to mirror node packets"),
        Chunk("safe", "d", "s", "safemode", 10, 20, "safemode read only maintenance state"),
        Chunk("miss", "d", "s", "missing", 20, 30, "could not obtain block missing replica"),
    ]
    store.add(chunks)
    emb = _FakeEmbedder()
    vecs = emb.encode(["pipeline write", "safemode", "block missing"])
    vidx = VectorIndex(dim=3)
    vidx.add(["pipe", "safe", "miss"], vecs)
    hr = HybridRetriever(store, vidx, emb)
    # query matches 'pipe' both lexically (mirror/write) and semantically
    hits = hr.search("mirror node failed during write", k=3)
    assert hits[0].chunk_id == "pipe"
    assert all(h.score > 0 for h in hits)
