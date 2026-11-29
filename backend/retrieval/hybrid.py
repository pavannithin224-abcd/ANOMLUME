"""Hybrid retrieval: Reciprocal Rank Fusion of BM25 and semantic rankings.

RRF score for an item = sum over lists of 1/(k + rank), rank starting at 1. It needs no score
calibration between BM25 and cosine, which is exactly why it is robust for fusing heterogeneous
retrievers. ``k`` smooths the contribution of lower ranks (standard default 60).
"""

from __future__ import annotations

from dataclasses import replace

from backend.retrieval.store import Hit, RetrievalStore
from backend.retrieval.vector_search import VectorIndex


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]], k: int = 60, weights: dict[str, float] | None = None
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for name, ids in rankings.items():
        w = 1.0 if weights is None else float(weights.get(name, 1.0))
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    # stable: sort by score desc, then by first-seen order for ties
    order = {
        cid: i for i, cid in enumerate(dict.fromkeys(c for ids in rankings.values() for c in ids))
    }
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


class HybridRetriever:
    """Fuse BM25 (keyword) and FAISS (semantic) retrieval over a shared chunk store."""

    def __init__(
        self,
        store: RetrievalStore,
        vindex: VectorIndex,
        embedder,
        rrf_k: int = 60,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.store = store
        self.vindex = vindex
        self.embedder = embedder  # duck-typed: .encode(list[str]) -> np.ndarray
        self.rrf_k = rrf_k
        # tuned on eval/retrieval_qa.jsonl: vector-favoured RRF wins (R@5 0.989, MRR@10 0.927)
        self.weights = weights if weights is not None else {"bm25": 1.0, "vec": 2.0}

    def top_cosine(self, query: str) -> float:
        """Max semantic similarity of the query to any chunk — the relevance-gate signal."""
        qv = self.embedder.encode([query])[0]
        hits = self.vindex.search(qv, k=1)
        return hits[0][1] if hits else 0.0

    def search(self, query: str, k: int = 5, pool: int = 20) -> list[Hit]:
        bm25 = [h.chunk_id for h in self.store.search_bm25(query, k=pool)]
        qv = self.embedder.encode([query])[0]
        vec = [cid for cid, _ in self.vindex.search(qv, k=pool)]
        fused = reciprocal_rank_fusion(
            {"bm25": bm25, "vec": vec}, k=self.rrf_k, weights=self.weights
        )
        out: list[Hit] = []
        for cid, score in fused[:k]:
            h = self.store.get(cid)
            if h is not None:
                out.append(replace(h, score=score))
        return out
