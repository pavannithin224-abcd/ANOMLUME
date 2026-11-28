"""FAISS inner-product vector index over chunk embeddings (cosine on normalized vectors)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    def __init__(self, dim: int) -> None:
        import faiss  # lazy, optional dependency

        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._ids: list[str] = []

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        v = np.ascontiguousarray(vectors, dtype="float32")
        if v.shape[0] != len(ids):
            raise ValueError("ids and vectors length mismatch")
        self._index.add(v)
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if self._index.ntotal == 0:
            return []
        q = np.ascontiguousarray(query, dtype="float32").reshape(1, -1)
        k = min(k, self._index.ntotal)
        scores, idx = self._index.search(q, k)
        return [(self._ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]

    def save(self, prefix: str | Path) -> None:
        import faiss

        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(prefix.with_suffix(".faiss")))
        prefix.with_suffix(".ids.json").write_text(json.dumps({"dim": self.dim, "ids": self._ids}))

    @classmethod
    def load(cls, prefix: str | Path) -> VectorIndex:
        import faiss

        prefix = Path(prefix)
        meta = json.loads(prefix.with_suffix(".ids.json").read_text())
        obj = cls(dim=meta["dim"])
        obj._index = faiss.read_index(str(prefix.with_suffix(".faiss")))
        obj._ids = meta["ids"]
        return obj
