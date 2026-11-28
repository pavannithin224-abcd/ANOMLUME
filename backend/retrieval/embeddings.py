"""Optional sentence-embedding wrapper (bge-small-en-v1.5) for semantic retrieval.

Import-light: SentenceTransformer is imported lazily inside Embedder so the detector and BM25 keep
working when the RAG extras are not installed. Vectors are L2-normalized, so inner product == cosine.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # lazy, optional dependency

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim())

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.ascontiguousarray(vecs, dtype="float32")
