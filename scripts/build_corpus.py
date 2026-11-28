"""Build the ANOMLUME retrieval indexes from the curated knowledge base.

Chunks every markdown file in knowledge_base/ (preserving source offsets) and builds:
  1. a SQLite FTS5 BM25 store (artifacts/retrieval.sqlite), and
  2. a FAISS semantic index (artifacts/retrieval_vec.faiss + .ids.json) using bge-small-en-v1.5.
Both are rebuildable and gitignored; the knowledge_base/ sources are version-controlled.
The embedding step needs the RAG extras (sentence-transformers, faiss-cpu).

Usage: PYTHONPATH=. uv run python scripts/build_corpus.py [--demo] [--no-vectors]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.retrieval.chunking import Chunk, chunk_document
from backend.retrieval.store import RetrievalStore

KB = Path("knowledge_base")
INDEX = Path("artifacts/retrieval.sqlite")
VEC = Path("artifacts/retrieval_vec")

DEMO_QUERIES = [
    "DataNode writeBlock received exception mirror pipeline lost",
    "replica not created after a node went offline",          # semantic: no 're-replication' keyword
    "could not obtain block missing replica read failure",
    "cluster will not accept writes during maintenance",       # semantic: no 'safemode' keyword
]


def load_chunks() -> list[Chunk]:
    files = sorted(p for p in KB.glob("*.md") if p.name != "README.md")
    chunks: list[Chunk] = []
    for f in files:
        cs = chunk_document(
            f.read_text(encoding="utf-8"), doc_id=f.stem, source=str(f), max_chars=800
        )
        print(f"  {f.name}: {len(cs)} chunks")
        chunks.extend(cs)
    print(f"{len(chunks)} chunks from {len(files)} docs")
    return chunks


def build_bm25(chunks: list[Chunk]) -> RetrievalStore:
    if INDEX.exists():
        INDEX.unlink()
    store = RetrievalStore(INDEX)
    store.add(chunks)
    print(f"BM25 index -> {INDEX} ({store.count()} chunks)")
    return store


def build_vectors(chunks: list[Chunk]):
    from backend.retrieval.embeddings import Embedder
    from backend.retrieval.vector_search import VectorIndex

    emb = Embedder()
    vecs = emb.encode([c.text for c in chunks])
    vidx = VectorIndex(dim=vecs.shape[1])
    vidx.add([c.chunk_id for c in chunks], vecs)
    vidx.save(VEC)
    print(f"FAISS index -> {VEC}.faiss (dim {vecs.shape[1]}, {len(chunks)} vectors)")
    return emb, vidx


def demo(store, emb, vidx) -> None:
    from backend.retrieval.hybrid import HybridRetriever

    hr = HybridRetriever(store, vidx, emb)
    for q in DEMO_QUERIES:
        print(f"\nQ: {q}")
        for h in hr.search(q, k=2):
            print(f"  [rrf {h.score:.4f}] {h.doc_id} / {h.section}")
            print(f"        {h.text[:100].replace(chr(10), ' ')}...")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-vectors", action="store_true")
    args = ap.parse_args()
    chunks = load_chunks()
    store = build_bm25(chunks)
    if args.no_vectors:
        return 0
    emb, vidx = build_vectors(chunks)
    if args.demo:
        demo(store, emb, vidx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
