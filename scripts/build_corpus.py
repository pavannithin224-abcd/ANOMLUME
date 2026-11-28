"""Build the ANOMLUME retrieval index from the curated knowledge base.

Chunks every markdown file in knowledge_base/ (preserving source offsets) and indexes the chunks into
a SQLite FTS5 BM25 store. Rebuildable; the .sqlite is gitignored, the knowledge_base/ sources are not.
Semantic (FAISS) vectors are added later behind the embedding-model download gate.

Usage: PYTHONPATH=. uv run python scripts/build_corpus.py [--demo]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.retrieval.chunking import chunk_document
from backend.retrieval.store import RetrievalStore

KB = Path("knowledge_base")
INDEX = Path("artifacts/retrieval.sqlite")

DEMO_QUERIES = [
    "DataNode writeBlock received exception mirror pipeline lost",
    "block is under-replicated re-replication after DataNode died",
    "could not obtain block missing replica read failure",
    "cluster stuck in safemode missing blocks",
]


def build() -> RetrievalStore:
    if INDEX.exists():
        INDEX.unlink()
    store = RetrievalStore(INDEX)
    files = sorted(p for p in KB.glob("*.md") if p.name != "README.md")
    total = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        chunks = chunk_document(text, doc_id=f.stem, source=str(f), max_chars=800)
        store.add(chunks)
        total += len(chunks)
        print(f"  {f.name}: {len(chunks)} chunks")
    print(f"indexed {total} chunks from {len(files)} docs into {INDEX}")
    return store


def demo(store: RetrievalStore) -> None:
    for q in DEMO_QUERIES:
        hits = store.search_bm25(q, k=2)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  [{h.score:5.2f}] {h.doc_id} / {h.section}")
            print(f"        {h.text[:110].replace(chr(10), ' ')}...")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    store = build()
    if args.demo:
        demo(store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
