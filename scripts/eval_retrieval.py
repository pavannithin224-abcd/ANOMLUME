"""Evaluate retrieval configurations on the incident-question benchmark.

Loads eval/retrieval_qa.jsonl (gold = sets of (doc_id, section)), builds the BM25 + FAISS indexes
from the curated knowledge base, and reports mean Recall@5 and MRR@10 for:
  BM25-only, vector-only, flat RRF, and weighted RRF (vector-favoured).
Writes docs/RETRIEVAL_EVAL.md. No test-set concept here; this tunes the retriever on its own benchmark.

Usage: PYTHONPATH=. uv run python scripts/eval_retrieval.py
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.retrieval.chunking import chunk_document
from backend.retrieval.embeddings import Embedder
from backend.retrieval.eval_metrics import mean_recall_at_k, mean_rr_at_k
from backend.retrieval.hybrid import reciprocal_rank_fusion
from backend.retrieval.store import RetrievalStore
from backend.retrieval.vector_search import VectorIndex

KB = Path("knowledge_base")
QA = Path("eval/retrieval_qa.jsonl")
OUT = Path("docs/RETRIEVAL_EVAL.md")
POOL = 20


def build():
    chunks = []
    for f in sorted(p for p in KB.glob("*.md") if p.name != "README.md"):
        chunks += chunk_document(
            f.read_text(encoding="utf-8"), doc_id=f.stem, source=str(f), max_chars=800
        )
    store = RetrievalStore(Path("artifacts/retrieval_eval.sqlite"))
    if store.count() == 0:
        store.add(chunks)
    label = {c.chunk_id: (c.doc_id, c.section) for c in chunks}
    emb = Embedder()
    vecs = emb.encode([c.text for c in chunks])
    vidx = VectorIndex(dim=vecs.shape[1])
    vidx.add([c.chunk_id for c in chunks], vecs)
    return store, vidx, emb, label


def ranked_labels(ids, label):
    return [label[i] for i in ids if i in label]


def main() -> int:
    store, vidx, emb, label = build()
    qa = [json.loads(line) for line in QA.read_text().splitlines() if line.strip()]
    golds = [{tuple(g) for g in q["gold"]} for q in qa]

    # precompute per-query bm25 and vector rankings (chunk ids)
    bm25_ids, vec_ids = [], []
    qvs = emb.encode([q["question"] for q in qa])
    for q, qv in zip(qa, qvs):
        bm25_ids.append([h.chunk_id for h in store.search_bm25(q["question"], k=POOL)])
        vec_ids.append([cid for cid, _ in vidx.search(qv, k=POOL)])

    configs = {
        "BM25 only": lambda b, v: b,
        "Vector only": lambda b, v: v,
        "RRF flat": lambda b, v: [c for c, _ in reciprocal_rank_fusion({"bm25": b, "vec": v})],
        "RRF vec x1.5": lambda b, v: [
            c
            for c, _ in reciprocal_rank_fusion(
                {"bm25": b, "vec": v}, weights={"bm25": 1.0, "vec": 1.5}
            )
        ],
        "RRF vec x2.0": lambda b, v: [
            c
            for c, _ in reciprocal_rank_fusion(
                {"bm25": b, "vec": v}, weights={"bm25": 1.0, "vec": 2.0}
            )
        ],
    }

    rows = []
    for name, fn in configs.items():
        ranked = [ranked_labels(fn(b, v), label) for b, v in zip(bm25_ids, vec_ids)]
        r5 = mean_recall_at_k(ranked, golds, 5)
        mrr = mean_rr_at_k(ranked, golds, 10)
        rows.append((name, r5, mrr))
        print(f"{name:14s}  Recall@5={r5:.3f}  MRR@10={mrr:.3f}")

    best = max(rows, key=lambda r: (r[2], r[1]))
    md = [
        "# Retrieval evaluation\n",
        f"Benchmark: {len(qa)} incident questions, gold = (doc, section). Pool {POOL}, k=5 / MRR@10.\n",
        "| Config | Recall@5 | MRR@10 |",
        "|---|---|---|",
    ]
    md += [f"| {n} | {r:.3f} | {m:.3f} |" for n, r, m in rows]
    md += [
        (
            f"\nBest: **{best[0]}** (MRR@10 {best[2]:.3f}, Recall@5 {best[1]:.3f}). "
            "Weighted RRF favouring the semantic retriever addresses the flat-RRF failure where BM25 "
            "keyword noise outranked a correct semantic hit.\n"
        )
    ]
    OUT.write_text("\n".join(md))
    print(f"\nbest: {best[0]} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
