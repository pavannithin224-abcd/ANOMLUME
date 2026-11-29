"""Measure max cosine similarity of answerable vs off-domain queries to the KB (relevance-gate threshold)."""

from __future__ import annotations

from pathlib import Path

from backend.retrieval.chunking import chunk_document
from backend.retrieval.embeddings import Embedder
from backend.retrieval.vector_search import VectorIndex

KB = Path("knowledge_base")
ANS = ["writeBlock exception mirror pipeline", "safemode missing blocks startup",
       "could not obtain block missing replica", "heartbeat dead datanode re-replication",
       "corrupt replica checksum integrity", "NotReplicatedYet could not complete file"]
OFF = ["kubernetes pod eviction oom", "postgres deadlock transaction",
       "redis maxmemory eviction keys", "nginx 502 bad gateway upstream"]

chunks = []
for f in sorted(p for p in KB.glob("*.md") if p.name != "README.md"):
    chunks += chunk_document(f.read_text(encoding="utf-8"), doc_id=f.stem, source=str(f), max_chars=800)
emb = Embedder()
vidx = VectorIndex(dim=emb.encode(["x"]).shape[1])
vidx.add([c.chunk_id for c in chunks], emb.encode([c.text for c in chunks]))

print("ANSWERABLE (max cosine):")
ans_scores = []
for q in ANS:
    s = vidx.search(emb.encode([q])[0], k=1)[0][1]
    ans_scores.append(s)
    print(f"  {s:.3f}  {q}")
print("OFF-DOMAIN (max cosine):")
off_scores = []
for q in OFF:
    s = vidx.search(emb.encode([q])[0], k=1)[0][1]
    off_scores.append(s)
    print(f"  {s:.3f}  {q}")
print(f"\nanswerable min={min(ans_scores):.3f}  off-domain max={max(off_scores):.3f}  "
      f"gap midpoint={ (min(ans_scores)+max(off_scores))/2:.3f}")
