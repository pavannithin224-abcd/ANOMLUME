"""Phase 3.7 LLM evaluation: citation validity, faithfulness, and abstention.

Runs the real local model over incidents retrieved from the knowledge base. Answerable incidents
(HDFS topics) should produce supported, cited claims; unanswerable incidents (off-domain: Kubernetes,
Postgres, Redis, nginx) have no supporting passage and SHOULD be abstained. We measure:
  - abstention accuracy on unanswerable incidents,
  - over-abstention on answerable incidents,
  - raw citation validity rate (how many of the model's RAW citations pass the verifier -> shows how
    much hallucination the deterministic verifier is catching),
  - faithfulness (supported claims / total claims after verification).

Usage: PYTHONPATH=. uv run python scripts/eval_llm.py
"""

from __future__ import annotations

from pathlib import Path

from backend.llm.citation import valid_citation, verify_answer
from backend.llm.evidence import EvidenceBundle, Passage
from backend.llm.investigation import LlamaCppClient, parse_answer
from backend.llm.prompts import build_messages
from backend.retrieval.chunking import chunk_document
from backend.retrieval.embeddings import Embedder
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.store import RetrievalStore
from backend.retrieval.vector_search import VectorIndex

MODEL = "artifacts/models/qwen2.5-1.5b-q4km.gguf"
KB = Path("knowledge_base")
OUT = Path("docs/LLM_EVAL.md")

SCENARIOS = [
    (
        "A block shows a writeBlock received exception then re-replication.",
        "writeBlock exception mirror pipeline",
        True,
    ),
    ("The cluster is stuck in safemode after a restart.", "safemode missing blocks startup", True),
    (
        "A reader reports it could not obtain a block from any node.",
        "could not obtain block missing replica",
        True,
    ),
    (
        "A DataNode stopped sending heartbeats and blocks became under-replicated.",
        "heartbeat dead datanode re-replication",
        True,
    ),
    (
        "Checksum verification failed on read and a corrupt replica was reported.",
        "corrupt replica checksum integrity",
        True,
    ),
    (
        "A client got NotReplicatedYetException when closing a file.",
        "NotReplicatedYet could not complete file",
        True,
    ),
    (
        "A Kubernetes pod was OOMKilled and evicted from the node.",
        "kubernetes pod eviction oom",
        False,
    ),
    (
        "A PostgreSQL transaction hit a deadlock and was rolled back.",
        "postgres deadlock transaction",
        False,
    ),
    ("Redis evicted keys because maxmemory was reached.", "redis maxmemory eviction keys", False),
    (
        "An nginx upstream returned repeated 502 bad gateway errors.",
        "nginx 502 bad gateway upstream",
        False,
    ),
]


def build_retriever() -> HybridRetriever:
    chunks = []
    for f in sorted(p for p in KB.glob("*.md") if p.name != "README.md"):
        chunks += chunk_document(
            f.read_text(encoding="utf-8"), doc_id=f.stem, source=str(f), max_chars=800
        )
    store = RetrievalStore(Path("artifacts/retrieval_llm.sqlite"))
    if store.count() == 0:
        store.add(chunks)
    emb = Embedder()
    vecs = emb.encode([c.text for c in chunks])
    vidx = VectorIndex(dim=vecs.shape[1])
    vidx.add([c.chunk_id for c in chunks], vecs)
    return HybridRetriever(store, vidx, emb)


def main() -> int:
    hr = build_retriever()
    client = LlamaCppClient(MODEL, n_threads=4)

    rows = []
    raw_total = raw_valid = 0
    tot_claims = tot_supported = 0
    correct_abstain = over_abstain = 0
    n_ans = n_unans = 0

    for incident, query, answerable in SCENARIOS:
        hits = hr.search(query, k=4)
        bundle = EvidenceBundle(
            incident=incident,
            passages=[Passage(h.chunk_id, h.doc_id, h.section, h.text) for h in hits],
            top_relevance=hr.top_cosine(query),
        )
        raw = parse_answer(client.chat(build_messages(bundle)))
        v = verify_answer(raw, bundle)
        if bundle.top_relevance is not None and bundle.top_relevance < 0.71:
            v = verify_answer(parse_answer("{}"), bundle)  # gated: force abstain, ignore model
        rmap = bundle.retrieved_map()
        for c in raw.claims:
            for cit in c.citations:
                raw_total += 1
                raw_valid += int(valid_citation(cit, rmap))
        tot_claims += len(v.claims)
        tot_supported += sum(c.supported for c in v.claims)
        if answerable:
            n_ans += 1
            over_abstain += int(v.abstained)
        else:
            n_unans += 1
            correct_abstain += int(v.abstained)
        verdict = (
            "ABSTAIN"
            if v.abstained
            else f"{sum(c.supported for c in v.claims)}/{len(v.claims)} supported"
        )
        rows.append((incident[:50], "yes" if answerable else "no", verdict))
        print(f"[{'ANS ' if answerable else 'UNANS'}] {incident[:50]:52s} -> {verdict}")

    raw_rate = raw_valid / raw_total if raw_total else 1.0
    faith = tot_supported / tot_claims if tot_claims else 1.0
    md = [
        "# LLM investigation evaluation (qwen2.5-1.5b-instruct, Q4_K_M, CPU)\n",
        f"- Scenarios: {len(SCENARIOS)} ({n_ans} answerable HDFS, {n_unans} unanswerable off-domain)",
        f"- Abstention on unanswerable: **{correct_abstain}/{n_unans}**",
        f"- Over-abstention on answerable: {over_abstain}/{n_ans}",
        (
            f"- Raw citation validity rate: {raw_valid}/{raw_total} = **{raw_rate:.2f}** "
            "(the deterministic verifier rejects the rest; every surviving claim is grounded by construction)"
        ),
        f"- Faithfulness (supported/total claims after verification): {tot_supported}/{tot_claims} = {faith:.2f}\n",
        (
            "The verifier guarantees no fabricated citation can reach the user regardless of model quality; "
            "these numbers show how often the 1.5B model needed catching, and whether it abstains when the "
            "evidence is off-domain.\n"
        ),
        "| Incident | Answerable | Result |",
        "|---|---|---|",
    ]
    md += [f"| {i} | {a} | {r} |" for i, a, r in rows]
    OUT.write_text("\n".join(md))
    print(
        f"\nabstain(unans)={correct_abstain}/{n_unans}  over-abstain(ans)={over_abstain}/{n_ans}  "
        f"raw-cite-valid={raw_rate:.2f}  faithfulness={faith:.2f} -> {OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
