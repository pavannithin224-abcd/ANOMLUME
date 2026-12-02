"""Real service layer binding the API to the trained detector, retriever, and optional local LLM.

Everything is lazy-loaded so `GET /health` and process start stay cheap. The detector threshold is
calibrated once from validation-normal sequences at a fixed FPR (no test data). The LLM is optional:
when the GGUF is absent, /investigate still runs retrieval + the relevance gate and reports why it
could not produce an explanation.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "artifacts/runs/lstm_h64_l2_s42"
VOCAB = ROOT / "datasets/processed/vocab.json"
SEQS = ROOT / "datasets/processed/sequences.parquet"
KB = ROOT / "knowledge_base"
GGUF = ROOT / "artifacts/models/qwen2.5-1.5b-q4km.gguf"
FPR = 0.005
MIN_RELEVANCE = 0.71


class RealServices:
    def __init__(self, enable_llm: bool = True) -> None:
        self.enable_llm = enable_llm
        from backend.api.jobstore import JobStore

        self._store = JobStore(ROOT / "artifacts/jobs.sqlite")

    # ---- health (no heavy load) ----
    def health(self) -> dict:
        return {
            "status": "ok",
            "detector": (RUN_DIR / "model.pt").exists() and VOCAB.exists(),
            "retrieval": KB.exists(),
            "llm": self.enable_llm and GGUF.exists(),
        }

    # ---- lazy components ----
    @cached_property
    def _vocab_size(self) -> int:
        return int(json.loads(VOCAB.read_text())["size"])

    @cached_property
    def _model(self):
        import torch

        from backend.models.lstm import SeqLM

        ck = torch.load(RUN_DIR / "model.pt", weights_only=False)
        c = ck["config"]
        m = SeqLM(self._vocab_size, c["emb"], c["hidden"], c["layers"], c["dropout"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    @cached_property
    def _tau(self) -> float:
        from backend.evaluation.threshold import threshold_for_fpr
        from backend.models.detector import fast_block_scores

        t = pq.read_table(SEQS, columns=["label", "split", "token_ids"])
        split = np.array(t.column("split").to_pylist())
        label = t.column("label").to_numpy()
        tok = t.column("token_ids").to_pylist()
        vn = [tok[i] for i in np.flatnonzero((split == "val") & (label == 0))]
        scores = fast_block_scores(self._model, vn, self._vocab_size)["max"]
        tau, _ = threshold_for_fpr(scores, FPR)
        return float(tau)

    @cached_property
    def _retriever(self):
        from backend.retrieval.chunking import chunk_document
        from backend.retrieval.embeddings import Embedder
        from backend.retrieval.hybrid import HybridRetriever
        from backend.retrieval.store import RetrievalStore
        from backend.retrieval.vector_search import VectorIndex

        chunks = []
        for f in sorted(p for p in KB.glob("*.md") if p.name != "README.md"):
            chunks += chunk_document(
                f.read_text(encoding="utf-8"), doc_id=f.stem, source=str(f), max_chars=800
            )
        store = RetrievalStore(ROOT / "artifacts/retrieval_api.sqlite")
        if store.count() == 0:
            store.add(chunks)
        emb = Embedder()
        vidx = VectorIndex(dim=emb.encode(["x"]).shape[1])
        vidx.add([c.chunk_id for c in chunks], emb.encode([c.text for c in chunks]))
        return HybridRetriever(store, vidx, emb)

    @cached_property
    def _llm(self):
        if not (self.enable_llm and GGUF.exists()):
            return None
        from backend.llm.investigation import LlamaCppClient

        return LlamaCppClient(str(GGUF), n_threads=4)

    @cached_property
    def _parser(self):
        from backend.ingestion.inference import load_frozen_parser

        return load_frozen_parser()

    @cached_property
    def _vocab_map(self):
        from backend.ingestion.inference import load_vocab

        return load_vocab()  # (event_id->token_id, unk_id)

    # ---- endpoints ----
    def detect(self, event_ids: list[int], block_id: str | None = None) -> dict:
        from backend.models.detector import sequence_scores

        s = sequence_scores(self._model, [event_ids], self._vocab_size)[0]
        return {
            "block_id": block_id,
            "score": s["max_nll"],
            "threshold": self._tau,
            "anomaly": bool(s["max_nll"] >= self._tau),
            "aggregation": "max_nll",
            "fpr_operating_point": FPR,
            "per_event": [
                {"position": i, "nll": nll, "topk": tk}
                for i, (nll, tk) in enumerate(zip(s["event_nll"], s["topk"]))
            ],
        }

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        return [
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "section": h.section,
                "text": h.text,
                "score": h.score,
            }
            for h in self._retriever.search(query, k=k)
        ]

    def investigate(self, incident: str, query: str, k: int = 4) -> dict:
        from backend.llm.citation import verify_answer
        from backend.llm.evidence import EvidenceBundle, Passage
        from backend.llm.investigation import build_messages, parse_answer

        hits = self._retriever.search(query, k=k)
        rel = self._retriever.top_cosine(query)
        bundle = EvidenceBundle(
            incident=incident,
            passages=[Passage(h.chunk_id, h.doc_id, h.section, h.text) for h in hits],
            top_relevance=rel,
        )
        passages = [
            {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "section": h.section} for h in hits
        ]
        if rel < MIN_RELEVANCE:
            return {
                "abstained": True,
                "reason": "low_relevance",
                "top_relevance": rel,
                "claims": [],
                "rejected_citations": 0,
                "passages": passages,
            }
        if self._llm is None:
            return {
                "abstained": True,
                "reason": "llm_unavailable",
                "top_relevance": rel,
                "claims": [],
                "rejected_citations": 0,
                "passages": passages,
            }
        raw = parse_answer(self._llm.chat(build_messages(bundle)))
        v = verify_answer(raw, bundle)
        return {
            "abstained": v.abstained,
            "reason": None if not v.abstained else "no_supported_claim",
            "top_relevance": rel,
            "rejected_citations": v.rejected_citations,
            "claims": [
                {
                    "text": c.text,
                    "supported": c.supported,
                    "citations": [
                        {"chunk_id": ci.chunk_id, "quote": ci.quote} for ci in c.valid_citations
                    ],
                }
                for c in v.claims
            ],
            "passages": passages,
        }

    # ---- desktop workflow (file -> incidents) ----
    def ingest(self, path: str, progress_cb=None) -> dict:
        from backend.ingestion.inference import ingest_file

        emap, unk = self._vocab_map
        blocks = ingest_file(path, self._parser, emap, unk, progress_cb=progress_cb)
        if not blocks:
            return {"job_id": None, "n_blocks": 0, "n_lines": 0, "error": "no HDFS blocks found"}
        return self._store.create_job(path, blocks)

    def analyze(self, job_id: str) -> dict:
        from backend.models.detector import sequence_scores

        blocks = self._store.iter_blocks(job_id)
        if not blocks:
            return {
                "job_id": job_id,
                "n_incidents": 0,
                "threshold": self._tau,
                "error": "unknown job",
            }
        scores = sequence_scores(self._model, [b["token_ids"] for b in blocks], self._vocab_size)
        tau = self._tau
        incidents = []
        for b, s in zip(blocks, scores):
            if s["max_nll"] >= tau:
                incidents.append(
                    {
                        "block_id": b["block_id"],
                        "score": s["max_nll"],
                        "n_events": s["n"],
                        "per_event": [
                            {
                                "position": i,
                                "event_id": b["event_ids"][i] if i < len(b["event_ids"]) else None,
                                "nll": nll,
                                "topk": tk,
                            }
                            for i, (nll, tk) in enumerate(zip(s["event_nll"], s["topk"]))
                        ],
                    }
                )
        self._store.set_incidents(job_id, tau, incidents)
        return {
            "job_id": job_id,
            "n_incidents": len(incidents),
            "n_blocks": len(blocks),
            "threshold": tau,
        }

    def list_incidents(self, job_id: str) -> list[dict]:
        return self._store.list_incidents(job_id)

    def get_incident(self, job_id: str, block_id: str) -> dict | None:
        return self._store.get_incident(job_id, block_id)
