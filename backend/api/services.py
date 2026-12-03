"""Real service layer binding the API to the trained detector, retriever, and optional local LLM.

Everything is lazy-loaded so `GET /health` and process start stay cheap. The detector threshold is
calibrated once from validation-normal sequences at a fixed FPR (no test data). The LLM is optional:
when the GGUF is absent, /investigate still runs retrieval + the relevance gate and reports why it
could not produce an explanation.
"""

from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
# Shipped build: ANOMLUME_RESOURCES = read-only bundled artifacts, ANOMLUME_DATA = writable app-data.
# Dev: both fall back to the repo layout.
_RES = Path(os.environ["ANOMLUME_RESOURCES"]) if os.environ.get("ANOMLUME_RESOURCES") else ROOT
_DATA = Path(os.environ["ANOMLUME_DATA"]) if os.environ.get("ANOMLUME_DATA") else (ROOT / "artifacts")
RUN_DIR = _RES / "artifacts/runs/lstm_h64_l2_s42"
VOCAB = _RES / "datasets/processed/vocab.json"
SEQS = _RES / "datasets/processed/sequences.parquet"
KB = _RES / "knowledge_base"
# Optional local LLM: user drops a GGUF into the writable data dir; absent in the default ship.
GGUF = _DATA / "models/qwen2.5-1.5b-q4km.gguf"
FPR = 0.005
MIN_RELEVANCE = 0.71
# Threshold calibrated once on val-normal (docs/STAGE2_FINAL.md); shipped so the sidecar needs
# neither sequences.parquet nor a slow first-run calibration.
_TAU_SHIPPED = 6.736255645751953


def _have_llama() -> bool:
    import importlib.util

    return importlib.util.find_spec("llama_cpp") is not None


class RealServices:
    def __init__(self, enable_llm: bool = True) -> None:
        self.enable_llm = enable_llm
        from backend.api.jobstore import JobStore

        self._store = JobStore(_DATA / "jobs.sqlite")

    # ---- health (no heavy load) ----
    def health(self) -> dict:
        return {
            "status": "ok",
            "detector": (RUN_DIR / "model.pt").exists() and VOCAB.exists(),
            "retrieval": KB.exists(),
            "llm": self.enable_llm and GGUF.exists() and _have_llama(),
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
        env = os.environ.get("ANOMLUME_TAU")
        if env:
            return float(env)
        if not SEQS.exists():
            return _TAU_SHIPPED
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
        store = RetrievalStore(_DATA / "retrieval_api.sqlite")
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
        try:
            from backend.llm.investigation import LlamaCppClient

            return LlamaCppClient(str(GGUF), n_threads=4)
        except ImportError:
            # llama-cpp-python is an optional add-on; detection + retrieval work without it.
            return None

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


    # ---- Log Explorer: paginated raw-line reader with event mapping + search ----
    def browse_logs(
        self,
        path: str = "",
        offset: int = 0,
        limit: int = 200,
        q: str = "",
        only_anomalous: bool = False,
        job_id: str | None = None,
    ) -> dict:
        from backend.ingestion.log_reader import iter_records
        from backend.ingestion.redaction import mask_content

        src = path
        mark_blocks: set[str] = set()
        if job_id:
            job = self._store.get_job(job_id)
            if job and not src:
                src = job["source"]
            mark_blocks = {i["block_id"] for i in self._store.list_incidents(job_id)}
        if not src:
            return {"lines": [], "has_more": False, "scanned": 0, "error": "no path"}

        _emap, unk = self._vocab_map
        ql = q.lower().strip()
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))
        budget = 3_000_000
        out: list[dict] = []
        scanned = 0
        passed = 0
        has_more = False
        try:
            for rec in iter_records(src):
                scanned += 1
                if scanned > budget:
                    has_more = True
                    break
                if ql and ql not in rec.content.lower():
                    continue
                if only_anomalous and not (set(rec.block_ids) & mark_blocks):
                    continue
                passed += 1
                if passed <= offset:
                    continue
                if len(out) >= limit:
                    has_more = True
                    break
                eid = self._parser.match(mask_content(rec.content))
                if eid is None:
                    eid = unk
                anom = bool(set(rec.block_ids) & mark_blocks) if mark_blocks else None
                out.append(
                    {
                        "line_no": rec.line_no,
                        "ts": rec.ts,
                        "level": rec.level,
                        "component": rec.component,
                        "content": rec.content,
                        "event_id": eid,
                        "block_ids": list(rec.block_ids),
                        "anomaly": anom,
                    }
                )
        except OSError as e:
            return {"lines": [], "has_more": False, "scanned": scanned, "error": str(e)}
        return {"lines": out, "has_more": has_more, "scanned": scanned, "source": src}

    # ---- Knowledge Base viewer ----
    def kb_list(self) -> list[dict]:
        docs = []
        for f in sorted(KB.glob("*.md")):
            title = f.stem
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            docs.append({"id": f.stem, "title": title, "chars": f.stat().st_size})
        return docs

    def kb_doc(self, doc_id: str) -> dict | None:
        if "/" in doc_id or ".." in doc_id:
            return None
        f = KB / f"{doc_id}.md"
        if not f.exists():
            return None
        return {"id": doc_id, "markdown": f.read_text(encoding="utf-8")}

    # ---- Model Lab: frozen, once-only-evaluated metrics (see docs/STAGE2_FINAL.md) ----
    def metrics(self) -> dict:
        return {
            "detector": {
                "pr_auc": 0.9520,
                "pr_auc_std": 0.0038,
                "pr_auc_headline": 0.9490,
                "pr_auc_ci": [0.9435, 0.9540],
                "roc_auc": 0.9985,
                "baselines": [
                    {"name": "PULSE (LSTM)", "pr_auc": 0.9520, "ours": True},
                    {"name": "2-gram LM", "pr_auc": 0.7691, "ours": False},
                    {"name": "Isolation Forest", "pr_auc": 0.0878, "ours": False},
                ],
                "operating_points": [
                    {"fpr": 0.0036, "recall": 0.2723, "precision": 0.9957, "f1": 0.4277},
                    {"fpr": 0.0403, "recall": 0.5266, "precision": 0.9752, "f1": 0.6839},
                    {"fpr": 0.0887, "recall": 0.6849, "precision": 0.9588, "f1": 0.7990},
                    {"fpr": 0.4971, "recall": 0.9480, "precision": 0.8519, "f1": 0.8974},
                    {"fpr": 0.9575, "recall": 0.9554, "precision": 0.7506, "f1": 0.8407},
                ],
                "lookup": {
                    "f1": 0.9895,
                    "fpr_pct": 0.0107,
                    "note": (
                        "A multiset count-lookup wins the operating point on HDFS; PULSE is the "
                        "better ranker (ROC 0.9985) and uniquely owns L1 order anomalies (recall "
                        "1.0 where the lookup is structurally blind)."
                    ),
                },
            },
            "retrieval": {"recall_at_5": 0.989, "mrr_at_10": 0.927, "n_questions": 47},
            "investigator": {
                "on_domain_grounded": "6/6",
                "off_domain_abstention": "4/4",
                "over_abstention": "0/6",
                "raw_cite_valid": 0.76,
            },
            "config": {
                "model": "lstm_h64_l2_s42",
                "hidden": 64,
                "layers": 2,
                "seed": 42,
                "fpr_operating": 0.005,
                "aggregation": "max_nll",
                "split_digest": "6b90f8f2f67b6ba0",
            },
        }
