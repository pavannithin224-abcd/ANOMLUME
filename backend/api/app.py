"""FastAPI application for the ANOMLUME local backend.

create_app(services) wires routes to an injected service layer (Protocol below) so the API is unit-
testable without loading the model stack. Endpoints: /health, /detect, /retrieve, /investigate,
plus the desktop workflow /ingest, /analyze, /incidents and the progress-tracked /run + /run/status.
The LLM is optional — /investigate still returns retrieval + abstention when no model is present.
"""

from __future__ import annotations

import os
import threading
import uuid
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class DetectRequest(BaseModel):
    event_ids: list[int] = Field(..., min_length=1)
    block_id: str | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = 5


class InvestigateRequest(BaseModel):
    incident: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    k: int = 4


class IngestRequest(BaseModel):
    path: str = Field(..., min_length=1)


class AnalyzeRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


class LlmConfigRequest(BaseModel):
    provider: str = Field(..., pattern="^(none|ollama|anthropic|openai|local_llama)$")
    model: str = ""
    endpoint: str = ""
    api_key: str | None = None  # blank/omitted = keep existing key


class Services(Protocol):
    def health(self) -> dict: ...
    def detect(self, event_ids: list[int], block_id: str | None = None) -> dict: ...
    def retrieve(self, query: str, k: int = 5) -> list[dict]: ...
    def investigate(self, incident: str, query: str, k: int = 4) -> dict: ...
    def ingest(self, path: str, progress_cb: Any = None) -> dict: ...
    def analyze(self, job_id: str) -> dict: ...
    def list_incidents(self, job_id: str) -> list[dict]: ...
    def get_incident(self, job_id: str, block_id: str) -> dict | None: ...
    def browse_logs(self, path: str = "", offset: int = 0, limit: int = 200, q: str = "", only_anomalous: bool = False, job_id: str | None = None) -> dict: ...
    def kb_list(self) -> list[dict]: ...
    def kb_doc(self, doc_id: str) -> dict | None: ...
    def metrics(self) -> dict: ...
    def get_llm_config(self) -> dict: ...
    def set_llm_config(self, provider: str, model: str = "", endpoint: str = "", api_key: str | None = None) -> dict: ...
    def test_llm(self) -> dict: ...


# In-memory progress registry for /run jobs (keyed by run_id). Dict writes are single-statement so
# the background worker and the polling endpoint are safe under the GIL for this coarse-grained use.
_PROGRESS: dict[str, dict] = {}


def _estimate_lines(path: str) -> int:
    """Cheap total-line estimate from file size / average sampled line length (no full read)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            sample = f.read(262144)
    except OSError:
        return 0
    nl = sample.count(b"\n") or 1
    avg = max(len(sample) / nl, 1.0)
    return max(1, int(size / avg))


def _run_worker(app: FastAPI, run_id: str, path: str) -> None:
    prog = _PROGRESS[run_id]
    try:
        prog["phase"] = "ingesting"

        def cb(n: int) -> None:
            prog["lines"] = n

        res = app.state.services.ingest(path, progress_cb=cb)
        if not res.get("job_id"):
            prog["error"] = res.get("error", "no HDFS blocks found")
            prog["phase"] = "error"
            prog["done"] = True
            return
        prog["job_id"] = res["job_id"]
        prog["n_blocks"] = res.get("n_blocks", 0)
        prog["lines"] = res.get("n_lines", prog["lines"])
        prog["phase"] = "analyzing"
        an = app.state.services.analyze(res["job_id"])
        prog["n_incidents"] = an.get("n_incidents", 0)
        prog["threshold"] = an.get("threshold")
        prog["n_blocks"] = an.get("n_blocks", prog["n_blocks"])
        prog["phase"] = "done"
        prog["done"] = True
    except Exception as e:  # noqa: BLE001 - surface any failure to the poller
        prog["error"] = str(e)
        prog["phase"] = "error"
        prog["done"] = True


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="ANOMLUME backend", version="0.1.0")
    # Local desktop app: the Tauri webview (tauri://localhost / http://tauri.localhost) and the vite
    # dev server are cross-origin to this 127.0.0.1 backend. Backend binds locally only, so allow all.
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )
    app.state.services = services

    @app.get("/health")
    def health() -> dict[str, Any]:
        return app.state.services.health()

    @app.post("/detect")
    def detect(req: DetectRequest) -> dict[str, Any]:
        return app.state.services.detect(req.event_ids, req.block_id)

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        return {"hits": app.state.services.retrieve(req.query, req.k)}

    @app.post("/investigate")
    def investigate(req: InvestigateRequest) -> dict[str, Any]:
        return app.state.services.investigate(req.incident, req.query, req.k)

    @app.post("/ingest")
    def ingest(req: IngestRequest) -> dict[str, Any]:
        return app.state.services.ingest(req.path)

    @app.post("/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        return app.state.services.analyze(req.job_id)

    @app.get("/incidents")
    def incidents(job_id: str) -> dict[str, Any]:
        return {"incidents": app.state.services.list_incidents(job_id)}

    @app.get("/incidents/{block_id}")
    def incident(block_id: str, job_id: str) -> dict[str, Any]:
        found = app.state.services.get_incident(job_id, block_id)
        if found is None:
            raise HTTPException(status_code=404, detail="incident not found")
        return found

    @app.post("/run")
    def run(req: IngestRequest) -> dict[str, Any]:
        """Start ingest+analyze in the background; poll /run/status for live progress."""
        run_id = uuid.uuid4().hex[:12]
        _PROGRESS[run_id] = {
            "run_id": run_id,
            "phase": "starting",
            "lines": 0,
            "lines_est": _estimate_lines(req.path),
            "n_blocks": 0,
            "n_incidents": 0,
            "threshold": None,
            "job_id": None,
            "done": False,
            "error": None,
        }
        threading.Thread(
            target=_run_worker, args=(app, run_id, req.path), daemon=True
        ).start()
        return {"run_id": run_id}

    @app.get("/run/status")
    def run_status(run_id: str) -> dict[str, Any]:
        p = _PROGRESS.get(run_id)
        if p is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return p

    @app.get("/logs")
    def logs(
        path: str = "",
        offset: int = 0,
        limit: int = 200,
        q: str = "",
        only_anomalous: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        return app.state.services.browse_logs(path, offset, limit, q, only_anomalous, job_id)

    @app.get("/kb")
    def kb() -> dict[str, Any]:
        return {"docs": app.state.services.kb_list()}

    @app.get("/kb/{doc_id}")
    def kb_doc(doc_id: str) -> dict[str, Any]:
        found = app.state.services.kb_doc(doc_id)
        if found is None:
            raise HTTPException(status_code=404, detail="doc not found")
        return found

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return app.state.services.metrics()

    @app.get("/config/llm")
    def get_llm_config() -> dict[str, Any]:
        return app.state.services.get_llm_config()

    @app.post("/config/llm")
    def set_llm_config(req: LlmConfigRequest) -> dict[str, Any]:
        return app.state.services.set_llm_config(req.provider, req.model, req.endpoint, req.api_key)

    @app.post("/config/llm/test")
    def test_llm() -> dict[str, Any]:
        return app.state.services.test_llm()

    return app


def default_app() -> FastAPI:
    """No-arg factory for `uvicorn backend.api.app:default_app --factory` (dev server)."""
    from backend.api.services import RealServices

    return create_app(RealServices())
