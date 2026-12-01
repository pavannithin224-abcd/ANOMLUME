"""FastAPI application for the ANOMLUME local backend.

create_app(services) wires routes to an injected service layer (Protocol below) so the API is unit-
testable without loading the model stack. Endpoints: /health, /detect, /retrieve, /investigate.
The LLM is optional — /investigate still returns retrieval + abstention when no model is present.
"""

from __future__ import annotations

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


class Services(Protocol):
    def health(self) -> dict: ...
    def detect(self, event_ids: list[int], block_id: str | None = None) -> dict: ...
    def retrieve(self, query: str, k: int = 5) -> list[dict]: ...
    def investigate(self, incident: str, query: str, k: int = 4) -> dict: ...
    def ingest(self, path: str) -> dict: ...
    def analyze(self, job_id: str) -> dict: ...
    def list_incidents(self, job_id: str) -> list[dict]: ...
    def get_incident(self, job_id: str, block_id: str) -> dict | None: ...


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

    return app


def default_app() -> FastAPI:
    """No-arg factory for `uvicorn backend.api.app:default_app --factory` (dev server)."""
    from backend.api.services import RealServices

    return create_app(RealServices())
