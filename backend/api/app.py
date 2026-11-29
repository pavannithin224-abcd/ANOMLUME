"""FastAPI application for the ANOMLUME local backend.

create_app(services) wires routes to an injected service layer (Protocol below) so the API is unit-
testable without loading the model stack. Endpoints: /health, /detect, /retrieve, /investigate.
The LLM is optional — /investigate still returns retrieval + abstention when no model is present.
"""

from __future__ import annotations

from typing import Any, Protocol

from fastapi import FastAPI
from pydantic import BaseModel, Field


class Services(Protocol):
    def health(self) -> dict: ...
    def detect(self, event_ids: list[int], block_id: str | None = None) -> dict: ...
    def retrieve(self, query: str, k: int = 5) -> list[dict]: ...
    def investigate(self, incident: str, query: str, k: int = 4) -> dict: ...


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


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="ANOMLUME backend", version="0.1.0")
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

    return app
