"""Tests for the progress-tracked /run + /run/status workflow endpoints."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from backend.api.app import create_app


class FakeServices:
    def __init__(self) -> None:
        self.cb_calls: list[int] = []

    def health(self) -> dict:
        return {"status": "ok", "detector": True, "retrieval": True, "llm": False}

    def ingest(self, path: str, progress_cb=None) -> dict:
        if progress_cb is not None:
            for n in (20000, 40000):
                progress_cb(n)
                self.cb_calls.append(n)
        return {"job_id": "job123", "n_blocks": 3, "n_lines": 42}

    def analyze(self, job_id: str) -> dict:
        return {"job_id": job_id, "n_incidents": 2, "n_blocks": 3, "threshold": 6.5}

    def list_incidents(self, job_id: str) -> list[dict]:
        return []

    def get_incident(self, job_id: str, block_id: str):
        return None

    # unused by these tests but part of the protocol
    def detect(self, event_ids, block_id=None) -> dict:
        return {}

    def retrieve(self, query, k=5) -> list[dict]:
        return []

    def investigate(self, incident, query, k=4) -> dict:
        return {}


def _wait_done(client: TestClient, run_id: str, timeout: float = 3.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = client.get("/run/status", params={"run_id": run_id}).json()
        if p["done"]:
            return p
        time.sleep(0.02)
    raise AssertionError("run did not finish in time")


def test_run_reports_progress_and_result() -> None:
    client = TestClient(create_app(FakeServices()))
    run_id = client.post("/run", json={"path": "/tmp/x.log"}).json()["run_id"]
    assert run_id
    done = _wait_done(client, run_id)
    assert done["error"] is None
    assert done["phase"] == "done"
    assert done["job_id"] == "job123"
    assert done["n_blocks"] == 3
    assert done["n_incidents"] == 2
    assert done["threshold"] == 6.5
    assert done["lines"] == 42  # final n_lines from ingest result


def test_run_status_unknown_is_404() -> None:
    client = TestClient(create_app(FakeServices()))
    assert client.get("/run/status", params={"run_id": "nope"}).status_code == 404


def test_run_surfaces_no_blocks_error() -> None:
    svc = FakeServices()
    svc.ingest = lambda path, progress_cb=None: {  # type: ignore[assignment]
        "job_id": None,
        "n_blocks": 0,
        "n_lines": 0,
        "error": "no HDFS blocks found",
    }
    client = TestClient(create_app(svc))
    run_id = client.post("/run", json={"path": "/tmp/x.log"}).json()["run_id"]
    done = _wait_done(client, run_id)
    assert done["phase"] == "error"
    assert done["error"] == "no HDFS blocks found"
