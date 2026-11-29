"""API tests using FastAPI TestClient and a fake service layer (no torch/LLM load)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.app import create_app


class FakeServices:
    def health(self):
        return {"status": "ok", "detector": True, "retrieval": True, "llm": False}

    def detect(self, event_ids, block_id=None):
        return {
            "block_id": block_id,
            "score": 4.2,
            "threshold": 3.0,
            "anomaly": True,
            "per_event": [{"event": e, "nll": 1.0 * i} for i, e in enumerate(event_ids)],
        }

    def retrieve(self, query, k=5):
        return [
            {
                "chunk_id": "c1",
                "doc_id": "hdfs_datanode",
                "section": "writeBlock received exception",
                "text": "connection to the mirror DataNode was lost",
                "score": 0.03,
            },
        ][:k]

    def investigate(self, incident, query, k=4):
        if "kubernetes" in incident.lower():
            return {
                "abstained": True,
                "reason": "low_relevance",
                "claims": [],
                "rejected_citations": 0,
            }
        return {
            "abstained": False,
            "reason": None,
            "rejected_citations": 0,
            "claims": [
                {
                    "text": "mirror lost",
                    "supported": True,
                    "citations": [
                        {"chunk_id": "c1", "quote": "connection to the mirror DataNode was lost"}
                    ],
                }
            ],
        }

    def ingest(self, path):
        return {"job_id": "job1", "n_blocks": 2, "n_lines": 5}

    def analyze(self, job_id):
        return {"job_id": job_id, "n_incidents": 1, "n_blocks": 2, "threshold": 6.7}

    def list_incidents(self, job_id):
        return [{"block_id": "blk_9", "score": 12.6, "n_events": 5}]

    def get_incident(self, job_id, block_id):
        if block_id != "blk_9":
            return None
        return {
            "block_id": "blk_9",
            "score": 12.6,
            "n_events": 5,
            "per_event": [{"position": 0, "nll": 12.6, "topk": [3, 4]}],
        }


def client() -> TestClient:
    return TestClient(create_app(FakeServices()))


def test_health():
    r = client().get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["llm"] is False


def test_detect():
    r = client().post("/detect", json={"event_ids": [2, 3, 4], "block_id": "blk_1"})
    assert r.status_code == 200
    b = r.json()
    assert b["anomaly"] is True and b["block_id"] == "blk_1" and len(b["per_event"]) == 3


def test_detect_requires_event_ids():
    r = client().post("/detect", json={"block_id": "x"})
    assert r.status_code == 422  # pydantic validation


def test_retrieve():
    r = client().post("/retrieve", json={"query": "writeBlock exception", "k": 1})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert len(hits) == 1 and hits[0]["chunk_id"] == "c1"


def test_investigate_supported():
    r = client().post(
        "/investigate", json={"incident": "writeBlock exception on blk_9", "query": "writeBlock"}
    )
    assert r.status_code == 200
    b = r.json()
    assert b["abstained"] is False and b["claims"][0]["supported"] is True


def test_investigate_abstains_off_domain():
    r = client().post(
        "/investigate", json={"incident": "A Kubernetes pod was OOMKilled", "query": "k8s"}
    )
    assert r.status_code == 200
    assert r.json()["abstained"] is True


def test_ingest_and_analyze():
    c = client()
    j = c.post("/ingest", json={"path": "/tmp/sample.log"}).json()
    assert j["job_id"] == "job1" and j["n_blocks"] == 2
    a = c.post("/analyze", json={"job_id": "job1"}).json()
    assert a["n_incidents"] == 1 and a["threshold"] == 6.7


def test_incidents_list_and_detail():
    c = client()
    lst = c.get("/incidents", params={"job_id": "job1"}).json()["incidents"]
    assert lst[0]["block_id"] == "blk_9"
    detail = c.get("/incidents/blk_9", params={"job_id": "job1"}).json()
    assert detail["n_events"] == 5 and detail["per_event"][0]["nll"] == 12.6


def test_incident_404():
    r = client().get("/incidents/nope", params={"job_id": "job1"})
    assert r.status_code == 404


def test_incidents_requires_job_id():
    r = client().get("/incidents")
    assert r.status_code == 422
