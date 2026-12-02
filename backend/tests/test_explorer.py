"""Tests for Log Explorer (/logs), Knowledge Base (/kb) and Model Lab (/metrics)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.app import create_app


class FakeServices:
    def health(self) -> dict:
        return {"status": "ok"}

    def browse_logs(self, path="", offset=0, limit=200, q="", only_anomalous=False, job_id=None) -> dict:
        return {"lines": [{"line_no": 1, "content": "x", "event_id": 3}], "has_more": False, "scanned": 1}

    def kb_list(self) -> list[dict]:
        return [{"id": "hdfs_datanode", "title": "DataNode", "chars": 100}]

    def kb_doc(self, doc_id: str):
        return {"id": doc_id, "markdown": "# Doc"} if doc_id == "hdfs_datanode" else None

    def metrics(self) -> dict:
        return {"detector": {"pr_auc": 0.952}}


def test_logs_route() -> None:
    c = TestClient(create_app(FakeServices()))
    r = c.get("/logs", params={"path": "/tmp/x.log", "limit": 50}).json()
    assert r["lines"][0]["event_id"] == 3


def test_kb_routes() -> None:
    c = TestClient(create_app(FakeServices()))
    assert c.get("/kb").json()["docs"][0]["id"] == "hdfs_datanode"
    assert c.get("/kb/hdfs_datanode").json()["markdown"] == "# Doc"
    assert c.get("/kb/missing").status_code == 404


def test_metrics_route() -> None:
    c = TestClient(create_app(FakeServices()))
    assert c.get("/metrics").json()["detector"]["pr_auc"] == 0.952


def test_browse_logs_real(tmp_path) -> None:
    """RealServices.browse_logs parses lines, maps event ids, paginates and filters."""
    from backend.api.services import RealServices

    log = tmp_path / "mini.log"
    lines = [
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: Receiving block blk_1 src: /10.0.0.1 dest: /10.0.0.2",
        "081109 203807 222 INFO dfs.DataNode$DataXceiver: Received block blk_1 of size 67108864 from /10.0.0.1",
        "081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/file. blk_2",
        "081109 204015 308 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_2 terminating",
    ]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    svc = RealServices(enable_llm=False)
    r = svc.browse_logs(path=str(log), offset=0, limit=10)
    assert len(r["lines"]) == 4
    first = r["lines"][0]
    assert first["line_no"] == 1
    assert isinstance(first["event_id"], int)
    assert "blk_1" in first["block_ids"]

    # pagination
    page2 = svc.browse_logs(path=str(log), offset=2, limit=2)
    assert len(page2["lines"]) == 2
    assert page2["lines"][0]["line_no"] == 3

    # search filter
    filt = svc.browse_logs(path=str(log), q="allocateBlock")
    assert len(filt["lines"]) == 1
    assert "allocateBlock" in filt["lines"][0]["content"]
