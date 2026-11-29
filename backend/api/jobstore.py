"""SQLite job store for the desktop workflow: ingested jobs, block sequences, detected incidents."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, source TEXT, n_lines INTEGER, n_blocks INTEGER,
    analyzed INTEGER DEFAULT 0, threshold REAL, created REAL
);
CREATE TABLE IF NOT EXISTS blocks (
    job_id TEXT, block_id TEXT, token_ids TEXT, event_ids TEXT,
    PRIMARY KEY (job_id, block_id)
);
CREATE TABLE IF NOT EXISTS incidents (
    job_id TEXT, block_id TEXT, score REAL, n_events INTEGER, per_event TEXT,
    PRIMARY KEY (job_id, block_id)
);
"""


class JobStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as c:
            c.executescript(_SCHEMA)

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def create_job(self, source: str, blocks: dict[str, dict]) -> dict:
        """blocks: block_id -> {'token_ids': [...], 'event_ids': [...]}."""
        job_id = uuid.uuid4().hex[:12]
        n_lines = sum(len(b["event_ids"]) for b in blocks.values())
        with self._con() as c:
            c.execute(
                "INSERT INTO jobs(job_id, source, n_lines, n_blocks, created) VALUES (?,?,?,?,?)",
                (job_id, source, n_lines, len(blocks), time.time()),
            )
            c.executemany(
                "INSERT INTO blocks(job_id, block_id, token_ids, event_ids) VALUES (?,?,?,?)",
                [
                    (job_id, bid, json.dumps(b["token_ids"]), json.dumps(b["event_ids"]))
                    for bid, b in blocks.items()
                ],
            )
        return {"job_id": job_id, "n_blocks": len(blocks), "n_lines": n_lines}

    def get_job(self, job_id: str) -> dict | None:
        with self._con() as c:
            r = c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(r) if r else None

    def iter_blocks(self, job_id: str) -> list[dict]:
        with self._con() as c:
            rows = c.execute(
                "SELECT block_id, token_ids, event_ids FROM blocks WHERE job_id=?", (job_id,)
            ).fetchall()
        return [
            {
                "block_id": r["block_id"],
                "token_ids": json.loads(r["token_ids"]),
                "event_ids": json.loads(r["event_ids"]),
            }
            for r in rows
        ]

    def get_block(self, job_id: str, block_id: str) -> dict | None:
        with self._con() as c:
            r = c.execute(
                "SELECT block_id, token_ids, event_ids FROM blocks WHERE job_id=? AND block_id=?",
                (job_id, block_id),
            ).fetchone()
        if not r:
            return None
        return {
            "block_id": r["block_id"],
            "token_ids": json.loads(r["token_ids"]),
            "event_ids": json.loads(r["event_ids"]),
        }

    def set_incidents(self, job_id: str, threshold: float, incidents: list[dict]) -> None:
        with self._con() as c:
            c.execute("DELETE FROM incidents WHERE job_id=?", (job_id,))
            c.executemany(
                "INSERT INTO incidents(job_id, block_id, score, n_events, per_event) VALUES (?,?,?,?,?)",
                [
                    (job_id, i["block_id"], i["score"], i["n_events"], json.dumps(i["per_event"]))
                    for i in incidents
                ],
            )
            c.execute("UPDATE jobs SET analyzed=1, threshold=? WHERE job_id=?", (threshold, job_id))

    def list_incidents(self, job_id: str) -> list[dict]:
        with self._con() as c:
            rows = c.execute(
                "SELECT block_id, score, n_events FROM incidents WHERE job_id=? ORDER BY score DESC",
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_incident(self, job_id: str, block_id: str) -> dict | None:
        with self._con() as c:
            r = c.execute(
                "SELECT block_id, score, n_events, per_event FROM incidents "
                "WHERE job_id=? AND block_id=?",
                (job_id, block_id),
            ).fetchone()
        if not r:
            return None
        return {
            "block_id": r["block_id"],
            "score": r["score"],
            "n_events": r["n_events"],
            "per_event": json.loads(r["per_event"]),
        }
