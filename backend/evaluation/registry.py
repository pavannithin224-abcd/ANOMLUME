"""Experiment registry backed by SQLite. Enforces the test-once rule.

MLflow stays deferred (DECISIONS.md); this is the single source of truth for runs. The test set may
be scored at most once per run, and only after the run's id has been put in a frozen declared list,
so we cannot quietly try several models on test and keep the best.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, kind TEXT, config TEXT, seed INTEGER,
    split_digest TEXT, vocab_hash TEXT, git_commit TEXT,
    val_metrics TEXT, test_metrics TEXT, test_evaluated_at REAL, created_at REAL
);
CREATE TABLE IF NOT EXISTS test_declared (run_id TEXT PRIMARY KEY, declared_at REAL);
"""


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as c:
            c.executescript(_SCHEMA)

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def add_run(self, run_id, *, kind, config, seed, split_digest, vocab_hash, git_commit) -> None:
        with self._con() as c:
            c.execute(
                "INSERT OR REPLACE INTO runs(run_id,kind,config,seed,split_digest,vocab_hash,"
                "git_commit,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    json.dumps(config),
                    seed,
                    split_digest,
                    vocab_hash,
                    git_commit,
                    time.time(),
                ),
            )

    def set_val_metrics(self, run_id, metrics: dict) -> None:
        with self._con() as c:
            c.execute("UPDATE runs SET val_metrics=? WHERE run_id=?", (json.dumps(metrics), run_id))

    def declare_test_set(self, run_ids: list[str]) -> None:
        """Freeze the set of runs allowed a single test evaluation."""
        with self._con() as c:
            for rid in run_ids:
                c.execute(
                    "INSERT OR IGNORE INTO test_declared(run_id, declared_at) VALUES (?,?)",
                    (rid, time.time()),
                )

    def set_test_metrics(self, run_id, metrics: dict) -> None:
        with self._con() as c:
            declared = c.execute("SELECT 1 FROM test_declared WHERE run_id=?", (run_id,)).fetchone()
            if declared is None:
                raise ValueError(f"run {run_id!r} not declared for test evaluation")
            row = c.execute(
                "SELECT test_evaluated_at FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is not None and row["test_evaluated_at"] is not None:
                raise ValueError(
                    f"run {run_id!r} already evaluated on test; refusing a second pass"
                )
            c.execute(
                "UPDATE runs SET test_metrics=?, test_evaluated_at=? WHERE run_id=?",
                (json.dumps(metrics), time.time(), run_id),
            )

    def get(self, run_id) -> dict:
        with self._con() as c:
            row = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        d = dict(row)
        for k in ("config", "val_metrics", "test_metrics"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def all_runs(self) -> list[dict]:
        with self._con() as c:
            ids = [r["run_id"] for r in c.execute("SELECT run_id FROM runs ORDER BY created_at")]
        return [self.get(i) for i in ids]
