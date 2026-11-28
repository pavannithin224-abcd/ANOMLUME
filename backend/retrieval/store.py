"""SQLite FTS5 retrieval store: keyword (BM25) search over document chunks.

FTS5's built-in ``bm25()`` is negated so higher = more relevant (matching our score convention).
Semantic (FAISS) retrieval is added later behind a download gate; this half needs no dependency.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from backend.retrieval.chunking import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, source TEXT, section TEXT,
    start INTEGER, "end" INTEGER, text TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, chunk_id UNINDEXED, content='chunks', content_rowid='rowid'
);
"""


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    start: int
    end: int
    text: str
    score: float


class RetrievalStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as c:
            c.executescript(_SCHEMA)

    def _con(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def add(self, chunks: list[Chunk]) -> None:
        with self._con() as c:
            for ch in chunks:
                cur = c.execute(
                    'INSERT OR REPLACE INTO chunks(chunk_id,doc_id,source,section,start,"end",text)'
                    " VALUES (?,?,?,?,?,?,?)",
                    (ch.chunk_id, ch.doc_id, ch.source, ch.section, ch.start, ch.end, ch.text),
                )
                c.execute(
                    "INSERT INTO chunks_fts(rowid, text, chunk_id) VALUES (?,?,?)",
                    (cur.lastrowid, ch.text, ch.chunk_id),
                )

    def count(self) -> int:
        with self._con() as c:
            return c.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def get(self, chunk_id: str) -> Hit | None:
        with self._con() as c:
            r = c.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._hit(r, 0.0) if r else None

    def search_bm25(self, query: str, k: int = 10) -> list[Hit]:
        toks = _safe_query(query)
        if not toks:
            return []
        with self._con() as c:
            try:
                rows = c.execute(
                    "SELECT ch.*, bm25(chunks_fts) AS b FROM chunks_fts "
                    "JOIN chunks ch ON ch.chunk_id = chunks_fts.chunk_id "
                    "WHERE chunks_fts MATCH ? ORDER BY b LIMIT ?",
                    (toks, k),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [self._hit(r, -float(r["b"])) for r in rows]  # negate: higher = better

    @staticmethod
    def _hit(r, score: float) -> Hit:
        return Hit(
            r["chunk_id"],
            r["doc_id"],
            r["source"],
            r["section"],
            r["start"],
            r["end"],
            r["text"],
            score,
        )


def _safe_query(query: str) -> str:
    """Turn free text into an FTS5 OR-query of bare terms (avoids syntax errors from punctuation)."""
    terms = [t for t in "".join(ch if ch.isalnum() else " " for ch in query).split() if t]
    return " OR ".join(terms)
