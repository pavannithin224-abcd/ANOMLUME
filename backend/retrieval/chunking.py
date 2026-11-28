"""Split a document into retrieval chunks with metadata and exact source offsets.

Chunks respect section headings (markdown ``#``), stay under ``max_chars``, and keep the exact
``[start, end)`` character span in the source text so a retrieved passage can be quoted verbatim and
traced back (evidence lineage). Chunk ids are a stable hash of (doc_id, start, end).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    start: int
    end: int
    text: str


def _sections(text: str):
    """Yield (section_title, start, end) spans split at markdown headings."""
    marks = [(m.start(), m.group(2).strip()) for m in _HEADING.finditer(text)]
    if not marks or marks[0][0] > 0:
        marks = [(0, "")] + marks
    for i, (pos, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        yield title, pos, end


def _split_span(text: str, start: int, end: int, max_chars: int):
    """Greedily split [start,end) into <= max_chars pieces at paragraph/sentence boundaries."""
    i = start
    while i < end:
        if text[i].isspace():  # don't start a chunk on whitespace
            i += 1
            continue
        hi = min(i + max_chars, end)
        if hi < end:
            window = text[i:hi]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > 0:
                hi = i + cut + 1
        chunk = text[i:hi]
        if chunk.strip():
            yield i, hi, chunk.strip()
        i = hi


def chunk_document(text: str, doc_id: str, source: str, max_chars: int = 800) -> list[Chunk]:
    out: list[Chunk] = []
    for title, s, e in _sections(text):
        for cs, ce, body in _split_span(text, s, e, max_chars):
            # tighten offsets to the stripped body so DOC[start:end] == text
            lead = text[cs:ce].find(body[:16]) if body else 0
            start = cs + (max(0, lead))
            end = start + len(body)
            cid = hashlib.sha1(f"{doc_id}:{start}:{end}".encode()).hexdigest()[:16]
            out.append(Chunk(cid, doc_id, source, title, start, end, body))
    return out
