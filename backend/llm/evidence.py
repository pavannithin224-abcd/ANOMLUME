"""Evidence bundle: the grounded context handed to the LLM investigator.

It carries the incident description, the detector's own evidence, and the retrieved documentation
passages. Only these passages may be cited; the citation verifier enforces that downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Passage:
    chunk_id: str
    doc_id: str
    section: str
    text: str


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    incident: str
    passages: list[Passage]
    detector_evidence: dict = field(default_factory=dict)
    top_relevance: float | None = None  # max passage similarity; drives the pre-LLM relevance gate

    def retrieved_map(self) -> dict[str, str]:
        """chunk_id -> passage text, the whitelist of citable sources."""
        return {p.chunk_id: p.text for p in self.passages}
