"""Deterministic citation verifier — the guard that stops the LLM inventing sources.

A citation is valid only if (1) its chunk_id is in the evidence bundle's retrieved whitelist, and
(2) its quoted text, after whitespace normalization, is a genuine substring of that passage. A claim
is supported only if it has at least one valid citation. If no claim is supported, the whole answer
abstains. This is pure, testable, and runs with no LLM present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.llm.evidence import EvidenceBundle

_WS = re.compile(r"\s+")
_MIN_QUOTE_CHARS = 8


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Answer:
    claims: list[Claim] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class VerifiedClaim:
    text: str
    supported: bool
    valid_citations: list[Citation]


@dataclass(frozen=True, slots=True)
class VerifiedAnswer:
    claims: list[VerifiedClaim]
    abstained: bool
    rejected_citations: int


def valid_citation(cit: Citation, retrieved: dict[str, str]) -> bool:
    if cit.chunk_id not in retrieved:
        return False
    q = _norm(cit.quote)
    if len(q) < _MIN_QUOTE_CHARS:
        return False
    return q in _norm(retrieved[cit.chunk_id])


def verify_answer(answer: Answer, bundle: EvidenceBundle) -> VerifiedAnswer:
    retrieved = bundle.retrieved_map()
    verified: list[VerifiedClaim] = []
    rejected = 0
    for claim in answer.claims:
        good = [c for c in claim.citations if valid_citation(c, retrieved)]
        rejected += len(claim.citations) - len(good)
        verified.append(VerifiedClaim(claim.text, supported=bool(good), valid_citations=good))
    abstained = not any(c.supported for c in verified)
    return VerifiedAnswer(claims=verified, abstained=abstained, rejected_citations=rejected)
