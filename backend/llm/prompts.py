"""Prompt construction for evidence-constrained incident investigation.

The model is given the incident and NUMBERED passages and must return strict JSON with claims, each
citing a chunk_id and an EXACT quote from a passage. It is told to abstain (empty claims) when the
evidence is insufficient, and to use only the passages — never outside knowledge. The deterministic
verifier is the real guarantee; the prompt just makes compliance likely.
"""

from __future__ import annotations

from backend.llm.evidence import EvidenceBundle

SYSTEM = (
    "You are a log incident investigator. You explain ONLY what the provided passages support. "
    "You never decide whether something is an anomaly (the detector already did) and you never "
    "suggest running commands automatically. Output STRICT JSON only."
)

_SCHEMA = (
    '{"claims": [{"text": "<one factual sentence>", '
    '"citations": [{"chunk_id": "<id from a passage>", "quote": "<exact text copied from that '
    'passage>"}]}]}'
)


def build_messages(bundle: EvidenceBundle) -> list[dict]:
    lines = [f"INCIDENT:\n{bundle.incident}\n", "PASSAGES:"]
    for p in bundle.passages:
        lines.append(f"[chunk_id={p.chunk_id}] ({p.doc_id} / {p.section})\n{p.text}\n")
    if bundle.detector_evidence:
        lines.append(f"DETECTOR_EVIDENCE:\n{bundle.detector_evidence}\n")
    lines += [
        "TASK: Explain the likely cause and supporting evidence.",
        "RULES:",
        "- Every claim MUST have at least one citation whose chunk_id is one of the passages above.",
        "- Each quote MUST be copied verbatim from that passage's text.",
        "- Use ONLY the passages. Do not add outside knowledge.",
        "- If the passages do not support an explanation, return an empty claims list (abstain).",
        f"Return STRICT JSON matching: {_SCHEMA}",
    ]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
