"""Tests for the LLM investigation pipeline using a fake chat client (no model/network)."""

from __future__ import annotations

import json

from backend.llm.evidence import EvidenceBundle, Passage
from backend.llm.investigation import investigate, parse_answer
from backend.llm.prompts import build_messages


def bundle() -> EvidenceBundle:
    return EvidenceBundle(
        incident="Block blk_42 shows an unexpected writeBlock exception.",
        passages=[
            Passage(
                "c1",
                "hdfs_datanode",
                "writeBlock received exception",
                "A writeBlock received exception usually means the connection to the mirror "
                "DataNode in the write pipeline was lost.",
            ),
        ],
    )


class FakeClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.seen = None

    def chat(self, messages):
        self.seen = messages
        return self.payload


def test_prompt_contains_passages_and_rules():
    msgs = build_messages(bundle())
    user = msgs[1]["content"]
    assert "chunk_id=c1" in user and "abstain" in user.lower()
    assert "STRICT JSON" in user


def test_investigate_valid_citation_supported():
    payload = json.dumps(
        {
            "claims": [
                {
                    "text": "The mirror DataNode connection was lost.",
                    "citations": [
                        {
                            "chunk_id": "c1",
                            "quote": "the connection to the mirror DataNode in the write pipeline was lost",
                        }
                    ],
                }
            ]
        }
    )
    v = investigate(bundle(), FakeClient(payload))
    assert not v.abstained and v.claims[0].supported


def test_investigate_rejects_fabricated_citation():
    payload = json.dumps(
        {
            "claims": [
                {
                    "text": "Made up.",
                    "citations": [{"chunk_id": "c1", "quote": "the datanode caught fire"}],
                }
            ]
        }
    )
    v = investigate(bundle(), FakeClient(payload))
    assert v.abstained and v.rejected_citations == 1


def test_investigate_empty_claims_abstains():
    v = investigate(bundle(), FakeClient(json.dumps({"claims": []})))
    assert v.abstained


def test_parse_answer_handles_garbage():
    assert parse_answer("not json at all").claims == []
    assert parse_answer('{"claims": "wrong type"}').claims == []


def test_parse_answer_skips_malformed_citations():
    ans = parse_answer(
        json.dumps(
            {"claims": [{"text": "t", "citations": ["bad", {"chunk_id": "c1", "quote": "q"}]}]}
        )
    )
    assert len(ans.claims) == 1 and len(ans.claims[0].citations) == 1
