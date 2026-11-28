"""Tests for the deterministic citation verifier and evidence bundle."""

from __future__ import annotations

from backend.llm.citation import Answer, Citation, Claim, verify_answer
from backend.llm.evidence import EvidenceBundle, Passage


def bundle() -> EvidenceBundle:
    return EvidenceBundle(
        incident="Block blk_42 shows an unexpected writeBlock exception sequence.",
        passages=[
            Passage(
                "c1",
                "hdfs_datanode",
                "writeBlock received exception",
                "A writeBlock received exception usually means the connection to the mirror "
                "DataNode in the write pipeline was lost.",
            ),
            Passage(
                "c2",
                "hdfs_replication",
                "Under-replicated blocks and re-replication",
                "The NameNode schedules re-replication when a DataNode becomes unavailable.",
            ),
        ],
    )


def test_valid_citation_passes():
    b = bundle()
    ans = Answer(
        claims=[
            Claim(
                "The mirror DataNode connection was lost.",
                [
                    Citation(
                        "c1", "the connection to the mirror DataNode in the write pipeline was lost"
                    )
                ],
            ),
        ]
    )
    v = verify_answer(ans, b)
    assert not v.abstained
    assert v.claims[0].supported
    assert v.rejected_citations == 0


def test_fabricated_chunk_id_rejected():
    b = bundle()
    ans = Answer(
        claims=[
            Claim(
                "Invented.",
                [
                    Citation(
                        "c999",
                        "the connection to the mirror DataNode in the write pipeline was lost",
                    )
                ],
            )
        ]
    )
    v = verify_answer(ans, b)
    assert v.rejected_citations == 1
    assert not v.claims[0].supported


def test_misquote_rejected():
    b = bundle()
    # quote not present in c1's text
    ans = Answer(
        claims=[Claim("Wrong quote.", [Citation("c1", "the datanode caught fire and exploded")])]
    )
    v = verify_answer(ans, b)
    assert v.rejected_citations == 1
    assert not v.claims[0].supported


def test_whitespace_normalized_quote_matches():
    b = bundle()
    ans = Answer(claims=[Claim("ok.", [Citation("c1", "connection   to the mirror\n DataNode")])])
    v = verify_answer(ans, b)
    assert v.claims[0].supported


def test_all_unsupported_triggers_abstention():
    b = bundle()
    ans = Answer(
        claims=[
            Claim("a", [Citation("cX", "nope")]),
            Claim("b", []),
        ]
    )
    v = verify_answer(ans, b)
    assert v.abstained
    assert all(not c.supported for c in v.claims)


def test_partial_support_keeps_valid_claim():
    b = bundle()
    ans = Answer(
        claims=[
            Claim("valid", [Citation("c2", "re-replication when a DataNode becomes unavailable")]),
            Claim("bogus", [Citation("c1", "totally made up text")]),
        ]
    )
    v = verify_answer(ans, b)
    assert not v.abstained
    assert v.claims[0].supported and not v.claims[1].supported
    assert v.rejected_citations == 1


def test_empty_quote_rejected():
    b = bundle()
    ans = Answer(claims=[Claim("x", [Citation("c1", "   ")])])
    v = verify_answer(ans, b)
    assert not v.claims[0].supported


def test_evidence_retrieved_map():
    b = bundle()
    m = b.retrieved_map()
    assert set(m) == {"c1", "c2"} and "mirror" in m["c1"]
