"""Tests for the Drain3-based template parser (event id assignment)."""

from __future__ import annotations

from backend.ingestion.parser import LogParser
from backend.ingestion.redaction import mask_content

RECV = "Receiving block blk_{b} src: /10.250.19.{i}:54106 dest: /10.250.19.{i}:50010"
TERM = "PacketResponder {n} for block blk_{b} terminating"
DEL = "Deleting block blk_{b} file /mnt/hadoop/dfs/data/current/subdir{n}/blk_{b}"


def feed(parser: LogParser, n: int = 30) -> list[int]:
    ids: list[int] = []
    for k in range(n):
        ids.append(parser.parse(mask_content(RECV.format(b=-k, i=k))))
        ids.append(parser.parse(mask_content(TERM.format(n=k % 3, b=-k))))
        ids.append(parser.parse(mask_content(DEL.format(b=k, n=k))))
    return ids


def test_ids_start_at_two_reserving_pad_and_unk():
    p = LogParser()
    ids = feed(p)
    assert min(ids) >= 2


def test_same_structure_same_event_id():
    p = LogParser()
    ids = feed(p)
    assert len(set(ids[0::3])) == 1  # all RECV lines
    assert len(set(ids[1::3])) == 1  # all TERM lines
    assert len(set(ids[2::3])) == 1  # all DEL lines


def test_different_structures_different_ids():
    p = LogParser()
    ids = feed(p)
    assert len({ids[0], ids[1], ids[2]}) == 3


def test_first_seen_order_ids():
    p = LogParser()
    ids = feed(p)
    assert (ids[0], ids[1], ids[2]) == (2, 3, 4)


def test_deterministic_across_instances():
    a, b = LogParser(), LogParser()
    assert feed(a) == feed(b)
    assert a.templates() == b.templates()


def test_memoization_skips_drain_on_repeats():
    p = LogParser()
    feed(p, 50)
    # 150 lines but only 3 distinct masked strings reach Drain3
    assert p.drain_calls == 3
    assert p.lines == 150


def test_template_counts_sum_to_lines():
    p = LogParser()
    feed(p, 40)
    tpl = p.templates()
    assert sum(t["count"] for t in tpl) == p.lines == 120
    assert [t["event_id"] for t in tpl] == [2, 3, 4]
    assert all(isinstance(t["template"], str) and t["template"] for t in tpl)


def test_templates_use_wildcard_for_varying_tokens():
    p = LogParser(sim_th=0.4)  # mechanism test: low threshold generalises one varying token
    for n in range(10):
        p.parse(f"Verification succeeded for host{n}")
    (t,) = p.templates()
    assert t["template"] == "Verification succeeded for <*>"


def test_unknown_event_lookup_returns_none_before_training():
    p = LogParser()
    assert p.match("never seen anything like this") is None
    feed(p, 5)
    assert p.match(mask_content(RECV.format(b=1, i=1))) == 2


def test_rare_variant_is_not_merged_into_frequent_template():
    """HDFS has 49 Interrupted. PacketResponder lines vs 1.7M terminating ones (full file).
    Merging them would erase a real anomaly signal."""
    p = LogParser()
    term = mask_content("PacketResponder 1 for block blk_5 terminating")
    intr = mask_content("PacketResponder 1 for block blk_5 Interrupted.")
    for k in range(200):
        p.parse(mask_content(f"PacketResponder {k % 3} for block blk_{k} terminating"))
    assert p.parse(term) != p.parse(intr)


def test_path_variants_collapse_to_one_event():
    p = LogParser()
    a = p.parse(
        mask_content("BLOCK* NameSystem.allocateBlock: /mnt/hadoop/x/job_1_0001/job.jar. blk_1")
    )
    b = p.parse(
        mask_content(
            "BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/part-00001. blk_2"
        )
    )
    c = p.parse(
        mask_content("BLOCK* NameSystem.allocateBlock: /user/root/sortrand/part-00009. blk_3")
    )
    assert a == b == c
