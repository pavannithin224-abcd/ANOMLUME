"""Tests for retrieval ranking metrics and weighted RRF."""

from __future__ import annotations

from backend.retrieval.eval_metrics import (
    mean_recall_at_k,
    mean_rr_at_k,
    recall_at_k,
    rr_at_k,
)
from backend.retrieval.hybrid import reciprocal_rank_fusion


def test_recall_at_k_partial_and_full():
    assert recall_at_k(["a", "b", "c"], {"b"}, 5) == 1.0
    assert recall_at_k(["a", "b", "c"], {"b", "x"}, 5) == 0.5
    assert recall_at_k(["a", "b", "c"], {"z"}, 5) == 0.0
    # outside the cutoff doesn't count
    assert recall_at_k(["a", "b", "c", "g"], {"g"}, 3) == 0.0


def test_rr_at_k_rank_positions():
    assert rr_at_k(["a", "b", "c"], {"a"}, 10) == 1.0
    assert rr_at_k(["a", "b", "c"], {"b"}, 10) == 0.5
    assert rr_at_k(["a", "b", "c"], {"c"}, 10) == 1 / 3
    assert rr_at_k(["a", "b", "c"], {"z"}, 10) == 0.0


def test_dedup_before_cutoff():
    # duplicate 'a' collapses so 'b' stays within k=2
    assert rr_at_k(["a", "a", "b"], {"b"}, 2) == 0.5


def test_means():
    rl = [["a", "b"], ["c", "d"]]
    golds = [{"a"}, {"d"}]
    assert mean_recall_at_k(rl, golds, 5) == 1.0
    assert mean_rr_at_k(rl, golds, 5) == (1.0 + 0.5) / 2


def test_weighted_rrf_favours_vector():
    # bm25 ranks 'x' first (noise); vec ranks 'y' first (correct). Heavy vec weight flips the winner.
    bm25 = ["x", "y"]
    vec = ["y", "x"]
    flat = reciprocal_rank_fusion({"bm25": bm25, "vec": vec})
    # flat ties -> stable order keeps bm25's 'x' first
    assert flat[0][0] == "x"
    weighted = reciprocal_rank_fusion({"bm25": bm25, "vec": vec}, weights={"bm25": 1.0, "vec": 3.0})
    assert weighted[0][0] == "y"
