"""Retrieval ranking metrics over label sequences (label = (doc_id, section))."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def dedup_preserve(labels: Sequence[Hashable]) -> list[Hashable]:
    return list(dict.fromkeys(labels))


def recall_at_k(ranked: Sequence[Hashable], gold: set, k: int) -> float:
    if not gold:
        return 0.0
    top = set(dedup_preserve(ranked)[:k])
    return len(top & gold) / len(gold)


def rr_at_k(ranked: Sequence[Hashable], gold: set, k: int) -> float:
    for i, lab in enumerate(dedup_preserve(ranked)[:k], start=1):
        if lab in gold:
            return 1.0 / i
    return 0.0


def mean_recall_at_k(
    ranked_lists: Sequence[Sequence[Hashable]], golds: Sequence[set], k: int
) -> float:
    return sum(recall_at_k(r, g, k) for r, g in zip(ranked_lists, golds)) / max(len(golds), 1)


def mean_rr_at_k(ranked_lists: Sequence[Sequence[Hashable]], golds: Sequence[set], k: int) -> float:
    return sum(rr_at_k(r, g, k) for r, g in zip(ranked_lists, golds)) / max(len(golds), 1)
