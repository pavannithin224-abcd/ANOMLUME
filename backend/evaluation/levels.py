"""Novelty levels of a sequence relative to the fit-eligible (train-normal) population.

L0 exact sequence was seen in training.
L1 same multiset of events (counts), but an order never seen as an exact training sequence.
L2 all events are known in training, but the event counts form a combination never seen.
L3 the sequence contains at least one event never seen in any training-normal block.

The levels partition every sequence (exactly one applies) and are computed only from fit-eligible
sequences, so a high level is a genuine novelty signal, not leakage.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class NoveltyLeveler:
    def __init__(self, fit_sequences: Iterable[Sequence[int]]) -> None:
        self._seqs: set[tuple[int, ...]] = set()
        self._multisets: set[tuple[int, ...]] = set()
        self._events: set[int] = set()
        for s in fit_sequences:
            t = tuple(s)
            self._seqs.add(t)
            self._multisets.add(tuple(sorted(t)))
            self._events.update(t)

    def level(self, seq: Sequence[int]) -> int:
        t = tuple(seq)
        if t in self._seqs:
            return 0
        if tuple(sorted(t)) in self._multisets:
            return 1
        if all(e in self._events for e in t):
            return 2
        return 3

    def levels(self, seqs: Iterable[Sequence[int]]) -> list[int]:
        return [self.level(s) for s in seqs]
