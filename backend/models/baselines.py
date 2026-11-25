"""Non-neural baselines B0-B6 for log-sequence anomaly detection.

All fit on fit-eligible (train-normal) sequences only. Lookups return binary predictions
(1 = anomaly); Isolation Forest and the n-gram LM return continuous anomaly scores (higher = more
anomalous) so they contribute full PR/ROC curves. Convention matches the LSTM detector.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest

Seq = Sequence[int]


class ExactSequenceLookup:
    """B0: anomaly iff the exact event sequence never occurred in training-normal."""

    def fit(self, seqs: Iterable[Seq], weight=None):
        self._seen = {tuple(s) for s in seqs}
        return self

    def predict(self, seqs: Iterable[Seq]) -> list[int]:
        return [int(tuple(s) not in self._seen) for s in seqs]


class MultisetLookup:
    """B1 (the bar): anomaly iff the event multiset (counts, order ignored) was never seen."""

    def fit(self, seqs: Iterable[Seq], weight=None):
        self._seen = {tuple(sorted(s)) for s in seqs}
        return self

    def predict(self, seqs: Iterable[Seq]) -> list[int]:
        return [int(tuple(sorted(s)) not in self._seen) for s in seqs]


class SetLookup:
    """B2: anomaly iff the set of distinct events was never seen as a whole."""

    def fit(self, seqs: Iterable[Seq], weight=None):
        self._seen = {tuple(sorted(set(s))) for s in seqs}
        return self

    def predict(self, seqs: Iterable[Seq]) -> list[int]:
        return [int(tuple(sorted(set(s))) not in self._seen) for s in seqs]


class LengthRule:
    """B3: anomaly iff the length is outside the training-normal length range."""

    def fit(self, seqs: Iterable[Seq], weight=None):
        lens = [len(s) for s in seqs]
        self._lo, self._hi = min(lens), max(lens)
        return self

    def predict(self, seqs: Iterable[Seq]) -> list[int]:
        return [int(not (self._lo <= len(s) <= self._hi)) for s in seqs]


class NGramMembership:
    """B4: anomaly iff the sequence contains an n-gram never seen in training-normal.

    Sequences are padded with PAD=0 at the front and an EOS=-1 at the end so that the first
    transition and the block-ending transition are modelled too.
    """

    def __init__(self, n: int = 2) -> None:
        self.n = n

    def _grams(self, s: Seq):
        pad = (0,) * (self.n - 1) + tuple(s) + (-1,)
        return zip(*(pad[i:] for i in range(self.n)), strict=False)

    def fit(self, seqs: Iterable[Seq], weight=None):
        self._seen = set()
        for s in seqs:
            self._seen.update(self._grams(s))
        return self

    def predict(self, seqs: Iterable[Seq]) -> list[int]:
        return [int(any(g not in self._seen for g in self._grams(s))) for s in seqs]


def count_features(seqs: Iterable[Seq], vocab_events: list[int]) -> np.ndarray:
    """Feature matrix: per-event counts (vocab order) + UNK count + log(length+1)."""
    index = {e: i for i, e in enumerate(vocab_events)}
    k = len(vocab_events)
    rows = []
    for s in seqs:
        v = np.zeros(k + 2)
        for e in s:
            j = index.get(e)
            if j is None:
                v[k] += 1  # UNK
            else:
                v[j] += 1
        v[k + 1] = np.log1p(len(s))
        rows.append(v)
    return np.asarray(rows)


class IsolationForestCounts:
    """B5: Isolation Forest on count features, fit on training-normal. Higher score = anomaly."""

    def __init__(self, vocab_events: list[int], seed: int = 0, n_estimators: int = 300) -> None:
        self.vocab_events = vocab_events
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=1)

    def fit(self, seqs: Iterable[Seq], weight=None):
        self.model.fit(count_features(seqs, self.vocab_events))
        return self

    def score(self, seqs: Iterable[Seq]) -> np.ndarray:
        # sklearn: higher score_samples = more normal; negate so higher = more anomalous.
        return -self.model.score_samples(count_features(seqs, self.vocab_events))


class NGramLM:
    """B6: add-alpha n-gram language model. Score = mean per-token negative log-prob (+EOS)."""

    def __init__(self, n: int = 2, alpha: float = 0.1) -> None:
        self.n = n
        self.alpha = alpha

    def _ctx_tok(self, s: Seq):
        pad = (0,) * (self.n - 1) + tuple(s) + (-1,)
        for i in range(self.n - 1, len(pad)):
            yield pad[i - self.n + 1 : i], pad[i]

    def fit(self, seqs: Iterable[Seq], weight=None):
        w = [1.0] * 10**9 if weight is None else list(weight)
        self._ctx = Counter()
        self._pair = Counter()
        self._vocab = set()
        for k, s in enumerate(seqs):
            wk = w[k] if weight is not None else 1.0
            for ctx, tok in self._ctx_tok(s):
                self._ctx[ctx] += wk
                self._pair[(ctx, tok)] += wk
                self._vocab.add(tok)
        self._v = len(self._vocab)
        return self

    def score(self, seqs: Iterable[Seq]) -> np.ndarray:
        out = []
        for s in seqs:
            nll, n = 0.0, 0
            for ctx, tok in self._ctx_tok(s):
                p = (self._pair[(ctx, tok)] + self.alpha) / (self._ctx[ctx] + self.alpha * self._v)
                nll += -np.log(p)
                n += 1
            out.append(nll / max(n, 1))
        return np.asarray(out)
