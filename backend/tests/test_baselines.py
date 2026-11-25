"""Tests for non-neural baselines B0-B6. All fit on fit-eligible sequences only."""

from __future__ import annotations

import numpy as np

from backend.models.baselines import (
    ExactSequenceLookup,
    IsolationForestCounts,
    LengthRule,
    MultisetLookup,
    NGramLM,
    NGramMembership,
    SetLookup,
    count_features,
)

FIT = [(2, 3, 4, 5), (2, 3, 4, 5), (2, 3, 6, 5), (2, 3, 4, 4, 5)]


def test_exact_sequence_lookup():
    m = ExactSequenceLookup().fit(FIT)
    assert m.predict([(2, 3, 4, 5)]) == [0]  # seen
    assert m.predict([(5, 4, 3, 2)]) == [1]  # unseen order
    assert m.predict([(2, 3, 6, 5)]) == [0]


def test_multiset_lookup_ignores_order():
    m = MultisetLookup().fit(FIT)
    assert m.predict([(5, 4, 3, 2)]) == [0]  # same counts as a training seq -> normal
    assert m.predict([(2, 3, 4, 4, 5)]) == [0]
    assert m.predict([(2, 3, 4)]) == [1]  # different counts


def test_set_lookup():
    m = SetLookup().fit(FIT)
    assert m.predict([(2, 3, 4, 4, 4, 5)]) == [0]  # same event set {2,3,4,5}
    assert m.predict([(2, 3, 5)]) == [1]  # set {2,3,5} never seen alone


def test_length_rule():
    m = LengthRule().fit(FIT)  # lengths 4 and 5
    assert m.predict([(2, 3, 4, 5)]) == [0]
    assert m.predict([(2,)]) == [1]
    assert m.predict([tuple(range(10))]) == [1]


def test_ngram_membership_flags_unseen_transition():
    m = NGramMembership(n=2).fit(FIT)
    assert m.predict([(2, 3, 4, 5)]) == [0]
    assert m.predict([(2, 5, 3, 4)]) == [1]  # 2->5 never seen


def test_count_features_shape_and_unk():
    vocab_events = [2, 3, 4, 5, 6]
    X = count_features([(2, 3, 4, 5), (2, 2, 99)], vocab_events)
    assert X.shape == (2, len(vocab_events) + 2)  # per-event counts + UNK count + log length
    assert X[0, 0] == 1 and X[1, 0] == 2  # count of event 2
    assert X[1, -2] == 1  # one UNK (event 99 not in vocab)


def test_isolation_forest_scores_and_is_deterministic():
    rng = np.random.default_rng(0)
    fit = [tuple(rng.integers(2, 7, rng.integers(4, 8))) for _ in range(200)]
    vocab = [2, 3, 4, 5, 6]
    a = IsolationForestCounts(vocab, seed=0, n_estimators=50).fit(fit)
    b = IsolationForestCounts(vocab, seed=0, n_estimators=50).fit(fit)
    q = [(2, 3, 4), (2,) * 30, (99, 99, 99)]
    sa, sb = a.score(q), b.score(q)
    assert np.allclose(sa, sb)  # seeded
    assert len(sa) == 3
    # an all-UNK / extreme-length block should score more anomalous than a typical one
    typical = a.score([tuple(rng.integers(2, 7, 6))])[0]
    assert a.score([(2,) * 30])[0] > typical


def test_ngram_lm_scores_higher_for_unseen():
    m = NGramLM(n=2, alpha=0.1).fit(FIT)
    normal = m.score([(2, 3, 4, 5)])[0]
    weird = m.score([(5, 2, 6, 3)])[0]
    assert weird > normal  # mean negative-log-prob larger for the odd sequence


def test_baselines_accept_weights_for_fit():
    # multiplicity weights must not change a membership decision (set-based)
    m = MultisetLookup().fit(FIT, weight=[10, 1, 1, 1])
    assert m.predict([(5, 4, 3, 2)]) == [0]
