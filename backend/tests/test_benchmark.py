"""Tests for the final-evaluation helpers (operating points, levels, unique weighting, McNemar)."""

from __future__ import annotations

import numpy as np

from backend.evaluation.benchmark import (
    correctness_mcnemar,
    per_level_metrics,
    unique_weights,
)


def test_unique_weights_one_per_distinct_seq_label():
    seqs = [(2, 3), (2, 3), (2, 4), (2, 3)]
    labels = [0, 0, 1, 1]
    w = unique_weights(seqs, labels)
    # (2,3,label0) appears at idx0,1 -> only idx0 weighted; (2,4,1) idx2; (2,3,1) idx3 distinct label
    assert w.tolist() == [1.0, 0.0, 1.0, 1.0]
    assert w.sum() == 3


def test_correctness_mcnemar_counts_discordant():
    y = np.array([1, 1, 1, 0, 0])
    a = np.array([1, 1, 0, 0, 0])  # correct on 0,1,3,4 ; wrong on 2
    b = np.array([1, 0, 0, 0, 1])  # correct on 0,3 ; wrong on 1,2,4
    r = correctness_mcnemar(y, a, b)
    # a-right&b-wrong: idx1 (a right, b wrong), idx4 (a right, b wrong) -> 2 ; b-right&a-wrong: none
    assert r["b"] == 2 and r["c"] == 0


def test_per_level_metrics_recall_and_fpr():
    y = np.array([1, 1, 1, 0, 0, 0])
    pred = np.array([1, 0, 1, 0, 1, 0])
    levels = np.array([3, 3, 2, 1, 1, 2])
    out = per_level_metrics(y, pred, levels)
    # level3: anomalies idx0,1 -> recall 1/2 ; level2: anomaly idx2 recall 1/1, normal idx5 fpr 0/1
    assert out[3]["n_anom"] == 2 and out[3]["recall_anom"] == 0.5
    assert out[2]["n_anom"] == 1 and out[2]["recall_anom"] == 1.0
    assert out[1]["n_norm"] == 2 and out[1]["fpr_norm"] == 0.5


def test_per_level_weighted():
    y = np.array([1, 1])
    pred = np.array([1, 0])
    levels = np.array([2, 2])
    w = np.array([1.0, 0.0])  # second block de-weighted (duplicate)
    out = per_level_metrics(y, pred, levels, weight=w)
    assert out[2]["recall_anom"] == 1.0  # only the weighted (caught) one counts
