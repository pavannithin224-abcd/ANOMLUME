"""Tests for evaluation metrics, threshold selection and novelty levels.

Correctness strategy: validate our weighted metrics against scikit-learn on random data
(sklearn is a dependency already); unit-test the pieces sklearn does not provide
(recall@FPR, val-only threshold with tie handling, bootstrap, McNemar, novelty levels).
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.evaluation import metrics as M
from backend.evaluation.levels import NoveltyLeveler
from backend.evaluation.threshold import threshold_for_fpr


# --------------------------------------------------------------- binary metrics
def test_binary_counts_and_rates():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    pred = np.array([1, 1, 0, 1, 0, 0, 0])
    r = M.binary_metrics(y, pred)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["fpr"] == pytest.approx(1 / 4)
    assert r["f1"] == pytest.approx(f1_score(y, pred))


def test_binary_metrics_match_sklearn_weighted():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    pred = rng.integers(0, 2, 500)
    w = rng.integers(1, 9, 500).astype(float)
    r = M.binary_metrics(y, pred, weight=w)
    assert r["precision"] == pytest.approx(precision_score(y, pred, sample_weight=w))
    assert r["recall"] == pytest.approx(recall_score(y, pred, sample_weight=w))
    assert r["f1"] == pytest.approx(f1_score(y, pred, sample_weight=w))


def test_binary_metrics_degenerate_no_positives_or_no_preds():
    y = np.zeros(5, dtype=int)
    r = M.binary_metrics(y, np.zeros(5, dtype=int))
    assert r["recall"] == 0.0 and r["precision"] == 0.0 and r["f1"] == 0.0 and r["fpr"] == 0.0


# --------------------------------------------------------------- ranking metrics
def test_ranking_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    s = rng.normal(size=800) + y * 0.7  # separable-ish
    r = M.ranking_metrics(y, s)
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, s))
    assert r["roc_auc"] == pytest.approx(roc_auc_score(y, s))


def test_ranking_matches_sklearn_weighted_and_with_ties():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 600)
    s = rng.integers(0, 5, 600).astype(float)  # many ties
    w = rng.integers(1, 7, 600).astype(float)
    r = M.ranking_metrics(y, s, weight=w)
    assert r["roc_auc"] == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, s, sample_weight=w))


# --------------------------------------------------------------- threshold (val-normal only)
def test_threshold_picks_most_sensitive_point_within_fpr():
    normal = np.array([0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9])  # 10 normals
    tau, fpr = threshold_for_fpr(normal, target_fpr=0.1)  # allow 1/10
    # flagging score >= 9 catches exactly the one normal at 9 -> FPR 0.1, most sensitive such tau
    assert tau == pytest.approx(9.0)
    assert fpr == pytest.approx(0.1)


def test_threshold_handles_ties_by_going_above_them():
    normal = np.array([5, 5, 5, 5, 5, 1, 2, 3, 4, 0])  # five tied at the top
    tau, fpr = threshold_for_fpr(normal, target_fpr=0.1)  # 0.5 worth is tied at 5
    assert fpr == 0.0  # cannot flag any of the tied 5s without 50% FPR, so threshold goes above
    assert tau > 5


def test_threshold_zero_target_flags_nothing():
    normal = np.arange(100.0)
    tau, fpr = threshold_for_fpr(normal, target_fpr=0.0)
    assert fpr == 0.0 and tau > normal.max()


def test_threshold_weighted():
    normal = np.array([0.0, 1, 2, 3])
    w = np.array([7.0, 1, 1, 1])  # total 10; heavy weight on the LOWEST score (never flagged)
    tau, fpr = threshold_for_fpr(normal, 0.1, weight=w)  # flag >=3 -> only the 3 (weight 1) = 0.1
    assert tau == pytest.approx(3.0) and fpr == pytest.approx(0.1)


def test_threshold_never_sees_test_scores_signature():
    import inspect

    params = set(inspect.signature(threshold_for_fpr).parameters)
    assert params == {"normal_scores", "target_fpr", "weight"}


def test_recall_at_fpr_uses_val_threshold_on_test():
    val_normal = np.arange(100.0)
    test_y = np.array([0, 0, 1, 1, 1])
    test_s = np.array([10.0, 50, 98, 99, 30])
    out = M.recall_at_fpr(val_normal, test_y, test_s, target_fpr=0.01)
    # threshold from val-normal at 1% -> tau 99 (only the top normal). test anomalies >=99: one (99)
    assert out["threshold"] == pytest.approx(99.0)
    assert out["val_fpr"] == pytest.approx(0.01)
    assert out["recall"] == pytest.approx(1 / 3)


# --------------------------------------------------------------- bootstrap + mcnemar
def test_bootstrap_reproducible_and_brackets_point():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    s = rng.normal(size=400) + y
    point = M.ranking_metrics(y, s)["roc_auc"]
    lo, hi = M.bootstrap_ci(
        lambda yy, ss: M.ranking_metrics(yy, ss)["roc_auc"], (y, s), n=200, seed=7
    )
    lo2, hi2 = M.bootstrap_ci(
        lambda yy, ss: M.ranking_metrics(yy, ss)["roc_auc"], (y, s), n=200, seed=7
    )
    assert (lo, hi) == (lo2, hi2)  # seeded
    assert lo <= point <= hi


def test_mcnemar_symmetric_and_significant():
    # A correct where B wrong on 30 cases, reverse on 5 -> significant
    b, c = 30, 5
    r = M.mcnemar(discordant_a_right=b, discordant_b_right=c)
    assert r["b"] == 30 and r["c"] == 5
    assert r["p_value"] < 0.001
    r2 = M.mcnemar(discordant_a_right=5, discordant_b_right=30)
    assert r2["p_value"] == pytest.approx(r["p_value"])  # symmetric
    assert M.mcnemar(0, 0)["p_value"] == 1.0


# --------------------------------------------------------------- novelty levels
def test_novelty_levels_partition():
    fit = [(2, 3, 4), (2, 3, 4, 5)]  # known events {2,3,4,5}
    lv = NoveltyLeveler(fit)
    assert lv.level((2, 3, 4)) == 0  # exact
    assert lv.level((3, 2, 4)) == 1  # same multiset, new order
    assert lv.level((2, 3, 4, 4)) == 2  # known events, new counts
    assert lv.level((2, 3, 9)) == 3  # unseen event 9
    assert lv.level((2, 4, 3)) == 1


def test_novelty_levels_vectorized_matches_scalar():
    fit = [(2, 3, 4), (2, 3, 4, 5), (2, 2, 3)]
    lv = NoveltyLeveler(fit)
    seqs = [(2, 3, 4), (4, 3, 2), (2, 2, 2), (5, 9), (2, 3, 4, 5)]
    assert lv.levels(seqs) == [lv.level(s) for s in seqs]


def test_novelty_level_counts_reproduce_recon_numbers_on_toy():
    fit = [(2, 3, 4)] * 3 + [(2, 3, 5)]
    lv = NoveltyLeveler(fit)
    # 1 exact, 1 reorder, 1 new-count, 1 unseen
    assert lv.levels([(2, 3, 4), (3, 4, 2), (2, 3, 4, 4), (2, 3, 7)]) == [0, 1, 2, 3]
