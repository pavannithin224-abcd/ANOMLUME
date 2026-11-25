"""Evaluation metrics with sample weights and the pieces scikit-learn does not provide.

Standard curve/threshold metrics (precision, recall, F1, PR-AUC = average precision, ROC-AUC) are
delegated to scikit-learn with ``sample_weight`` so that the all-blocks view (weight 1 per block or
multiplicities) and the unique-sequence view (weight 1 per distinct sequence) share one code path.
recall@FPR, bootstrap CIs and the McNemar paired test are implemented here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from backend.evaluation.threshold import threshold_for_fpr


def binary_metrics(y_true, y_pred, weight=None) -> dict:
    """Weighted confusion counts and precision/recall/F1/FPR. 1 = anomaly (positive)."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    tp = w[y & p].sum()
    fp = w[~y & p].sum()
    fn = w[y & ~p].sum()
    tn = w[~y & ~p].sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def ranking_metrics(y_true, score, weight=None) -> dict:
    """Weighted PR-AUC (average precision) and ROC-AUC via scikit-learn."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    w = None if weight is None else np.asarray(weight, dtype=float)
    if len(np.unique(y)) < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {
        "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
        "roc_auc": float(roc_auc_score(y, s, sample_weight=w)),
    }


def prf(y_true, y_pred, weight=None) -> tuple[float, float, float]:
    """Precision, recall, F1 for the positive class (thin sklearn wrapper, weighted)."""
    w = None if weight is None else np.asarray(weight, dtype=float)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, sample_weight=w, zero_division=0
    )
    return float(p[0]), float(r[0]), float(f[0])


def recall_at_fpr(
    val_normal_scores, test_y, test_score, target_fpr: float, val_weight=None, test_weight=None
) -> dict:
    """Pick tau on val-normal at ``target_fpr``, then score the test set at that tau."""
    tau, val_fpr = threshold_for_fpr(val_normal_scores, target_fpr, weight=val_weight)
    pred = (np.asarray(test_score, dtype=float) >= tau).astype(int)
    bm = binary_metrics(test_y, pred, weight=test_weight)
    return {"threshold": tau, "val_fpr": val_fpr, **bm}


def bootstrap_ci(
    fn: Callable, arrays: Sequence, n: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``fn(*arrays)`` by resampling rows with replacement."""
    arrs = [np.asarray(a) for a in arrays]
    m = len(arrs[0])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        v = fn(*(a[idx] for a in arrs))
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mcnemar(discordant_a_right: int, discordant_b_right: int) -> dict:
    """Exact McNemar test on discordant pairs (b = A right & B wrong, c = the reverse)."""
    b, c = int(discordant_a_right), int(discordant_b_right)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    p = binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    return {"b": b, "c": c, "p_value": float(min(1.0, p))}
