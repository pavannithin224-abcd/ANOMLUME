"""Helpers for the single final evaluation: unique weighting, per-level slices, paired McNemar.

Kept separate from the run script so they are unit-tested before the one test-set pass.
"""

from __future__ import annotations

import numpy as np

from backend.evaluation.metrics import mcnemar


def unique_weights(seqs, labels) -> np.ndarray:
    """Weight 1.0 for the first occurrence of each distinct (sequence, label), else 0.0."""
    seen: set = set()
    w = np.zeros(len(seqs))
    for i, (s, y) in enumerate(zip(seqs, labels, strict=True)):
        key = (tuple(s), int(y))
        if key not in seen:
            seen.add(key)
            w[i] = 1.0
    return w


def correctness_mcnemar(y, pred_a, pred_b) -> dict:
    """Paired McNemar on prediction correctness (b = A right & B wrong, c = reverse)."""
    y = np.asarray(y)
    ca = np.asarray(pred_a) == y
    cb = np.asarray(pred_b) == y
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    return mcnemar(b, c)


def per_level_metrics(y, pred, levels, weight=None) -> dict:
    """For each novelty level: anomaly recall and normal FPR (weighted counts)."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    levels = np.asarray(levels)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    out: dict = {}
    for lvl in sorted(set(levels.tolist())):
        m = levels == lvl
        a = m & (y == 1)
        n = m & (y == 0)
        wa = w[a].sum()
        wn = w[n].sum()
        out[int(lvl)] = {
            "n_anom": float(wa),
            "recall_anom": float(w[a & (pred == 1)].sum() / wa) if wa else None,
            "n_norm": float(wn),
            "fpr_norm": float(w[n & (pred == 1)].sum() / wn) if wn else None,
        }
    return out
