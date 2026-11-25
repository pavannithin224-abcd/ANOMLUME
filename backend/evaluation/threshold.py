"""Threshold selection from validation-NORMAL scores only.

Convention: a higher score is more anomalous; a block is flagged iff ``score >= tau``.
The chosen tau is the MOST SENSITIVE (smallest) threshold whose weighted false-positive rate on
the supplied normal scores does not exceed ``target_fpr``. This function deliberately accepts only
normal scores and a target, so test data cannot leak into threshold choice.
"""

from __future__ import annotations

import numpy as np


def threshold_for_fpr(normal_scores, target_fpr: float, weight=None) -> tuple[float, float]:
    """Return ``(tau, achieved_fpr)`` using normal scores alone.

    ``achieved_fpr`` is the weighted fraction of normals with ``score >= tau`` and is <= target.
    """
    s = np.asarray(normal_scores, dtype=float)
    w = np.ones_like(s) if weight is None else np.asarray(weight, dtype=float)
    total = w.sum()
    if total <= 0:
        return float("inf"), 0.0

    # Candidate thresholds: each distinct score (flagging >= that score) plus one just above the
    # maximum (flags nothing -> FPR 0). FPR is non-increasing as tau rises.
    uniq = np.unique(s)
    order = uniq[::-1]  # descending: most sensitive (lowest tau) first
    above_max = np.nextafter(uniq[-1], np.inf)
    best_tau, best_fpr = above_max, 0.0
    # Walk from the highest tau (FPR small) downward, keep the lowest tau still within target.
    for tau in order:  # ascending FPR as tau decreases
        fpr = w[s >= tau].sum() / total
        if fpr <= target_fpr:
            best_tau, best_fpr = float(tau), float(fpr)
        else:
            break
    return best_tau, best_fpr
