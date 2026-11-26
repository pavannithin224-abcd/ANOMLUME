# Stage 2.7 — Ordered-vs-shuffled ablation (the "does order matter" test)

Same frozen config (h64_l2, seed 42, max-NLL), trained on fit-eligible sequences with their token
ORDER shuffled (seeded per-sequence permutation), then scored on ordered VAL. If the LSTM's value is
sequence order, shuffling training order should destroy exactly the order-dependent detection (L1).

| | PR-AUC | ROC-AUC | L1 recall @0.5% FPR | L2 recall @0.5% | L3 recall @0.5% |
|---|---|---|---|---|---|
| **Ordered (s42)** | 0.9486 | 0.9985 | **1.00** | 0.936 | 0.995 |
| **Shuffled** | 0.7342 | 0.9226 | **0.00** | 0.55 | 1.00 |
| delta | −0.2144 | −0.076 | −1.00 | −0.39 | ~0 |

## Interpretation (conclusive)
- Destroying training order collapses PR-AUC 0.949 → 0.734 and **L1 recall 1.0 → 0.0 at every
  operating point.** The LSTM's ability to flag "same events, wrong order" blocks comes *entirely*
  from learning order — it is not a frequency artifact.
- L3 (contains an unseen event) is unaffected (~0.99 both) — that is novelty detection, independent
  of order, so shuffling does not touch it. This is the expected control and it holds.
- L2 (known events, new counts) drops partially (0.94 → 0.55): counts are partly carried through
  order statistics, so some is lost but not all.

## Why this matters
It is the direct, honest evidence for the project's core claim ("the model learns event sequences").
Combined with Stage 2.6: the LSTM provably learns order (ablation) and is the best ranker
(PR-AUC 0.952), but HDFS has too few order-only (L1) anomalies for that to beat a count lookup at the
headline operating point — which is precisely why a second dataset where order matters is the right
next step, not a bigger model.
