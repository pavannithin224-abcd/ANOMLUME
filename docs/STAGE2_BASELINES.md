# Stage 2.2 — Baseline results (measured, 2026-11-25)

Code: `backend/evaluation/{metrics,threshold,levels,registry}.py`, `backend/models/baselines.py`,
`scripts/run_baselines.py`. 90 tests pass (metrics validated against scikit-learn). Test evaluated
once per run, registry-enforced (`artifacts/experiments.sqlite`). Full table: `docs/BENCHMARKS.md`.

## Headline (HDFS test, all blocks)
| Baseline | What it uses | FPR | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| B1 multiset lookup | event counts, no order | 0.011% | 98.28% | **0.9895** | — (binary) |
| B0 exact-sequence lookup | full order | 1.633% | 99.94% | 0.7867 | — |
| B2 set lookup | which events present | 0.001% | 74.46% | 0.8534 | — |
| B6 2-gram LM | order (Markov) | grid | — | — | **0.7691 / ROC 0.9842** |
| B6 3-gram LM | order | grid | — | — | 0.7278 / ROC 0.9772 |
| B5 Isolation Forest | count vector | grid | — | — | **0.0878 / ROC 0.7503** |

## The two bars the LSTM must clear
1. **F1 / operating point: B1 multiset lookup, F1 0.9895** (12 FP, 58 FN on 115,012 test blocks). Order-free.
2. **Ranking: B6 2-gram LM, PR-AUC 0.7691 (ROC-AUC 0.9842).** A shallow Markov model already ranks very well; this is effectively a 1-step DeepLog without the neural net.

## Honest findings
- **Isolation Forest on count features is weak here: PR-AUC 0.0878.** The blueprint positioned it as the key classical comparison; measured, it is the worst ranker — count-vector density is a poor proxy for "unseen combination". We report this rather than bury it. (Its best grid F1 is 0.064.) We will still show it, and may add a one-class SVM / LOF note, but it is not a serious competitor on HDFS.
- **L1 (same counts, new order) is exactly where order models separate from count models:** B1 multiset recall_L1 = 0.00 by construction; n-gram recall_L1 rises 0.00 -> 0.07 -> 0.23 for n = 2/3/4. The LSTM's job is to beat the n-gram LM on L1 and on PR-AUC, not to "detect anomalies" in general (counting already does that).
- Threshold calibration is honest: val-target vs achieved val FPR vs test FPR track within ~0.05 pp across the grid (e.g. 2-gram LM target 0.10% -> val 0.0985% -> test 0.1317%).
- B0/B1 numbers reproduce the Stage-1 recon exactly through independent code (different module, different path) — cross-check passed.

## Decision implications
- LSTM success = (a) match or beat multiset F1 0.9895 at <= its FPR, AND/OR (b) beat 2-gram-LM PR-AUC 0.7691, AND (c) win on L1 recall at matched FPR. A neural model that only ties the 2-gram LM is a legitimate, reportable result and a sign HDFS is Markovian.
- Reinforces the Stage-2 recommendation: a second dataset where longer-range order matters (OpenStack/BGL) is where an LSTM can out-separate a 2-gram model. Decision deferred to after step 2.6.
