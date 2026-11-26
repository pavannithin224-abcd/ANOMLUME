# Model Card — ANOMLUME LSTM log-sequence anomaly detector

## Overview
A DeepLog-style LSTM language model over log event-template sequences. It predicts the next event
from the left context; the per-event negative log-probability S_t = -log P(e_t | e_<t) is the
anomaly signal, aggregated to a block score (max NLL works best). Trained on NORMAL sequences only.

- Architecture: Embedding(64) → LSTM(2 layers × 64 hidden) → Linear over the event vocabulary
  (+ BOS/EOS). ~69.5k parameters. CPU only.
- Frozen model: `artifacts/runs/lstm_h64_l2_s42` (config h64_l2, headline/median-val seed; two
  further seeds s43/s44 characterise variance).
- Training: cross-entropy, Adam 1e-3, dropout 0.2, grad-clip 1.0, early stopping on validation-NORMAL
  NLL. Trained on the 11,746 DISTINCT fit-eligible sequences with multiplicity weights — identical
  objective to all 390,756 training blocks (verified by loss + gradient equivalence tests), ~1000×
  cheaper.

## Intended use
Rank/triage candidate anomalous log blocks and, via the per-event scorer, show WHY a block was
flagged (context, actual next event, top-5 predictions, P(actual), NLL, threshold). It is a
detection/ranking aid, not an autonomous decision-maker. The optional LLM layer only explains
retrieved evidence; it never decides anomalies and never runs commands.

## Data
HDFS v1 (LogHub). Block-level, leakage-safe splits (seed 42, 70/10/20 stratified); vocabulary built
from train-normal only; events unseen in training map to UNK. See DATA_CARD.md. Split digest
`6b90f8f2f67b6ba0`.

## Metrics (test, evaluated once)
- Ranking: **PR-AUC 0.9520 ± 0.0038** (3 seeds; headline 0.949, 95% CI [0.9435, 0.9540]),
  ROC-AUC 0.9985. Best ranker vs all baselines (2-gram LM 0.769, Isolation Forest 0.088).
- Operating point: at the count-lookup's FPR (0.0107%) the LSTM reaches only F1 0.43 (recall 0.27);
  the multiset count lookup is far stronger there (F1 0.9895).
- Per novelty level (at ~0.5% FPR): L1 (same counts, new order) recall → 1.0 — the count lookup is
  structurally blind here (L1 recall 0.0 at any threshold); L2/L3 (count/novelty) ≈ 0.93–1.0.

## Limitations and honest assessment
- **On HDFS, a count lookup beats this model at a usable operating point.** HDFS anomalies are 98%+
  count/novelty anomalies, which counting flags at near-zero FPR. Do not present the LSTM as the best
  HDFS detector — present it as the best ranker and the only method that catches order-only (L1)
  anomalies.
- Single dataset: HDFS barely rewards order, so these numbers understate what sequence modelling can
  do where order matters. A second dataset (OpenStack/BGL) is needed before claiming a general
  sequence-modelling advantage.
- Recall ceiling 99.94%: 2 test anomalies are byte-identical to normal sequences (label noise).
- Label granularity is block-level; per-event "which event was wrong" is an explanation aid, not a
  validated per-event detector.
- CPU inference; not tuned for streaming/latency. Thresholds are calibrated on validation-normal and
  must be recalibrated per deployment distribution.

## Reproducibility
Seeded end to end; split digest + vocab hash + git commit recorded per run in
`artifacts/experiments.sqlite`; checkpoints under `artifacts/runs/`. Test evaluated exactly once
(registry-enforced). Baselines and metrics validated against scikit-learn.
