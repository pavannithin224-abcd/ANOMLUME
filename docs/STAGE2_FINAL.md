# ANOMLUME Stage 2.6 — Final test evaluation

Frozen config h64_l2 (3 seeds), aggregation max-NLL, headline seed lstm_h64_l2_s42. Split digest 6b90f8f2f67b6ba0. Test evaluated once (registry-enforced).

**LSTM test PR-AUC = 0.9520 +/- 0.0038** (headline 0.9490, unique-seq 0.7929, ROC-AUC 0.9985).

Bar: multiset (count) lookup F1 0.9895 at FPR 0.0107% (FP 12, FN 58); 2-gram LM test PR-AUC 0.7691.

## LSTM operating points (headline seed; thresholds from val-normal)

| target FPR | eval FPR | recall | precision | F1 | L1 recall | L2 recall | L3 recall |
|---|---|---|---|---|---|---|---|
| 0.0100% | 0.0036% | 0.2723 | 0.9957 | 0.4277 | 0.000 | 0.256 | 0.347 |
| 0.0500% | 0.0403% | 0.5266 | 0.9752 | 0.6839 | 0.125 | 0.405 | 0.966 |
| 0.1000% | 0.0887% | 0.6849 | 0.9588 | 0.7990 | 0.161 | 0.606 | 0.987 |
| 0.5000% | 0.4971% | 0.9480 | 0.8519 | 0.8974 | 1.000 | 0.932 | 0.997 |
| 1.0000% | 0.9575% | 0.9554 | 0.7506 | 0.8407 | 1.000 | 0.941 | 1.000 |

## Head-to-head at the multiset lookup's FPR (0.0107%)

LSTM: F1 0.4277, recall 0.2723, precision 0.9957 (FP 4, FN 2450).
McNemar LSTM vs multiset: b=12 (LSTM right, lookup wrong), c=2396 (reverse), p=0.
L1 recall (same counts, new order) at this point: 0.0.

## Bootstrap and verdict

Headline seed PR-AUC 0.9490, 95% bootstrap CI [0.9435, 0.9540] (1000 resamples).

### Honest verdict (test)
- **Best ranker:** the LSTM (test PR-AUC 0.9520 +/- 0.0038, ROC-AUC 0.9985) beats every baseline on
  ranking — 2-gram LM 0.7691, Isolation Forest 0.0878.
- **But counting wins the operating point:** the multiset (event-count) lookup gets F1 0.9895 at
  0.0107% FPR (FP 12, FN 58). The LSTM cannot match this: at the same strict FPR it manages F1 0.43
  (recall 0.27). McNemar at that point is decisive for the lookup (b=12 LSTM-only-right vs c=2396
  lookup-only-right, p~0).
- **Why:** 98.3% of HDFS test anomalies are count/novelty anomalies (levels L2+L3), which a lookup
  flags perfectly at near-zero FPR. The LSTM's smooth probability scores need a high threshold to
  reach that precision, which sacrifices recall.
- **What the LSTM uniquely adds:** level-L1 anomalies (same event counts, new order). The LSTM
  reaches L1 recall 1.0 (at ~0.5% FPR) where the count lookup is structurally blind (L1 recall 0.0
  at any threshold). That is genuine order-detection — but HDFS has only 56 L1 test anomalies, too
  few to move the headline F1.

### Conclusion
On HDFS, a count lookup is the pragmatic winner; the LSTM demonstrably learns sequence order
(ranking + L1) but this dataset barely rewards it. This is the textbook motivation to add a second
dataset where order carries more signal (OpenStack / BGL) before claiming the sequence model's
advantage. All claims above are measured on a once-only test evaluation; no number was tuned on test.
