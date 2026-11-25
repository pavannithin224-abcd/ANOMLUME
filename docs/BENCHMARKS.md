# ANOMLUME Benchmarks — Baselines (Stage 2.2)

HDFS v1, split digest `6b90f8f2f67b6ba0`, vocab size 21 (19 real events). Fit on fit-eligible (train-normal) only. Test evaluated once (registry-enforced).

## Binary lookups — test (all blocks)

| Baseline | FPR | Recall | Precision | F1 | FP | FN | recall L1 | recall L2 | recall L3 |
|---|---|---|---|---|---|---|---|---|---|
| B0_exact_sequence | 1.6329% | 0.9994 | 0.6486 | 0.7867 | 1823 | 2 | 1.00 | 1.00 | 1.00 |
| B1_multiset | 0.0107% | 0.9828 | 0.9964 | 0.9895 | 12 | 58 | 0.00 | 1.00 | 1.00 |
| B2_set | 0.0009% | 0.7446 | 0.9996 | 0.8534 | 1 | 860 | 0.00 | 0.69 | 1.00 |
| B3_length | 0.0009% | 0.3781 | 0.9992 | 0.5486 | 1 | 2094 | 0.00 | 0.25 | 0.84 |
| B4_2gram | 0.0027% | 0.4004 | 0.9978 | 0.5714 | 3 | 2019 | 0.00 | 0.23 | 1.00 |
| B4_3gram | 0.0143% | 0.5489 | 0.9914 | 0.7066 | 16 | 1519 | 0.07 | 0.43 | 1.00 |
| B4_4gram | 0.0430% | 0.5949 | 0.9766 | 0.7394 | 48 | 1364 | 0.23 | 0.48 | 1.00 |

## Continuous models — ranking (test) and FPR grid

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| B5_isoforest | 0.0878 | 0.7503 |
| B6_2gram_lm | 0.7691 | 0.9842 |
| B6_3gram_lm | 0.7278 | 0.9772 |

### B5_isoforest — threshold from val-normal

| target FPR | val FPR | test FPR | recall | precision | F1 |
|---|---|---|---|---|---|
| 0.0100% | 0.0072% | 0.0143% | 0.0021 | 0.3043 | 0.0041 |
| 0.0500% | 0.0125% | 0.0287% | 0.0024 | 0.2000 | 0.0047 |
| 0.1000% | 0.0125% | 0.0287% | 0.0024 | 0.2000 | 0.0047 |
| 0.5000% | 0.2920% | 0.3054% | 0.0318 | 0.2388 | 0.0561 |
| 1.0000% | 0.7990% | 0.8420% | 0.0425 | 0.1320 | 0.0643 |

### B6_2gram_lm — threshold from val-normal

| target FPR | val FPR | test FPR | recall | precision | F1 |
|---|---|---|---|---|---|
| 0.0100% | 0.0072% | 0.0054% | 0.4030 | 0.9956 | 0.5738 |
| 0.0500% | 0.0484% | 0.0600% | 0.4544 | 0.9580 | 0.6164 |
| 0.1000% | 0.0985% | 0.1317% | 0.4924 | 0.9186 | 0.6411 |
| 0.5000% | 0.4980% | 0.5553% | 0.6293 | 0.7736 | 0.6941 |
| 1.0000% | 0.9996% | 1.0121% | 0.6920 | 0.6734 | 0.6826 |

### B6_3gram_lm — threshold from val-normal

| target FPR | val FPR | test FPR | recall | precision | F1 |
|---|---|---|---|---|---|
| 0.0100% | 0.0072% | 0.0063% | 0.4084 | 0.9949 | 0.5791 |
| 0.0500% | 0.0484% | 0.0573% | 0.4226 | 0.9570 | 0.5863 |
| 0.1000% | 0.0985% | 0.1200% | 0.4393 | 0.9169 | 0.5940 |
| 0.5000% | 0.4998% | 0.5025% | 0.5756 | 0.7755 | 0.6608 |
| 1.0000% | 0.9996% | 0.9548% | 0.6071 | 0.6572 | 0.6312 |

L1 = same counts/new order, L2 = known events/new counts, L3 = unseen event. B1 (multiset) is the bar the LSTM must beat.
