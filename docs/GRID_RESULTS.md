# LSTM Grid — val results (test untouched)

Split digest 6b90f8f2f67b6ba0. Selection: best val PR-AUC (all blocks), tie-break fewer params. Baselines to beat: 2-gram LM PR-AUC 0.7691; multiset lookup F1 0.9895.

| run | hidden | layers | seed | params | epochs | val NLL | best agg | val PR-AUC | val ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| lstm_h64_l2_s43 | 64 | 2 | 43 | 69,527 | 37 | 0.2685 | max | 0.9550 | 0.9987 |
| lstm_h128_l2_s42 | 128 | 2 | 42 | 235,863 | 25 | 0.2608 | max | 0.9512 | 0.9986 |
| lstm_h64_l2_s42 | 64 | 2 | 42 | 69,527 | 38 | 0.2678 | max | 0.9486 | 0.9985 |
| lstm_h128_l1_s42 | 128 | 1 | 42 | 103,767 | 25 | 0.2682 | max | 0.9467 | 0.9984 |
| lstm_h128_l2_s43 | 128 | 2 | 43 | 235,863 | 16 | 0.2722 | max | 0.9466 | 0.9987 |
| lstm_h64_l2_s44 | 64 | 2 | 44 | 69,527 | 36 | 0.2649 | max | 0.9446 | 0.9989 |
| lstm_h128_l2_s44 | 128 | 2 | 44 | 235,863 | 36 | 0.2548 | max | 0.9444 | 0.9983 |
| lstm_h128_l1_s43 | 128 | 1 | 43 | 103,767 | 37 | 0.2624 | max | 0.9438 | 0.9984 |
| lstm_h128_l1_s44 | 128 | 1 | 44 | 103,767 | 36 | 0.2613 | max | 0.9413 | 0.9982 |
| lstm_h64_l1_s44 | 64 | 1 | 44 | 36,247 | 22 | 0.2875 | max | 0.9337 | 0.9984 |
| lstm_h64_l1_s43 | 64 | 1 | 43 | 36,247 | 37 | 0.2743 | max | 0.9301 | 0.9984 |
| lstm_h64_l1_s42 | 64 | 1 | 42 | 36,247 | 39 | 0.2688 | max | 0.9118 | 0.9982 |

Selected (val): lstm_h64_l2_s43 - best agg max, val PR-AUC 0.9550. Frozen for the single test evaluation at step 2.6.
