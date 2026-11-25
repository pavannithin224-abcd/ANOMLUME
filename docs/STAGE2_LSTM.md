# Stage 2.4-2.5 — LSTM model and first training signal

Code: `backend/models/{dataset,lstm,train,detector}.py` (98 tests). Full-prefix LSTM LM with BOS/EOS,
trained on deduplicated sequences with multiplicity weights (objective == all duplicated blocks,
verified by loss+gradient tests). `fast_block_scores` gives vectorized aggregations for the grid.

## First real training (sanity, VAL only — test untouched)
Config: full-prefix, emb 64, hidden 128, 1 layer, dropout 0.2, Adam 1e-3, 15 epochs (hit the cap,
still improving), best val-normal NLL 0.2897, 746 s (most of it the old slow scorer, now replaced).

Val ranking by block-score aggregation:
| aggregation | val PR-AUC | val ROC-AUC |
|---|---|---|
| **max NLL** | **0.9440** | 0.9985 |
| mean_top3 | 0.8979 | 0.9976 |
| mean | 0.8706 | 0.9945 |
| sum | 0.6809 | 0.9852 |
| miss_top3 (DeepLog discrete rule) | 0.4494 | 0.9577 |
| miss_top1 | 0.2072 | 0.7700 |

Reading (honest, val-only, one config):
- The continuous **max-NLL** aggregation (val PR-AUC 0.944) clearly beats the best baseline ranker
  (2-gram LM, PR-AUC 0.77). The classic DeepLog discrete "event outside top-g" rule is far weaker
  here (0.21-0.45) — worth stating, since the blueprint leaned on that rule.
- This is validation and used for selection; TEST stays untouched until step 2.6.
- The model did not early-stop at 15 epochs, so the grid must allow more epochs (val NLL was still
  falling).
- Whether it also beats the multiset lookup at an OPERATING POINT (F1 0.9895) and on the L1 slice is
  the question the grid + final eval answer; PR-AUC is ranking, not an operating point.

## Aggregation is free
Aggregations are computed post-hoc from one trained model, so they are NOT a training-grid axis.
The grid varies only what changes the weights: context, hidden, layers, EOS, seed.
