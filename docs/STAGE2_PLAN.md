# Stage 2 Plan — Baselines, LSTM, calibrated evaluation (DRAFT, awaiting Pavan's approval)

Status: PLAN ONLY. Nothing below is built. Recon numbers come from `scripts/stage2_recon.py` (read-only, reproducible).
Model per step is named in section 9 (standing rule).

## 0. What changed versus the blueprint, and why (read first)
The blueprint assumed the LSTM would be the star and Isolation Forest the "key comparison". Stage 1 data says otherwise:

1. **HDFS is almost solved by counting.** A lookup on the *multiset of events* (event counts, no order) already reaches **test F1 0.9895** (FPR 0.011%, recall 98.28%, precision 99.64%; 12 false positives, 58 misses). An LSTM must be judged against THAT, not against a strawman.
2. **Order matters for only ~1.7% of anomalies.** Test blocks by novelty level (below): 98.3% of anomalies are *count* anomalies or contain an unseen event. Only 56 test anomalies (and 2 label-noise duplicates) need order information.
3. **"Threshold at the 99th percentile of normal scores" is the wrong operating point here.** It means accepting 1% false positives (about 1,100 test blocks), 100x worse than the count lookup. We evaluate on an FPR grid instead (section 3).
4. **The 5-20 event window is not the primary design.** Normal blocks are 13-280 events (mean 19.5, p99 32). A fixed window of 5 forgets the counts that carry the signal. Primary model = LSTM over the whole block (full-prefix) with an end-of-block token, so it can learn "too few / too many events". Windows 5/10/20 stay as the blueprint's ablation.

## 1. Measured facts (HDFS v1, Stage 1 splits, `fit_eligible` = train and normal = 390,756 blocks)
| Fact | Value |
|---|---|
| Length normal (min / p50 / p95 / p99 / max / mean) | 13 / 19 / 28 / 32 / 298 / 19.5 |
| Length anomalous | 2 / 20 / 38 / 42 / 284 / 17.1 (36.8% have 10 events or fewer) |
| Distinct fit_eligible sequences | 11,746 (for 390,756 blocks) |
| Unique (context to next) training pairs | h=5: 5,254 / h=10: 30,590 / h=20: 94,186 (7.6M windows collapse to these, weights = counts) |
| Distinct (split, label, sequence) rows overall | 26,112 |

**Baselines already measured (lookup = flag iff key never seen in fit_eligible):**
| Baseline | val FPR / recall / F1 | test FPR / recall / prec / F1 |
|---|---|---|
| exact sequence | 1.707% / 99.94% / 0.7792 | 1.633% / 99.94% / 64.86% / 0.7867 (FP 1,823, FN 2) |
| **multiset (counts, no order)** | 0.013% / 98.75% / 0.9917 | **0.011% / 98.28% / 99.64% / 0.9895 (FP 12, FN 58)** |
| set of events | 0.002% / 72.39% / 0.8395 | 0.001% / 74.46% / 99.96% / 0.8534 |
| length outside train range | 0.000% / 36.05% / 0.5299 | 0.001% / 37.81% / 99.92% / 0.5486 |
| unseen 2-gram / 3-gram / 4-gram | recall 38.6 / 54.3 / 58.6% | test recall 40.0 / 54.9 / 59.5%, FPR 0.003 / 0.014 / 0.043%, F1 0.571 / 0.707 / 0.739 |

**Novelty levels** (relative to fit_eligible; every block gets exactly one):
| Level | Meaning | test normal | test anomalous | val normal | val anomalous |
|---|---|---|---|---|---|
| L0 | exact sequence seen | 109,822 | 2 | 54,869 | 1 |
| L1 | same event counts, new order | 1,811 | **56** | 946 | 20 |
| L2 | all events known, new counts | 12 | 2,548 | 7 | 1,278 |
| L3 | contains an unseen event | 0 | 761 | 0 | 385 |

Read-out: perfect recall is capped at 99.94% (the 2 L0 anomalies are byte-identical to normal sequences: label noise, undetectable by any sequence model). L2+L3 hold 98.3% of anomalies. **L1 is the only place order information can add value: 56 anomalies hiding among 1,811 harmless reorderings (base rate 3.0%).** val has only 20 L1 anomalies, so L1 is a diagnostic, never a tuning target.

## 2. Questions Stage 2 must answer (and honest success criteria)
- Q1. Does the LSTM match the count-lookup (test F1 0.9895) at equal FPR? Report either way.
- Q2. Does it rank better than Isolation Forest on count features (PR-AUC, recall at fixed FPR)?
- Q3. On L1 (same counts, new order), can it separate the 56 anomalies from 1,811 normal reorderings better than chance (AUC) and better than counts alone (AUC 0.5 by construction)? This is the direct evidence that it learned ORDER.
- Q4. Is the threshold calibration honest: does the FPR chosen on val-normal hold on test?

Acceptance (from the blueprint, kept): reproducible training and scores; comparison against baselines on one protocol; threshold chosen without test data; FPs/FNs inspectable per block; model runs with no LLM. **Not** an acceptance criterion: "LSTM beats the lookup". A tie or a loss, analysed honestly, is a valid and interview-worthy result.

## 3. Evaluation protocol (frozen before any model exists)
- Populations: fit on `fit_eligible` only. Hyperparameter selection and early stopping on **val**. Test is evaluated **once per frozen candidate** (rule in 3.5).
- **Operating points (threshold = val-normal score quantile, never test):** target FPR in {0.01%, 0.05%, 0.1%, 0.5%, 1%} plus "lookup-matched" (FPR equal to the multiset lookup's val FPR). Scores are heavily tied (only ~18k distinct sequences), so the exact target is not always attainable: threshold = smallest tau with val-normal FPR <= target, and the ACHIEVED val and test FPR are both reported. Resolution of val-normal is 1/55,822 = 0.0018%.
- **Metrics:** precision, recall, F1, FPR, PR-AUC (average precision), ROC-AUC, recall@each FPR target, plus raw counts (TP/FP/FN/TN), because the interesting differences are tens of blocks.
- **Every metric twice:** over all blocks (operational view) and over **unique sequences** (one weight per distinct (sequence, label); removes the 98.3% duplication that flatters everything).
- **Slices:** by novelty level L0-L3. Per-level recall of anomalies and per-level FPR of normals for every method.
- **Statistics:** 95% bootstrap CIs over blocks for headline numbers; paired comparison between two methods at the same FPR via discordant-block counts (exact McNemar). LSTM numbers are mean +/- std over 5 seeds, plus the single median-val-score model that gets frozen.
- 3.5 **Test-once rule, enforced in code:** the experiment registry stores `test_evaluated_at` per run; a second test evaluation of the same run_id raises. The list of test-evaluated runs (4 baselines + frozen LSTM + pre-declared ablations) is written to the registry BEFORE the first test number is read.
- Not comparable to published tables: papers use different splits (often first-N sessions, or random-session splits with other prevalence). We report our protocol only and do not claim to beat any paper.

## 4. Baselines (all use the same scoring/threshold/slice code)
| ID | Method | Output | Notes |
|---|---|---|---|
| B0 | exact-sequence lookup | binary | already measured; the original "strong" baseline |
| **B1** | **multiset (count-vector) lookup** | binary | **the bar to beat** |
| B2 | set-of-events lookup | binary | measures "which events occurred" only |
| B3 | length-out-of-range rule | binary | sanity floor |
| B4 | unseen n-gram membership, n=2,3,4 | binary | order-aware, non-neural |
| B5 | Isolation Forest on event-count features (19 events + UNK count + log length), fit on fit_eligible, 5 seeds | continuous | the blueprint's key baseline; 300 trees, threshold from val-normal |
| B6 | n-gram language model (order k=2,3, add-alpha smoothing, same NLL score/aggregations as the LSTM) | continuous | answers "is the neural net needed, or is a Markov model enough?" |
Binary baselines contribute one operating point; continuous ones contribute curves.

## 5. LSTM design
**Primary model (M1, "full-prefix sequence LM"):** token ids from Stage 1 (PAD 0, UNK 1, 19 events) plus an **EOS** target (id = vocab size). Embedding 64 -> LSTM 1 layer x 128 -> dropout 0.2 -> Linear to {events, UNK, EOS}. Teacher forcing: at each position predict the next token; last target is EOS. Cross-entropy, Adam lr 1e-3, batch of sequences, grad-clip 1.0. PAD never a target.
**Windowed variant (M2, blueprint ablation):** context = last h tokens (h in {5,10,20}), left-padded with PAD, predicting the next event (+EOS).
**Training on the deduplicated set (key engineering decision):** train on the 11,746 distinct sequences (M1) or the unique (context,next) pairs (M2) with **weights = multiplicities**. This is the exact same objective as training on all 390,756 blocks (weighted CE), but ~30-1000x less compute, fully deterministic and runs in minutes on CPU. Unit test: gradient of the weighted loss equals gradient of the duplicated data on a toy set.
**Early stopping:** val-normal weighted NLL (needs no anomaly), patience 5, max 60 epochs. Val anomalies are used ONLY for model selection and reporting, never for gradient updates.
**Scores (blueprint formula):** S_t = -log P(e_t | context). Block score aggregations compared on val: max, mean, sum (= sequence NLL, includes the EOS term, hence carries length information), mean of top-3, and the DeepLog rule "any event outside the top-g predictions" for g in {1,2,3,5}.
**UNK handling:** UNK never appears as a training target, so its output logit is driven down by softmax and a block containing UNK gets a huge S_t at that step; a unit test asserts that every UNK-containing val/test block outscores the max normal val block. UNK as an INPUT token is untrained, which is acceptable only because max-type aggregations already flag the block at the UNK position (tested, not assumed).
**Grid (val-only selection):** context {5,10,20, full} x hidden {64,128} x layers {1,2} x EOS {off,on} x aggregation, 3 seeds each in the search, 5 seeds for the finalists. Training cost is small by design. **Selection rule, fixed now:** highest val PR-AUC over all blocks; ties broken by fewer parameters; L1 slice never used for selection (only 20 val anomalies).
**Ordered vs shuffled (blueprint):** retrain with events shuffled inside each training block (seeded); evaluate on unshuffled test. Also test-time shuffle of the ordered model. Expect little change overall (counts dominate); the L1 slice is where it should show.

## 6. Code layout and tests (TDD, all in the existing repo)
```
backend/models/dataset.py     unique-sequence / unique-pair datasets with weights, EOS, padding
backend/models/lstm.py        SeqLM (M1) and windowed forward (M2)
backend/models/train.py       weighted CE loop, early stopping, seeds, determinism, checkpoint
backend/models/detector.py    per-event NLL + top-5 predictions + block scores (feeds D1 explainability)
backend/models/baselines.py   B0-B6
backend/evaluation/metrics.py PR-AUC, ROC-AUC, P/R/F1, FPR, recall@FPR, bootstrap CI, McNemar, unique-weighting
backend/evaluation/threshold.py  val-normal quantile thresholds with tie handling, achieved-FPR reporting
backend/evaluation/levels.py  novelty levels L0-L3 from fit_eligible
backend/evaluation/benchmark.py  runs methods x populations x slices, writes the registry + BENCHMARKS.md tables
backend/evaluation/registry.py   SQLite experiments table, test-once enforcement
configs/stage2.yaml, scripts/run_baselines.py, scripts/run_grid.py, scripts/final_eval.py
```
Key tests: metrics equal scikit-learn on random data; bootstrap reproducible by seed; threshold never reads test (the function signature does not accept test scores); tie handling hits the documented bound; levels partition every block exactly once and reproduce the table in section 1; weighted gradient equals duplicated gradient; UNK block outscores all normals; training is bit-reproducible for a seed; registry refuses a second test evaluation; checkpoint reload gives identical scores.

## 7. Registry and reproducibility
SQLite `artifacts/experiments.sqlite` (MLflow stays deferred): run_id, kind (baseline/lstm/ablation), config JSON, seed, split_digest + vocab hash from Stage 1, git commit, val metrics, test metrics, `test_evaluated_at`. Checkpoints and per-sequence scores in `artifacts/runs/<run_id>/` (gitignored). Configs and result tables are committed.

## 8. Downloads and resources
- **Only one download in all of Stage 2: PyTorch CPU wheel (about 190-250 MB with its small dependencies).** It MUST come from the PyTorch CPU index; the default PyPI Linux wheel pulls CUDA libraries (multiple GB) that this laptop cannot use. I will pin the CPU index in `pyproject.toml` and print the wheel's exact size from the index before downloading.
- Everything else (scikit-learn, numpy, duckdb, pyarrow) is already installed. No MLflow, no GPU, no model downloads.
- Compute: because training is deduplicated, the whole grid is minutes to low hours on 4 CPU cores; RAM well under 2 GB.

## 9. Steps, gates and the model for each
| Step | Work | Model | Gate |
|---|---|---|---|
| 2.1 | metrics, threshold, levels, registry (pure Python, TDD) | design: **Opus 4.8** (statistics are easy to get subtly wrong); code: Sonnet 4.6 | none, no downloads |
| 2.2 | baselines B0-B6 on val AND the single declared test pass for baselines only AFTER freezing the eval list | Sonnet 4.6 | **STOP: review baseline results with Pavan before any torch download** |
| 2.3 | install PyTorch CPU, smoke test | Haiku 4.5 | **needs approval (download)** |
| 2.4 | dataset, LSTM, train, detector (TDD, toy-memorization test first) | Sonnet 4.6 | none |
| 2.5 | grid on val, pick the winner by the rule in section 5 | Sonnet 4.6 | none |
| 2.6 | freeze config, declare test list, run final test evaluation once, slice analysis, error inspection of FPs/FNs | **Opus 4.8** for interpretation | **STOP: show results before any claim is written** |
| 2.7 | ablations: shuffled vs ordered, EOS, layers, window size | Sonnet 4.6 | none |
| 2.8 | docs/BENCHMARKS.md, MODEL_CARD.md draft, vault note, report | Haiku 4.5 drafts, Opus 4.8 reviews wording of claims | none |

## 10. Risks and honesty rules
- **The likely headline is "LSTM ~ count lookup overall; any win lives in L1 or in ranking/explainability".** I will not oversell. Resume wording must match measured results only.
- **Tiny counts:** 12 false positives and 58 misses decide the comparison; CIs will be wide. Paired tests and raw counts are mandatory.
- **Selection noise:** val has 1,684 anomalies, only 20 in L1. No tuning on L1.
- **Label noise:** 2 test anomalies equal normal sequences; recall ceiling is 99.94%.
- **Dedup training changes minibatch noise** relative to naive training; the equivalence test covers the loss/gradient, and a spot-check run on a naive 10% sample confirms similar val NLL.
- **Single-dataset risk (strategic):** HDFS saturates under a count rule, so on its own it cannot show what sequence modelling buys. Recommendation (Pavan's decision after step 2.6): promote a second dataset where order should matter (OpenStack, 207k lines, or BGL, 57 MB zipped / 709 MiB raw) from "optional" to "next stage", with its own sequence-construction and label protocol written first.
- Stack stays as frozen (DECISIONS.md). Nothing here adds a dependency except the PyTorch CPU wheel.

## 11. Decisions I need from Pavan
1. Approve this plan (or tell me what to change). Unless you object, I treat the baselines (B1 as the bar), the FPR-grid operating points, the novelty-level slicing and the full-prefix primary model as agreed.
2. Approve steps 2.1-2.2 (no downloads) as the next build. The torch download is a separate yes at step 2.3.
3. Later, after 2.6: second dataset yes/no.
