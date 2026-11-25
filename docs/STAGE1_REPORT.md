# Stage 1 Inspection Report — HDFS v1

Generated: 2026-11-25. This is a data-only report; no model or splits yet.

## File inventory
| File | Size (bytes) | Note |
|---|---|---|
| HDFS_v1.zip | 186,645,559 | md5 76a24b4d9a6164d543fb275f89773260 ✅ |
| HDFS.log | 1,577,982,906 | raw log, CRLF line endings |
| anomaly_label.csv | 18,637,554 | BlockId,Label — no missing values seen |

## Counts vs expected
| Metric | Expected | Actual | Match |
|---|---|---|---|
| Log lines | 11,175,629 | 11,175,629 | ✅ |
| Labelled blocks | 575,061 | 575,061 | ✅ |
| Anomalous blocks | 16,838 | 16,838 | ✅ |
| Normal blocks | 558,223 | 558,223 | ✅ |
| Unique block IDs in log | 575,061 | 575,061 | ✅ |
| Anomaly rate | 2.93% | 2.93% | ✅ |

All six counts match published LogHub figures exactly.

## Log line format
```
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
```
Fields: `yyMMdd HHmmss <pid> <level> <component>: <content>`
Datetime spans: 2008-11-09 20:35 → 2008-11-11 11:16 (3 days).
Line endings: CRLF — the reader must strip `\r`.

## Block ID format
Regex `blk_-?\d+` matches all IDs; can be positive or negative int64.

## Multi-block lines
The "multi-block" grep returned FSDataset lines like:
`Deleting block blk_X file /mnt/hadoop/dfs/data/.../blk_X`
The block ID appears twice (the word and the filename) but refers to the SAME block. True multi-block lines (one line mentioning two distinct blocks) appear rare; the streaming reader will extract all matching IDs and assign the line to each — documented behaviour with minimal effect on sequence stats.

## Components observed
`dfs.DataBlockScanner`, `dfs.DataNode`, `dfs.DataNode$BlockReceiver`, `dfs.DataNode$DataTransfer`,
`dfs.DataNode$DataXceiver`, `dfs.DataNode$PacketResponder`, `dfs.FSDataset`,
`dfs.FSNamesystem`, `dfs.PendingReplicationBlocks$PendingReplicationMonitor`
Expected ~29 Drain3 templates across these 9 component classes.

## Action items for the pipeline
1. Strip `\r` on every line read.
2. Parse datetime as `yyMMdd HHmmss` → epoch seconds (tz-naive, relative timestamps fine for ordering).
3. Regex for block IDs: `r"blk_-?\d+"` — deduplicate per line before assigning.
4. Mask content (block IDs, IPs, ports, hex, long numbers) BEFORE Drain3.
5. After Drain3, cross-check template count against published ~29; document any delta.

## Step 4 — Streaming ingestion (verified on the real file, 2026-11-25)
Code: `backend/ingestion/log_reader.py` (lazy generator, CRLF/LF/bad-byte tolerant, block-id extraction, epoch timestamps). Tests: `backend/tests/test_log_reader.py` (15 pass). Verifier: `scripts/verify_ingestion.py`.

| Measure | Result |
|---|---|
| Lines read / parsed / malformed | 11,175,629 / 11,175,629 / **0** |
| Throughput / time | 167,765 lines/s / 66.6 s |
| Peak RSS | **167 MB** (streaming works; no DataFrame) |
| Distinct blocks in log vs labels | 575,061 vs 575,061; set difference **0 both ways** |
| Distinct blocks per line | **exactly 1 on all 11,175,629 lines** |
| Levels | INFO 10,812,836 / WARN 362,793 |
| Components | 9 (FSNamesystem 3.70M, PacketResponder 3.41M, DataXceiver 2.52M, FSDataset 1.41M, DataBlockScanner 120k, DataNode 7,002, DataTransfer 6,946, BlockReceiver 1,718, PendingReplicationMonitor 47) |
| Timestamps | 2008-11-09 20:35:18 .. 2008-11-11 11:16:28 UTC; **0 out-of-order lines** (still sorted by (ts, line_no) downstream) |

**Resolved risk:** the earlier "multi-block lines" concern is moot for HDFS v1: every line carries exactly one distinct block, so no line is duplicated across sequences and sequence lengths are not inflated.

## Step 5a — Redaction + Drain3 wrapper (built test-first; sample run only, 2026-11-25)
Code: `backend/ingestion/redaction.py`, `backend/ingestion/parser.py`; tests `test_redaction.py`, `test_parser.py` (39 pass in total); sampler `scripts/sample_templates.py`. **The full Drain3 run has NOT been executed yet** (awaiting go).

### Template granularity (a real finding — it changed the defaults)
Drain3 merges lines by token-similarity. On the first 1M lines:

| Setting | Templates | Problem |
|---|---|---|
| sim_th 0.4 (Drain3 default) | 36 | `PacketResponder N for block B terminating` (1,706,679 lines in the full file) and `... Interrupted.` (**49 lines**) collapse into ONE template with a wildcard. A rare, likely-anomalous event becomes invisible to the model. Same at 0.6 and 0.8. |
| sim_th 0.9, no path masking | 47 | Keeps "Interrupted." separate, but splits `allocateBlock` into 9 templates purely by file path (`job.jar`, `job.split`, `part-NN` ...) = noise. |
| **sim_th 0.9 + `<PATH>` masking (chosen)** | **38** | `allocateBlock` = 1 event (66,167), `Deleting block ... file <PATH>` = 1 event, "Interrupted." stays its own event. |

Decisions: (1) mask multi-segment file paths as `<PATH>` (variable and possibly sensitive; a lone `/<IP>` is deliberately not a path); (2) `drain.sim_th = 0.9` in `configs/stage1.yaml`; (3) regression tests pin both behaviours.
Why not just trust LogHub's 29: our templates are **finer** (rare Java-exception variants stay separate) which preserves signal; 38 on 1M lines, expect more on the full file. Mapping to LogHub's official event ids is only a cross-check, not a target.
Sample leak check: 0 of 1,000,000 masked lines contain a digit, IP or `blk_`. Speed: ~47k lines/s with 38 distinct strings ever reaching Drain3 (memoization works); full run estimate about 4-5 minutes, not 15-40.
Caveat: a high threshold also means a few unseen-in-train exception strings become separate events at inference; those map to UNK, which is the intended novelty signal.

## Step 5b — Full Drain3 run (2026-11-25) — VERIFIED
Code: `backend/ingestion/pipeline.py` (chunked Parquet writer, atomic .tmp renames, 8 tests), CLI `scripts/build_events.py`, independent checker `scripts/verify_events.py` (DuckDB, does not import pipeline code). 47 tests total, ruff clean.

| Measure | Result |
|---|---|
| Time / throughput | **229 s** for 11,175,629 lines (~49k lines/s); only 54 distinct masked strings ever reached Drain3 |
| `events.parquet` | 11,175,629 rows, 62 MB (zstd). Columns line_no, ts, block_id, event_id. 0 nulls; line_no unique 1..11,175,629 |
| Blocks | 575,061 distinct == label set (0 difference both ways) |
| Templates | **53** (event ids 2..54); 54 masked strings, one generalised into an existing cluster |
| Count integrity | per-template counts in `templates.parquet` == actual counts in events (0 mismatches); sum = 11,175,629 |
| Rare signal | `PacketResponder ... Interrupted.` = **49** lines, its own event (E27); `terminating` = 1,706,679 (E4). Matches the raw grep exactly |
| Template growth | 38 after 1M lines -> 44 (2M) -> 46 (3M) -> 53 (9M); new ones are all rare exception variants |

Outputs: `datasets/interim/events.parquet`, `datasets/interim/masked_map.parquet` (54 rows; replaying it through a fresh `LogParser.from_masked_map` reproduces identical event ids, tested), `datasets/processed/templates.parquet`. All gitignored.

**Implication for the model (flag for Stage 2):** the vocabulary is long-tailed. About a dozen events occur fewer than 10 times in 11M lines (E50 occurs once). After the block-level split some of them will exist only in one split; the train-only vocabulary maps the rest to UNK. That is by design (novelty = signal) but means per-event top-k accuracy must be reported with the rare events separated out.

## Step 6 — Sequences, leakage-safe splits, vocabulary (2026-11-25) — VERIFIED
Code: `backend/ingestion/sequence_builder.py` (DuckDB, memory-capped), `backend/ingestion/splits.py`, CLI `scripts/build_sequences.py`, independent checker `scripts/verify_sequences.py` (SQL only, shares no code with splits.py; exit code 1 on any failure). 60 tests total (13 new), ruff clean. Real run: 12.4 s.

**Protocol as built:** unit = block; stratified by label; seed 42; 70/10/20 with round-half-up per class; blocks put in canonical block_id order BEFORE the seeded permutation, so the split does not depend on row order (tested by shuffling input). `fit_eligible` = train AND normal; it is the ONLY population allowed to fit anything. Vocabulary built from fit_eligible only; everything else maps to UNK=1; PAD=0 reserved. Split digest (sha256 of sorted block_id,split) stored in `splits_manifest.json`: `6b90f8f2f67b6ba05b3ecab73055e60e65f52d0031695bff2b4a5a4289f8f4dc`.

| Split | Normal | Anomalous |
|---|---|---|
| train | 390,756 (all fit_eligible) | 11,787 (kept, never fitted) |
| val | 55,822 | 1,684 |
| test | 111,645 | 3,367 |

Independent checks (18/18 PASS): 575,061 one-per-block rows; labels equal the raw CSV; per-class counts recomputed from first principles; fit_eligible == train & normal; vocab == events present in fit_eligible blocks; every token equals the vocab map (0 errors); PAD never used; list lengths agree; timestamps non-decreasing in every block; each of the 11,175,629 log lines used exactly once; split digest recomputed in SQL equals the manifest.

### Findings that change how Stage 2 must be judged (read these)
1. **Vocabulary is 19 real events (size 21), not 53.** 34 of the 53 templates never occur in a train-normal block: they appear only in anomalies, val or test. 3,845 of 16,838 anomalous blocks (22.8%) contain at least one UNK event; **0 normal val/test blocks do**. So "contains an event unseen in normal training" alone separates nearly a quarter of the anomalies with zero false positives.
2. **A trivial exact-sequence lookup is a strong baseline.** Only 11,746 distinct sequences exist among 390,756 train-normal blocks. Flagging a block as anomalous iff its exact event sequence never occurs in train-normal gives (no learning, no order model):

| | FPR | Recall | Precision | F1 |
|---|---|---|---|---|
| val | 1.71% | 99.94% | 63.85% | 0.7792 |
| test | 1.63% | 99.94% | 64.86% | 0.7867 |

   Only 17 of 16,838 anomalies (0.10%) are exact copies of a normal training sequence. Consequence: HDFS is close to a set-membership problem, so "high recall" is nearly free. The meaningful questions for the LSTM are **precision/false-positive rate at that recall**, and **ranking quality (PR-AUC)**, not recall. This baseline is now MANDATORY in Stage 2 next to Isolation Forest, and the interview story is "does the LSTM beat a lookup table, and where?"
3. **Normal val/test blocks are 98.3% exact duplicates of train sequences** (54,869 of 55,822 val; 109,822 of 111,645 test). Headline metrics on all blocks are therefore dominated by a few thousand repeated sequences. Stage 2 must report metrics both on all blocks AND on **unique sequences** (one weight per distinct sequence), and must not present the all-blocks FPR as the whole truth.
4. Labels are block-level, so these are sequence-level results; event-level "which event was wrong" explanations (differentiator D1) are a model feature, not something the labels can validate.

## Stage 1 outcome
Deliverable met: clean labelled event sequences with line-number lineage, documented leakage-safe splits, train-only vocabulary, reusable pipeline (60 tests, all verified on real data). Not yet done (Stage 2): windowing / PyTorch Dataset, Isolation Forest + exact-lookup baselines, LSTM.
