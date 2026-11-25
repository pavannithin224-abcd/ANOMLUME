# Stage 1 Plan — Data Foundation (DRAFT, awaiting Pavan's approval)
Goal: raw HDFS logs -> clean labelled event sequences + documented, leakage-safe splits + reusable pipeline. No model, no UI, no Rust.
Models: design = Opus 4.8; implementation = Sonnet 4.6; tracker/docs/boilerplate = Haiku 4.5.

## 0. Downloads and installs (needs approval; nothing done yet)
| Item | Size | Where | Note |
|---|---|---|---|
| uv | ~30 MB | WSL ~/.local/bin | no admin |
| Python deps (drain3, duckdb, pyarrow, numpy, pandas, scikit-learn, pyyaml, pytest, ruff) | ~250 MB | project .venv | torch/FAISS/sentence-transformers DEFERRED to Phase 2/3 (saves ~250 MB+ now) |
| HDFS_v1.zip (Zenodo 8196385) | 186,645,559 B (178 MiB) zipped; ~1.5 GB unzipped | datasets/raw/ (gitignored) | verify md5 76a24b4d9a6164d543fb275f89773260 |
Disk is not a concern (WSL 948 GB free).

## 1. Repo layout created in Stage 1
```
ANOMLUME/  pyproject.toml  uv.lock  .gitignore  README.md  rust-toolchain.toml(NO - Phase 4)
configs/stage1.yaml
datasets/README.md (terms, citation, md5)   datasets/raw|interim|processed (gitignored)
scripts/download_hdfs.py  scripts/run_stage1.py
backend/ingestion/{log_reader,redaction,parser,sequence_builder,splits}.py
backend/tests/
docs/STAGE1_REPORT.md (written at the end, real numbers)
```
.gitignore: datasets/*, artifacts/*, *.pt, .venv, .env, mlruns.

## 2. Pipeline (disk-backed, never an 11M-row DataFrame)
HDFS line: `081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608... src: /10.250.19.102:54106 dest: ...`
1. **Stream** HDFS.log line by line; record line_no, timestamp (yyMMdd HHmmss, parsed to epoch seconds, tz-naive), level, component, content.
2. **Extract block ids** with regex `blk_-?\d+`. A line can mention several blocks -> it is appended to EACH distinct block's sequence (documented). Lines with no block id are counted and kept out of sequences.
3. **Redact/mask** content (block ids, IPs, ports, numbers, hex) BEFORE Drain3 -> stable templates and no sensitive data downstream.
4. **Drain3** once; memoize masked-content -> template id (huge speedup since masking makes lines repeat). Persist Drain3 state + `templates.parquet` (event_id, template, count). Cross-check against LogHub's official HDFS template list (~29 templates) as a test: differences are reported, not hidden.
5. Write **events.parquet** in chunks via pyarrow (line_no, ts, block_id, event_id).
6. **DuckDB** groups by block_id ordered by (ts, line_no) -> one row per block.
7. Join labels from `anomaly_label.csv` (BlockId, Normal/Anomaly). Check: every labelled block has events and vice versa; log mismatches.

## 3. Output schema (sequences.parquet)
`block_id str | label int8 (0 normal,1 anomaly) | split str | n_events int32 | event_ids list<int32> | line_nos list<int64> | timestamps list<int64> | t_start int64 | t_end int64`
line_nos are kept so every detected event can be traced to the original file line (evidence lineage, differentiator D2). Reserved ids: 0=PAD, 1=UNK; real events start at 2.

## 4. Split protocol (the leakage-critical part)
- Unit = block. A block is in exactly ONE split. Seed = 42 in config; split stored as a column + manifest.
- Stratified by label, 70% train / 10% val / 20% test -> natural 2.93% anomaly rate kept in every split.
- **Train** uses NORMAL blocks only (anomalous train blocks are set aside, never trained on).
- **Val**: normal blocks -> threshold calibration (e.g. p99 of normal scores = stated FPR); val anomalies only for an optional labelled operating-point comparison. Never touched by training.
- **Test**: untouched until final evaluation. No threshold or hyperparameter decisions use it.
- Event vocabulary is built from TRAIN only; events unseen in train map to UNK (so test-time novelty is a real signal, not leaked).
- Duplicate-sequence audit: HDFS has many identical sequences. Report the fraction of test sequences identical to a train sequence; later also report metrics on unique sequences so results aren't inflated.
- Robustness split (later, Phase 3): chronological split by t_start, to check random-split optimism.

## 5. Tests (pytest, written first)
streaming reader (mem-bounded, yields every line once); block-id regex incl. multi-block lines and negative ids; timestamp parse; redaction masks IPs/ports/ids; template map deterministic across runs; Drain3 vs official templates; order preserved within a block; label join integrity; **no block in two splits**; train has zero anomalies; stratification within tolerance; vocabulary from train only; parquet round-trip; end-to-end on a 10k-line fixture.

## 6. Order of work and checkpoints
1 uv + env + repo scaffold + git commit -> 2 download + md5 + data terms in datasets/README.md -> 3 inspect labels/structure (report counts vs expected 11,175,629 lines / 575,061 blocks / 16,838 anomalies) -> 4 reader + block extraction (TDD) -> 5 redaction + Drain3 + templates -> 6 sequence builder + labels -> 7 splits + vocabulary -> 8 export + STAGE1_REPORT.md. Each step: failing test, implementation, tracker line, git commit. Pause for your OK before step 5 (the ~15-40 min Drain3 run).

## 7. Expected numbers to verify (from LogHub)
11,175,629 lines; 575,061 blocks; 16,838 anomalous; ~29 templates. Any mismatch is investigated and written down, not forced.

## 8. Risks
- Drain3 speed: mitigated by memoization + one-time run + cached state.
- Memory: chunked parquet + DuckDB spill; cap DuckDB memory_limit at 4 GB.
- Zenodo license note (CC-BY-4.0 on record; LogHub asks to cite repo + paper): attribution in datasets/README.md and DATA_CARD later.
- Multi-block lines inflate per-block lengths slightly vs other published preprocessings; documented, compare event counts to LogHub's Event_traces for a sanity check.
