# Tracker  (Stage 1: 0/8)
- [ ] Repo + dev environment
- [ ] Download HDFS v1 + document data terms
- [ ] Inspect raw structure + labels
- [ ] Streaming log ingestion
- [ ] Block IDs + ordered events
- [ ] Drain3 + template mappings
- [ ] Leakage-safe train/val/test splits
- [ ] Export sequences for LSTM
## Work log
- 2026-11-25: plan docs written. Awaiting approval of Stage 1 build plan.
- 2026-11-25: WSL RAM raised 4->9GB (backup C:/Users/Dell/.wslconfig.bak). TECH_STACK.md + DIFFERENTIATORS.md drafted, awaiting approval. No code/downloads yet.
- 2026-11-25: Pavan approved all stack changes + Tauri2/Rust. DECISIONS.md written. Standing by for final Stage 1 plan sign-off.
- 2026-11-25: no-download tooling pass done: 4 skills (anomlume-rust-tauri/pytorch-sequence/rag-retrieval/testing-release), SECURITY.md, DEV_GUIDE.md, INTEGRATIONS.md. Rust/MSVC deferred to Phase 4. Next: Stage 1 plan for sign-off.
- 2026-11-25: STAGE1_PLAN.md written (HDFS_v1.zip 186,645,559 B, md5 76a24b4d9a6164d543fb275f89773260 verified via Zenodo API). Awaiting approval for uv + deps + download.
- 2026-11-25: Stage 1 step 1 DONE. uv 0.13.10; .venv (py3.12.3) synced: drain3 0.9.11, duckdb 2.0.1, pyarrow 26.0.1, numpy 2.5.5, pandas 3.1.1, sklearn 1.9.1, pytest 9.2.0, ruff 0.17.6. Repo scaffolded, README+datasets/README (LogHub terms, md5) written. git commit 6e1e93b. NEXT: HDFS download (178MiB) - awaiting go.
- 2026-11-25: Stage 1 step 2 DONE. HDFS_v1.zip downloaded (178MiB), md5 76a24b4d9a6164d543fb275f89773260 verified. HDFS.log 1,577,982,906B; anomaly_label.csv 18,637,554B.
- 2026-11-25: Stage 1 step 3 DONE. All 6 counts match LogHub exactly: 11,175,629 lines / 575,061 blocks / 16,838 anomalous / 558,223 normal. CRLF endings noted; FSDataset double-block non-issue documented. Committed as inspection report.
- 2026-11-25: Stage 1 step 4 DONE (streaming reader + block ids). 15 tests pass, ruff clean. Real file: 11,175,629 lines, 0 malformed, 167k lines/s, peak RSS 167MB, blocks 575,061 == labels (0 diff), exactly 1 block per line. Multi-block risk RESOLVED. Next: redaction + Drain3 (15-40 min run; pause for OK).
- 2026-11-25: Stage 1 step 5a DONE (redaction + Drain3 wrapper, test-first, 39 tests, ruff clean). FINDING: sim_th 0.4 merges 49 rare Interrupted lines into 1.7M terminating template; chose sim_th 0.9 + PATH masking -> 38 templates on 1M sample, 0 leaks. Full Drain3 run NOT yet executed - awaiting go.
