# ANOMLUME Tech Stack — DRAFT v1 (Alpha audit, awaiting Pavan approval)
Principle: every dependency must earn its place in 30 days on a 16 GB laptop (WSL cap 9 GB).

## Keep as listed
Pydantic v2, FastAPI+Uvicorn, PyTorch CPU, scikit-learn, Drain3, NumPy, DuckDB+Parquet, SQLite, Sentence Transformers, faiss-cpu, Ollama, Pytest, Ruff, GitHub Actions, React+TS, Vite, Tailwind, Electron.

## Changes Alpha recommends
| Item | Listed | Recommend | Why |
|---|---|---|---|
| Python | 3.11 | 3.12 (already installed in WSL) | torch/drain3/faiss support it; no extra install |
| Env mgmt | (none) | uv | fast, lockfile, reproducible |
| BM25 | rank-bm25 style | SQLite FTS5 (built-in bm25()) | zero dependency, already have SQLite, persistent index; rank-bm25 is stale |
| Pandas | core | minimal: only small tables; heavy data via DuckDB/Parquet streaming | 11M lines must not live in a DataFrame |
| MLflow | core | DEFER: own SQLite experiments table + JSON run files first; MLflow logger added only if time remains | Model Lab UI needs its own schema anyway; MLflow is heavy and duplicates it |
| DVC | after 1st pipeline | DROP for now | scripts + checksums + manifest give reproducibility; add later only if useful |
| Docker | on resume list, not in stack | not used; remove from resume claims | contradiction |
| Reranker | cross-encoder | optional flag, off by default | latency + RAM |
| Packaging | PyInstaller+Electron Builder | LAST, treat as stretch; dev-mode launcher is the guaranteed deliverable | torch+ST bundle is 1 GB+, PyInstaller fragile |
| LLM size | "compact" | 3B-class quantized (e.g. qwen2.5:3b / llama3.2:3b) via Ollama | fits RAM; never runs during training |

## Additions (small, justified)
- Recharts (charts), TanStack Virtual (100k+ row log table), TanStack Query (API state).
- SSE from FastAPI for progress streaming (ingestion/training jobs).
- PyYAML configs in configs/ (no Hydra).
- Reproducibility: fixed seeds, data manifest with SHA256, config snapshot per run.

## OPEN ARCHITECTURE ISSUE (decide before Phase 4)
Dev lives in WSL; the product is a Windows desktop app. Electron GUI/builder from WSL (UNC paths, WSLg, building .exe via wine) is painful.
Plan: Phases 1-3 (ML+RAG) in WSL. At Phase 4 either (a) Electron on Windows + Python backend in WSL via localhost, or (b) copy to a Windows-native checkout. Recommend (a) for dev, native Windows build for packaging.

## Excluded (agreed)
Kafka, Kubernetes, Redis, Postgres, Spark, LangChain, cloud vector DBs, paid APIs, multi-agent, auto-remediation.

## UPDATE 2026-11-25: Electron -> Tauri 2 (Rust). See DECISIONS.md. Electron Builder removed; Tauri bundler used.
