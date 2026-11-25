# ANOMLUME Developer Guide

## Who does what
| Language | Responsibility |
|---|---|
| Python 3.12 | Log engine (Drain3, DuckDB/Parquet), LSTM + baselines, RAG, FastAPI backend, evaluation |
| Rust | Tauri 2 shell, backend process manager (kill tree), file permissions, optional PyO3 module after profiling |
| TypeScript | React + Vite + Tailwind UI (Dashboard, Log Explorer, Incident Investigator, Replay Lab, Model Lab) |
| SQL | SQLite app state + FTS5, DuckDB analytics |

Architecture: Tauri (Rust) -> spawns Python FastAPI sidecar (127.0.0.1, token) -> ML / RAG / optional Ollama. Frontend never touches the shell.

## Environments
- Python/ML/RAG: WSL Ubuntu, `~/Projects/ANOMLUME`, `uv` venv, Python 3.12, CPU torch. WSL cap 9 GB RAM.
- Rust/Tauri/Windows build: Windows side, Phase 4 only (MSVC Build Tools + rustup, installed with Pavan present).

## Commands
- Python: `uv run ruff check . ; uv run ruff format --check . ; uv run pytest -q`
- Rust (Phase 4): `cargo fmt -- --check ; cargo clippy --all-targets --all-features -- -D warnings ; cargo nextest run ; cargo audit ; cargo deny check ; cargo machete`
- TS: `npm run lint ; npx tsc --noEmit ; npx vitest run`

## Conventions
Type hints + pydantic v2 models at API edges; ruff-clean; small modules per the repo layout; configs in YAML; seeds and config snapshot per run; no work without a failing test first where practical; docs/TRACKER.md updated after each step.

## ML evaluation requirements
Block-level seeded splits, no leakage; normal-only training; threshold from held-out normal calibration; test touched last. Report P/R/F1/PR-AUC/ROC-AUC/FPR/top-k + latency/RAM/size. Always compare to Isolation Forest and ordered-vs-shuffled. Report negative results honestly.

## Constraints
16 GB laptop, CPU only, no CUDA. Stream data, no 11M-row DataFrames. LLM never runs during training. No paid API. Excluded: Kafka, K8s, Redis, Postgres, Spark, LangChain, Docker (not used).

## Model per task (standing rule)
Opus 4.8 = design/security/hard debugging; Sonnet 4.6 = implementation; Haiku 4.5 = mechanical edits. Name the model before each task.
