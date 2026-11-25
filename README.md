# ANOMLUME

Local-first AI log-intelligence and incident-investigation desktop app. A custom PyTorch LSTM
next-event model detects sequence anomalies in system logs; a hybrid RAG + optional local LLM
layer produces evidence-grounded incident investigations. Runs on a CPU laptop, no paid APIs.

> Status: **Stage 1 — data foundation** (in progress). See `docs/` for the full plan.

## Architecture (frozen — see `docs/DECISIONS.md`)
- **Python 3.12**: Drain3 log parsing, DuckDB/Parquet, PyTorch LSTM + sklearn baselines, FastAPI, RAG.
- **Rust / Tauri 2**: desktop shell, Python-sidecar process manager, scoped file access (Phase 4).
- **TypeScript / React + Vite + Tailwind**: UI (Phase 4).

## Docs
`PROJECT_PLAN` · `ROADMAP` · `TECH_STACK` · `DECISIONS` · `DIFFERENTIATORS` · `SECURITY` ·
`DEV_GUIDE` · `INTEGRATIONS` · `STAGE1_PLAN` · `TRACKER`.

## Dev (Stage 1)
```bash
uv sync                 # create .venv + install deps
uv run python scripts/download_hdfs.py   # downloads HDFS v1 (see datasets/README.md)
uv run pytest -q
```

## Data & licensing
Datasets are not committed. HDFS v1 is from LogHub (cite the LogHub paper). See `datasets/README.md`.
