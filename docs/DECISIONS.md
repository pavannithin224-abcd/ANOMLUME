# Decisions log (approved by Pavan, 2026-11-25)
1. Name: ANOMLUME.
2. Stack changes ACCEPTED: Python 3.12, uv, SQLite FTS5 for BM25, minimal pandas (DuckDB/Parquet for bulk), MLflow deferred (own SQLite experiments table), DVC dropped, reranker optional/off, Docker not claimed, Recharts/TanStack Virtual+Query, SSE, YAML configs.
3. Desktop shell: Tauri 2 (Rust) REPLACES Electron. React+TS+Vite+Tailwind frontend and FastAPI backend unchanged.
4. Rust scope (frozen): (a) Tauri runtime/lifecycle, (b) Python backend process manager (spawn, health-check, graceful kill, no orphans), (c) file-picker + capability permissions, (d) OPTIONAL PyO3+maturin module for sequence-window/streaming ops ONLY if profiling shows a measurable win — never added just to claim Rust.
5. Build order: Python ML -> FastAPI -> React screens -> Tauri/Rust integration -> profile (+optional Rust module) -> packaging.
6. Replay Lab promoted to MVP.

# Risks recorded (Alpha)
- NO Rust toolchain on this machine (Windows or WSL) and NO MSVC Build Tools (Tauri on Windows needs them: multi-GB install). WebView2 present. Install only at Phase 4 start, with Pavan present.
- Tauri must be built on Windows (target = Windows app). Project lives in WSL -> Phase 4 uses Windows-side checkout or WSL-backend over localhost (see TECH_STACK.md).
- PyInstaller sidecar with torch: use ONEDIR (bundle as resource), not onefile (onefile unpacks ~1GB each launch = very slow start). Packaging is last and stretch.
- Windows sidecar can orphan on crash: Rust manager must kill the process tree (job object) on exit.
- Rust learning curve: Rust tasks capped at ~3 days of the 30. If behind schedule, Rust module is the first thing cut; Tauri shell stays.
- PyO3 module needs Python 3.12 ABI match; keep pure-Python fallback behind a feature flag.

# Standing rule: model per task (Pavan, 2026-11-25)
Before every task, Alpha names the best-suited Anthropic model.
- Opus 4.8 (claude-opus-4-8): architecture, LSTM + scoring design, threshold/eval methodology, hard debugging, security review, citation/abstention design.
- Sonnet 4.6 (claude-sonnet-4.6): default implementation - ingestion, FastAPI, React, Rust sidecar manager, tests, RAG code.
- Haiku 4.5 (claude-haiku-4-5): mechanical - boilerplate, config, doc/tracker edits, routine checks.

# Decision 2026-11-25 (Alpha, from measured Stage 1 data)
Exact-sequence lookup baseline is MANDATORY in Stage 2 alongside Isolation Forest (test F1 0.787, FPR 1.63pct, recall 99.94pct). All Stage 2 metrics reported on all blocks AND unique sequences. Only fit_eligible blocks (train split + normal) may fit anything. Vocab = 19 real events (size 21).
