# Stage 4 Plan — Desktop application (Tauri 2 + React, FastAPI backend)

Status: PLAN ONLY for Pavan's review. No toolchain installed, nothing built. Read with
docs/DECISIONS.md, docs/SECURITY.md, docs/TECH_STACK.md and skill `anomlume-rust-tauri`.

## 1. Goal
A local desktop app that lets a user import an HDFS log file, run detection, inspect the flagged
incidents, and investigate them with grounded, cited evidence — all offline, over the backend we
already built and verified end-to-end (/health /detect /retrieve /investigate, 145 tests).

## 2. The crux: WSL vs Windows (architecture decision)
The whole Python/ML stack (torch-cpu, faiss, llama-cpp-python, the trained LSTM, corpus, GGUF)
currently lives in the **WSL** uv venv. But Tauri must be **built and run on Windows** (target
`x86_64-pc-windows-msvc`; never cross-build from WSL — per the skill). So the frontend/shell and the
backend start on opposite sides. Two honest paths:

- **Path A — Dev on the split, ship native (RECOMMENDED).**
  - *Dev loop:* Tauri + React build/run on **Windows**; the FastAPI backend keeps running in **WSL**
    (`uvicorn`), reachable from Windows at `http://127.0.0.1:8000` (WSL2 forwards localhost). Fast to
    start, reuses the exact venv we built and tested. Rust just opens the window in dev.
  - *Ship:* rebuild the Python backend as a **Windows-native PyInstaller ONEDIR** bundle (torch-cpu,
    faiss-cpu, llama-cpp-python all install on Windows), shipped as a Tauri **sidecar**; Rust spawns +
    supervises it. This is the only way to get a double-click Windows app with no WSL dependency.
- **Path B — Everything in WSL (WSLg).** Build Tauri inside WSL with WSLg GUI. Rejected: Tauri's
  supported, reproducible target is Windows-MSVC; WSLg GUI/webkitgtk is fragile and not how the app
  ships. Good only for a throwaway demo.

**Recommendation: Path A.** Dev immediately against the WSL backend over localhost (no re-install
friction), and treat the Windows-native PyInstaller sidecar as its own gated sub-step toward shipping.
Decision needed: do we target a **runnable demo desktop app** (Path A dev loop — enough for interviews)
or push all the way to a **packaged Windows installer** (full sidecar + installer, heavier, overlaps
Phase 5)? My lean: get the dev-loop app working and demoable first; packaging is a Phase 5 stretch.

## 3. Toolchain to install (Windows side — needs Pavan; MSVC wants UAC)
- **Rust** via rustup, target `x86_64-pc-windows-msvc`, components rustfmt/clippy/rust-src/
  rust-analyzer; pin via `src-tauri/rust-toolchain.toml`.
- **MSVC Build Tools** (C++ build tools + Windows SDK) — required linker; UAC install, Pavan attends.
- **Node.js LTS + npm** (Windows).
- **Tauri CLI** (`cargo install tauri-cli` or npm `@tauri-apps/cli`), plus `create-tauri-app`.
- **WebView2** runtime (ships with Win11 — verify).
Nothing here touches the WSL env; the WSL venv stays as-is.

## 4. Backend gaps to add before/with the UI (Python, in WSL — no new downloads)
The current API is sequence/query level. The UI needs a **file→incidents workflow**:
- `POST /ingest` — accept an uploaded log file path, run the existing pipeline (reader → redaction →
  Drain3 → sequence builder) to event sequences, persisted to a local SQLite job store.
- `POST /analyze` — score all blocks of a job with the detector, group anomalies into incidents.
- `GET /incidents` / `GET /incidents/{id}` — list + detail (sequence, per-event NLL, top-k, evidence).
- Reuse `/retrieve` + `/investigate` per incident.
- Job/incident persistence in SQLite (local, as per stack). All test-first, same discipline.
This is real Phase-4 backend work (~sub-steps 4.1–4.2) and is the bridge the screens render.

## 5. Rust scope (frozen, from skill — cap ~3 of Phase-4 days)
- Tauri shell + app lifecycle.
- **Backend process manager**: spawn the Python backend, health-check (`/health`), graceful stop,
  and **kill the whole process tree on exit/crash via a Windows Job Object** (no orphans).
- Scoped file access: user-picked files (dialog) + app data dir only.
- PyO3+maturin native module: ONLY if profiling later proves a win; first to cut if time-short.
- No `unsafe` without documented justification. Gates: cargo fmt --check, clippy -D warnings,
  nextest, cargo audit, cargo deny, cargo machete.

## 6. Frontend (React + TS + Vite + Tailwind)
Screens (MVP = first three; Model Lab if time):
1. **Command Center** — import a log, job status, anomaly stats, model status (from /health).
2. **Log Explorer** — browse parsed events, filter by template, follow a block's sequence.
3. **Incident Investigator** — the suspicious sequence, per-event NLL heat, top-k predictions
   (explainability D1), and the grounded investigation (cited passages, abstention shown honestly).
4. **Model Lab** (stretch) — training curves, PR-AUC/ROC, threshold, LSTM-vs-baseline, from the
   experiment registry + stage docs.
Libraries: TanStack Query (API state), Recharts (curves/heat), TanStack Virtual (large log lists),
SSE later for live progress. No component talks to the OS — only to the backend over HTTP.

## 7. Security (from SECURITY.md + skill)
- Frontend gets **no general shell**; only the named Python sidecar may run, args validated.
- Tauri capabilities: MVP plugins dialog, fs (scoped), shell (sidecar allowlist only); each plugin a
  capability file under `src-tauri/capabilities/` with minimal perms + a one-line reason.
- LLM never executes commands or modifies config (already enforced server-side).
- Backend bound to 127.0.0.1 only.

## 8. Build order (gated; each sub-step test-first where code)
1. **4.1** backend workflow endpoints (/ingest, /analyze, /incidents) + SQLite job store. Gate: tests + a curl walkthrough on a small log.
2. **4.2** `create-tauri-app` scaffold on Windows (React/TS/Vite/Tailwind). **TOOLCHAIN GATE** (installs above). Gate: blank window runs on Windows.
3. **4.3** Rust backend process manager (spawn/health/stop/Job-Object tree-kill), dev-mode against WSL or local backend. Gate: window boots backend, /health green in UI.
4. **4.4** Command Center + Log Explorer against the API (TanStack Query). Gate: import → see events/stats.
5. **4.5** Incident Investigator (sequence view, per-event NLL, grounded investigation with citations + abstention). Gate: full workflow on a sample incident.
6. **4.6** Model Lab (stretch).
7. **4.7 (ship, optional/Phase 5)** PyInstaller ONEDIR Windows backend + Tauri sidecar (triple-suffixed binary; ship `_internal` + model as bundled resources; spawn from resource path — verify current Tauri sidecar docs). Then installer.

## 9. Risks
- **Windows Python env rebuild for shipping**: torch-cpu + faiss + llama-cpp-python + model (~2–3 GB)
  as a PyInstaller onedir is the heaviest unknown; keep it as its own gate (4.7), not blocking the
  dev-loop app.
- **MSVC install** needs UAC + time (Pavan attends).
- **llama-cpp-python on Windows** may need prebuilt wheels or MSVC compile — verify at 4.7.
- WSL↔Windows localhost in dev: confirm the port is reachable from Windows early (4.3).
- Rust time-box: cut PyO3 module, then Model Lab, if late.

## 10. Decisions needed from Pavan
1. Approve **Path A** (dev split, ship-native later) vs Path B.
2. Target a **runnable demo app** now, or push to a **packaged Windows installer** (heavier)?
3. OK to install the **Windows toolchain** (Rust + MSVC Build Tools + Node + Tauri CLI) when we reach 4.2 — MSVC needs UAC and your attendance.
4. Start Phase 4 at **4.1 (backend workflow endpoints, no installs)** while you line up the toolchain? That keeps momentum with zero Windows-install friction.
