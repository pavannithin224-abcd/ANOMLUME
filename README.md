# ANOMLUME

**Local-first log intelligence & incident investigation.** ANOMLUME ingests raw application
logs, learns what *normal* looks like, flags anomalous blocks, and explains them against a
grounded knowledge base — all running on your own machine.

> **Honest scope:** detection AND retrieval run fully locally and privately (the bge embedder is bundled — no network needed). The optional LLM explanation
> layer is off by default; it can be enabled with a local model or (later) a cloud provider you
> configure. ANOMLUME is *local-first and private by default* — not a cloud service.

---

## Screenshots

**Command Center** — import a log, see the PULSE anomaly signal, flagged incidents, and the Grounded Investigator's per-event analysis (expected vs. actual event, NLL spike):

![Command Center](docs/screenshots/01-command-center.png)

**Model Lab** — the frozen, test-once evaluation: PR-AUC, ROC, retrieval quality, and PULSE vs. baselines:

![Model Lab](docs/screenshots/02-model-lab.png)

| Settings — pluggable LLM provider | Log Explorer — raw lines + event IDs |
|---|---|
| ![Settings](docs/screenshots/03-settings.png) | ![Log Explorer](docs/screenshots/05-log-explorer.png) |

**Knowledge Base** — the HDFS reference docs the Investigator cites from:

![Knowledge Base](docs/screenshots/04-knowledge-base.png)

---

## What it does

```
raw log → masking → Drain3 templating → event IDs → per-block sequences
        → PULSE (LSTM next-event predictor) → NLL score → calibrated threshold
        → incidents → hybrid retrieval (BM25 + FAISS + RRF) → Grounded Investigator
```

- **PULSE** — a trained LSTM next-event predictor (DeepLog-style, self-supervised on *normal*
  traffic). PULSE alone decides what is anomalous. It does **not** use an LLM to make that call.
- **Grounded Investigator** *(optional)* — a retrieval-augmented explainer (Qwen2.5-1.5B,
  off-the-shelf weights + our grounding + a cite-or-abstain verifier). It explains evidence; it
  never decides anomalies and never executes commands.

### Hard rules (by design)
1. The LLM never decides anomalies — **PULSE decides**.
2. Detection works with **no LLM and no retrieval**.
3. The LLM never executes commands.
4. No paid APIs by default.

---

## Install (Windows)

Download the installer from Releases and run **`ANOMLUME_x.y.z_x64-setup.exe`**. The app ships
its own backend — **no Python, no manual server, no terminal.** Launch it and it starts the local
engine itself.

First launch loads the model and takes a few seconds (you'll see "Starting local engine…").

---

## Use

1. **Command Center** — point it at a log file and click **Ingest & Analyze**.
2. Watch the **PULSE run signal**; review flagged blocks in the incident table.
3. **Incidents** — browse/sort/filter every flagged block; click one to investigate.
4. **Log Explorer** — browse raw lines with their event IDs; search; filter to anomalies only.
5. **Model Lab** — the frozen evaluation numbers (PR-AUC, ROC, baselines, operating points).
6. **Knowledge Base** — the reference docs the investigator cites.

---

## Enabling the Grounded Investigator

By default the Investigator **abstains** — it finds and shows the evidence but does not write an
explanation (detection + retrieval are fully local and always on). Open **Settings** in the app to
choose who writes the explanation:

| Provider | What it is | Privacy |
|---|---|---|
| **None** (default) | evidence only; abstains | fully local |
| **Local — Ollama** | install [Ollama](https://ollama.com), run `ollama pull qwen2.5:1.5b` | fully local / offline |
| **Anthropic** | your Claude API key | evidence passages sent to Anthropic |
| **OpenAI** | your OpenAI API key | evidence passages sent to OpenAI |

Pick a provider, fill in the model/endpoint or API key, and hit **Test connection**. Keys are
stored only on your machine (`%LOCALAPPDATA%\com.dell.anomlume-desktop\llm_config.json`), never in
the project or the repo. Regardless of provider: **PULSE decides anomalies, not the LLM**; the LLM
never runs commands; and every answer passes the cite-or-abstain verifier.

---

## Developer setup

```bash
# backend (Linux/WSL)
uv venv && uv sync
PYTHONPATH=. uv run uvicorn backend.api.app:default_app --factory --host 0.0.0.0 --port 8000

# frontend (Windows)
cd desktop && npm install && npm run dev        # http://localhost:1420
```

Datasets and large models are **not** in git — see `scripts/` for download + attribution.

---

## Tech

PyTorch (LSTM), Drain3, FAISS + BM25 (hybrid retrieval, RRF), sentence-transformers (bge-small, bundled for offline use),
FastAPI, Tauri 2 (Rust) + React/TypeScript. Backend packaged as a PyInstaller sidecar the desktop
app spawns and supervises.

## Attribution

- Log data derived from **LogHub** (HDFS) — CC-BY-4.0.
- Knowledge-base reference material — Apache-2.0.
- Qwen2.5-1.5B — used off-the-shelf under its model license (no fine-tuning performed).

## License

See `LICENSE`. Third-party notices in `NOTICE`.
