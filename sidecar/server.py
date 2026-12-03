"""ANOMLUME sidecar entrypoint — runs the FastAPI backend as a bundled native process.

The Tauri app spawns this executable on launch and health-checks 127.0.0.1:8000. Data paths:
  * ANOMLUME_RESOURCES  -> read-only shipped artifacts (model, vocab, parser, knowledge base)
  * ANOMLUME_DATA       -> writable app-data (job store, retrieval index)
Both fall back to sensible defaults so the exe also runs standalone for testing.
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    # Shipped build is self-contained: the bge embedder is bundled under ANOMLUME_RESOURCES,
    # so default to offline and never stall on a Hugging Face network call. Callers can override.
    if os.environ.get("ANOMLUME_RESOURCES"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import uvicorn

    from backend.api.app import create_app
    from backend.api.services import RealServices

    host = os.environ.get("ANOMLUME_HOST", "127.0.0.1")
    port = int(os.environ.get("ANOMLUME_PORT", "8000"))

    app = create_app(RealServices(enable_llm=True))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    # Frozen exe has no console stdin; keep output flushing for the parent to read.
    sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
    main()
