# ANOMLUME backend sidecar

Builds the detection+retrieval backend into a standalone Windows executable the desktop app
spawns automatically (no Python needed by the end user). The optional local LLM (llama-cpp) is
NOT bundled; it is an add-on.

## Build (Windows)

    python -m venv .venv
    .venv/Scripts/python -m pip install -r requirements.txt
    # rsync the repo backend/ package next to this dir, then:
    .venv/Scripts/pyinstaller anomlume_sidecar.spec --noconfirm

Output: dist/anomlume-backend/ (PyInstaller ONEDIR). The desktop build bundles it via
tauri.conf.json resources.

Runtime env vars: ANOMLUME_RESOURCES (model/vocab/parser/KB), ANOMLUME_DATA (writable), ANOMLUME_PORT.
