# PyInstaller spec for the ANOMLUME backend sidecar (ONEDIR).
# Build:  .venv\Scripts\pyinstaller anomlume_sidecar.spec --noconfirm
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []

# whole backend package (lazy in-function imports aren't seen by static analysis)
hiddenimports += collect_submodules("backend")

# heavy ML / data libraries — bundle data + binaries + submodules
for pkg in (
    "torch",
    "faiss",
    "sentence_transformers",
    "transformers",
    "kernels",
    "tokenizers",
    "huggingface_hub",
    "safetensors",
    "pyarrow",
    "sklearn",
    "scipy",
    "joblib",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    except Exception:
        pass

# uvicorn / asgi dynamic imports
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "anyio",
    "h11",
    "httptools",
    "websockets",
    "drain3",
]

a = Analysis(
    ["server.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "PySide6", "PyQt5", "IPython", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="anomlume-backend",
    debug=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="anomlume-backend",
)
