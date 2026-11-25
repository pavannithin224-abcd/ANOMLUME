# ANOMLUME Security Policy (design, pre-implementation)

## Tauri 2 least privilege
- Capabilities live in `src-tauri/capabilities/*.json`; one file per window, minimal permissions, each with a documented reason.
- MVP plugins only: `dialog` (native open/save), `fs` (scoped), `shell` (sidecar allowlist). Later, if needed: `store`, `window-state`, `opener`, `notification`. `process` only if lifecycle needs it.
- **Shell**: no `shell:allow-execute` without a scope. Scope = ONE entry: the Python sidecar (`"sidecar": true`), fixed args, validators for any variable arg. Never `sh`/`cmd`/`powershell`. No frontend control that accepts a command string.
- **fs**: only user-selected files (via dialog) and the app data dir. No `$HOME`, no drive-wide globs. Reports saved only to a user-picked path.
- Never expose Tauri commands that take a path/command and act on it unvalidated. Validate in Rust, not in JS.
- CSP strict: no remote scripts; the webview talks only to `127.0.0.1` backend.

## Python backend
- FastAPI binds 127.0.0.1 only, random or configured port; per-launch auth token passed by Rust to the sidecar and required on every request (prevents other local processes/webpages calling the API).
- Uploaded/processed logs: mask secrets/PII (IPs, emails, tokens) before indexing/prompting; raw logs never leave the machine.
- LLM: suggestions only. It cannot call tools, run commands or edit configs. Citations deterministically verified.
- No paid APIs, no telemetry, no cloud calls except explicit dataset/model downloads the user approves.

## Supply chain
- Rust: `cargo audit`, `cargo deny check` (licences + advisories), `cargo machete`; vet each crate (maintenance, maintainer, licence, dep tree). No `unsafe` without written justification.
- Python: `uv` lockfile, `pip-audit`, licence check; pin versions.
- JS: `npm audit`, lockfile committed, minimal deps.
- Secret scan (e.g. gitleaks) before every push; `.gitignore` excludes datasets, checkpoints, `.env`.
- GitHub Actions: pinned action versions, least-privilege `permissions:`.
- Datasets: LogHub research/academic use, cite papers, keep out of git.
- Third-party Hermes skills/MCP: review source and permissions before installing (community `peditx/tauri-skills` reviewed as NOT installed; we author our own).
