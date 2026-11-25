# Hermes integrations review (2026-11-25) — NOTHING installed

## Skills
Already present and sufficient: test-driven-development, systematic-debugging, requesting-code-review, github, simplify-code, codebase-inspection, spike, python-debugpy.
New, authored by Alpha (project-specific, not downloaded): anomlume-project, anomlume-rust-tauri, anomlume-pytorch-sequence, anomlume-rag-retrieval, anomlume-testing-release.
Reviewed, NOT installed: community `peditx/tauri-skills` (54 stars, unvetted, broad scope "Rust+React+Python+MCP+CI"). Our own narrower skills carry our security rules instead.
Bundled Hermes catalog has no Rust/Tauri/PyTorch skill.

## MCP candidates
| Server | What | Official/Community | Auth | Network | Free | Verdict |
|---|---|---|---|---|---|---|
| DeepWiki MCP (mcp.deepwiki.com, by Cognition/Devin) | Wiki + Q&A over PUBLIC GitHub repos (e.g. read deep-loglizer, Drain3, tauri source) | Vendor-hosted, not Anthropic/Tauri | none for public repos | Yes: queries sent to mcp.deepwiki.com | Yes | OPTIONAL. Useful for reading competitor/library internals. Never send private code. Add on Pavan's OK. |
| GitHub | repo inspection | existing `github` skill + authenticated `gh` (v2.102 Win / 2.105 WSL) | gh login | Yes | Yes | Use existing; no new MCP. |
| Composio 'alpha' | Calendar/Drive/Notion etc. | Community aggregator | API key | Yes | - | Irrelevant to Anomlume; stays disabled. |

## Docs research
Official docs read: Tauri v2 shell plugin permissions (scoped allow-execute with sidecar flag + arg validators). Sidecar page (v2.tauri.app/develop/sidecars/) was unreachable; re-verify externalBin + PyInstaller onedir at Phase 4.
