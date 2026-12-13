# Security Policy

## Security Guarantees in UltronForge

- **Token Hygiene:** `HF_TOKEN` and `GITHUB_TOKEN` are never written to recipes, manifests, or logs, and are scrubbed from streamed subprocess output.
- **Opt-In Remote Code:** `trust_remote_code` defaults to `False` everywhere.
- **Sandboxed Studio IDE:** Local Studio binds to `127.0.0.1` by default, enforces strict workspace path-traversal checks, restricts writes to `recipes/` and `runs/`, and runs CLI commands strictly from an allowlist with `shell=False`.
- **Authenticated Tunnel Serving:** `ultronforge serve` supports `--api-key` Bearer authentication when exposing endpoints over public tunnels.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories rather than opening a public issue. Include steps to reproduce and affected versions.
