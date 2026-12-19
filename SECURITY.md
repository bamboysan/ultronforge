# Security Policy

## Security Guarantees in UltronForge

- **Token Hygiene:** `HF_TOKEN` and `GITHUB_TOKEN` are never written to recipes, manifests, or logs, and are scrubbed from streamed subprocess output.
- **No `shell=True` Subprocess Execution:** External tool invocations (`git`, `cmake`, `convert_hf_to_gguf.py`, `llama-imatrix`, `llama-quantize`, `llama-server`, and Web Studio allowlisted CLI commands) execute directly with argv arrays (`shell=False`) to prevent shell command injection.
- **Strict Opt-In Remote Code:** `trust_remote_code` defaults to `False` everywhere. Checkpoints containing custom `auto_map` / `.py` code fail safely with `PermissionError` unless the user explicitly opts in (`--trust-remote-code`). Automatic `pip install` of arbitrary packages parsed from checkpoint errors is disabled.
- **Sandboxed Local Studio (`ultronforge studio`):** Binds to `127.0.0.1` by default, enforces workspace path-traversal checks, restricts writes to `recipes/` and `runs/`, blocks cloud metadata / link-local SSRF targets in `/api/chat/proxy` and `/api/chat/stream`, and runs CLI commands strictly from an allowlist with `shell=False`. **Do not expose Studio directly to untrusted public networks.**
- **Authenticated Serving (`ultronforge serve`):** Supports `--api-key` Bearer authentication across both OpenAI and Ollama endpoints when exposing servers over public tunnels.
- **Safe Deserialization:** All YAML recipes use `yaml.safe_load`; weights are streamed via `safetensors`.

## Important Operational Notice (Code-Execution Benchmarks)

Running coding benchmarks (`HumanEval+`, `LiveCodeBench`, or `ultronforge bench --anti-lobotomy`) executes model-generated Python snippets inside isolated Python subprocesses (`python -I`, stripped environment, wall-clock timeout). Subprocess timeouts are **not** an OS-level security container — always run coding benchmarks against untrusted model weights inside a disposable container, VM, or cloud sandbox (such as Google Colab).

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories rather than opening a public issue. Include steps to reproduce and affected versions.
