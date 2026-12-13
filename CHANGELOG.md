# Changelog

All notable changes to **UltronForge** are documented in this file.

## [0.6.0] - 2026-12-13
### Added
- **Adaptive Energy-Guarded Fidelity Floor (`ULTRON-X v3.0`):** Probes every 3D MoE layer in milliseconds and automatically escalates high-rank specialized layers from 0-plane to 1-plane Hadamard Base-3 so no layer collapses below the cosine fidelity floor ($\ge 0.90$).
- **Real PyTorch End-to-End Test Suite (`tests/test_ultron_x_pytorch.py`):** Tests adaptive guard escalation, batched `UltronXFusedMoEExperts`, bit-exact O(1) `UltronXShardedNgramEmbedding`, streaming compression, and `verify_ultron_x_checkpoint` with live PyTorch tensors.
- **Commercial-Grade Studio Web UI & Brand Identity:** Complete redesign of UltronForge Studio (`src/ultronforge/web/static/index.html`) with bespoke SVG logo, favicon, GitHub hero banner, interactive ULTRON-X Research Lab bar charts, and Serve & Tunnel configurator.
- **Open-Source Repository Standards:** Added GitHub Actions CI (`.github/workflows/ci.yml`), issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and upgraded `README.md`.

### Fixed
- Fixed missing lazy `import torch` inside `_spectral_leverage_salience_pt` (caught by real PyTorch end-to-end stress tests).
- Fixed unconditional `huggingface_hub` import in `stream_compress_hf_to_ultron_x` when compressing local offline checkpoints.

## [0.5.0] - 2026-12-13
### Added
- **ULTRON-X v3.0 Spectral-Leverage Salience** and **Batched Tensor-Core Active-Expert Reconstruction**.
- **Universal OpenAI & Ollama-Compatible API Server + Cloudflare Quick Tunnel** (`ultronforge serve`).
- **External Cloud Storage Spillover** support in Colab 5-cell notebook & CLI (`--external-dir`).
- Format-isolated staging directories (`publish_staging_<format>`), 3D MoE FP8 support, explicit AWQ/GPTQ handling, and measured sizes in Hugging Face Model Cards.

## [0.4.0] - 2026-12-12
### Added
- **ULTRON-X HSR-Codec** (Shared FP16 Mean Expert + Cross-Expert Tucker INT8 Core + Sparse FP16 Salient Outliers + Base-3 5-trits-per-byte packing + PLE N-Gram table codec).
- Standalone On-the-Fly Low-VRAM loader (`ultron_x_loader.py`) and streaming fidelity verifier (`ultron_x_verify.py`).
