# Changelog

All notable changes to **UltronForge** are documented in this file.

## [0.7.0] - 2026-12-13 (Milestone 1 — Speed & Frontier Input)
### Added
- **Zero-Materialization Factored MoE GEMV (`src/ultronforge/kernels/factored_moe.py` & `ultron_x_loader.py` v3.0):** Computes shared $x W_{\text{mean}}^T$, $x V^T$, and Hadamard projections **once per layer** across all active experts, combining tiny $(r_u \times r_v)$ core GEMVs + zero-materialization sparse FP16 outlier scatter-add — measured **7.93x faster** at Qwen4 dimensions (`1024 x 2048`, top-8, $T=1$) with $< 3 \times 10^{-6}$ max diff!
- **Fused Triton Base-3 LUT GEMV Kernel (`src/ultronforge/kernels/triton_base3.py`):** Decodes 5-trits-per-byte `uint8` weights directly inside GPU SRAM registers with automatic PyTorch CPU/MPS fallback.
- **OCP Microscaling `MXFP4` (E2M1 + UE8M0) & `NVFP4` On-the-Fly Dequantizer (`src/ultronforge/compress/mxfp4.py`):** Full support for flat and blocked 4D microscaling checkpoints wired into `introspector.py`, `ultron_x_stream_pt.py`, and `runner.py`.
- **Milestone 1 Real PyTorch Tests (`tests/test_v07_kernels_mxfp4.py`):** Verifies mathematical equivalence, real decode speedup, and end-to-end MXFP4 → ULTRON-X streaming compression.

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
