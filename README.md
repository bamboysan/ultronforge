# UltronForge

**Universal Open-Source 1-to-1 High-Fidelity LLM Compression, Low-VRAM On-the-Fly Runtime & OpenAI/Ollama-Compatible Serving Platform.**

UltronForge shrinks enterprise-scale open-weight Large Language Models (Dense, Sparse MoE, 3D Fused MoE, Hybrid Linear+Full Attention, Multi-Token Prediction, and Per-Layer N-Gram Embedding architectures) into lightweight, single-GPU-ready artifacts—supporting both our research-grade **ULTRON-X v3.0 HSR-Codec** and standard **GGUF (`llama.cpp` + `imatrix`)**, **FP8**, **HQQ**, and **BitsAndBytes** formats.

---

## Key Capabilities & Innovations

### 1. ULTRON-X v3.0 HSR-Codec *(Extreme Architecture-Aware Compression)*
A unified zero-blob shard-by-shard GPU codec engineered to compress massive enterprise checkpoints by **8x–11x+** while preserving original intelligence:
- **3D Fused & 2D Sparse MoE Shared-Basis DeltaMoE:** Extracts a universal FP16 Mean Expert + Cross-Expert Orthonormal Tucker/SVD Subspace + per-expert INT8 Core tensors.
- **Spectral-Leverage & Excess-Kurtosis Salience (`v3.0`):** Zero-pass second-order channel importance proxy preserving heavy-tailed outlier feature channels in sparse FP16 without requiring full-model calibration passes.
- **Block-Hadamard Base-3 Packing (`1.600 bpw`):** Orthogonal Hadamard outlier dispersion + exact 5-trits-per-byte Base-3 compression for dense projections and massive auxiliary PLE / N-gram tables.
- **Lossless Critical-Path Protection:** Keeps `embed_tokens`, `lm_head`, MoE routers, shared experts, linear attention, and norms in native BF16/FP32.
- **Batched On-the-Fly Low-VRAM Inference (`ultron_x_loader.py`):** Uses zero-RAM `meta` skeleton initialization, O(1) row-slice CPU lookup for N-gram tables, and Tensor-Core batched reconstruction of active top-k MoE experts so 100 GB+ checkpoints can run on a single workstation or cloud GPU.

### 2. Full GGUF (`llama.cpp` + `imatrix`) & Standard Format Matrix
- Strict **1 Input → 1 Output (1:1 Architecture Mirror)** across `ULTRON_X_SUB10GB`, `ULTRON_X_EXTREME`, `ULTRON_X_ULTRA`, `Q4_K_M`, `IQ4_XS`, `IQ3_M`, `IQ2_M`, `Q6_K`, `Q8_0`, `FP8_E4M3` (including 3D MoE support), `HQQ`, `BNB`, and `FULL_BF16`.
- Format-isolated staging directories (`publish_staging_<format>`), live streaming build/conversion logs, automatic VRAM-safe `llama-imatrix` offloading with CPU fallback, and sensitivity mixed-precision protection.

### 3. Crash-Safe Storage, External Volume Spillover & Resumable Checkpoints
- Dynamic **DiskGuard** inspects exact checkpoint byte size prior to downloading weights.
- Supports **Zero-Blob Shard-by-Shard Streaming** and seamless **External Volume Spillover** (e.g., mounted cloud drives or network volumes) with automatic `resume_state.json` recovery.

### 4. Built-in OpenAI & Ollama-Compatible API Server + Instant Public HTTPS Tunnel
- Serve any **ULTRON-X**, **GGUF**, or **Hugging Face** model with full OpenAI (`/v1/models`, `/v1/chat/completions` streaming SSE, `/v1/completions`) and Ollama (`/api/tags`, `/api/chat`, `/api/generate`) compatibility plus optional one-click public HTTPS tunneling via `cloudflared`.

---

## Quickstart

### 1. Local Installation & CLI

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e .
# With GPU runtime extras:
pip install -e ".[gpu]"

# Launch local Code-Centric Studio UI
ultronforge studio

# Inspect any model architecture without downloading weights
ultronforge inspect https://huggingface.co/org/model-name
ultronforge inspect "ollama run namespace/model:tag"

# Run live mathematical proof comparing ULTRON-X vs INT4, INT2, BitNet 1.58 & ASVD
ultronforge prove

# Compress & publish directly to Hugging Face Hub (ULTRON-X or GGUF or FP8)
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_X_SUB10GB \
  --storage auto \
  --push-to-hub "username/my-compressed-model"

# Audit real numerical & activation-output fidelity (Original vs Compressed)
ultronforge verify ./source_checkpoint ./publish_staging_ultron_x_sub10gb

# Serve compressed model (ULTRON-X or GGUF) as OpenAI/Ollama API + Public Tunnel
ultronforge serve ./publish_staging_ultron_x_sub10gb --port 8000 --tunnel
```

### 2. Cloud / Google Colab Execution

1. Open [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb) in Google Colab and select a **GPU** runtime.
2. Add `HF_TOKEN` (`Write` scope) in Colab Secrets (and `GITHUB_TOKEN` only if using a private fork).
3. Configure **Cell 2**:
   - Paste any Hugging Face URL, Repo ID, or `ollama run ...` command into `MODEL_INPUT`.
   - Select **1 `OUTPUT_FORMAT`** (`ULTRON_X_SUB10GB`, `Q4_K_M`, `IQ3_M`, `FP8_E4M3`, etc.).
   - Enable `MOUNT_EXTERNAL_STORAGE` / `external_mount_spillover` whenever converting massive checkpoints to GGUF or full formats beyond local disk capacity.
   - Enter your target `HF_REPO_ID` (`username/repo-name`).
4. Run **Cells 1 → 3** to compress & publish, **Cell 4** to verify fidelity and test live chat, and **Cell 5** to expose an OpenAI & Ollama-compatible public HTTPS Tunnel URL.

---

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```
