<p align="center">
  <img src="docs/assets/banner.svg" alt="UltronForge Banner" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Version-1.3.1-0EA5E9?style=for-the-badge" alt="Version 1.3.1" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenAI_%26_vLLM-Compatible-10A37F?style=for-the-badge" alt="OpenAI and vLLM Compatible" />
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-62%2F62_Passing-22C55E?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" /></a>
</p>

<p align="center">
  <strong>Universal 1-to-1 Open-Source LLM Compression, Adaptive Fidelity Verification, Low-VRAM On-the-Fly Runtime &amp; Instant OpenAI/Ollama Tunnel Server.</strong>
</p>

---

## Overview

Modern frontier open-weight LLMs (Sparse MoE, 3D Fused MoE, Hybrid Linear + Full Attention, Native MTP, and Per-Layer N-Gram Embedding models) routinely span **70 GB – 600+ GB**, locking them behind enterprise multi-GPU server clusters.

**UltronForge** compresses any open-weight Hugging Face, Ollama, or local checkpoint into a **single high-fidelity, single-GPU-ready artifact** that mirrors the source model's exact architecture 1:1—supporting both our unified **ULTRON-X v5.0 Adaptive SVQ HSR-Codec** and the full **GGUF (`llama.cpp` + `imatrix`)**, **FP8**, **HQQ**, and **BitsAndBytes** ecosystem.

```mermaid
flowchart LR
    A["Universal Input<br/>HF URL · Repo ID · Ollama Tag · Local"] --> B["Resolver & Dynamic<br/>Arch Introspector"]
    B --> C{"1-to-1 Compression Engine<br/>(Zero-Blob Streaming / Spillover)"}
    C --> D["ULTRON-X v5.0 Adaptive SVQ<br/>3D & 2D DeltaMoE + Zipfian LRU"]
    C --> E["GGUF + imatrix<br/>Mixed-Precision"]
    C --> F["FP8 (2D+3D MoE)<br/>HQQ · BNB · BF16"]
    D --> G["Hugging Face Hub Publisher<br/>Measured Card + Loader v3"]
    E --> G
    F --> G
    G --> H["Fidelity Auditor &<br/>OpenAI/Ollama Tunnel Server"]
```

---

## Core Innovations

### 1. ULTRON-X v5.0 HSR-Codec *(Adaptive Spherical Vector Quantization + Shared-Subspace DeltaMoE)*
- **Byte-Aligned Adaptive Spherical Vector Quantization (`SVQ-2D / SVQ-3D / SVQ-4D`, `v1.3.0`):** Replaces scalar rounding & ternary bit-packing with an L1-cached 256-centroid `(256, D)` GPU-adapted codebook over Hadamard-rotated residuals (`1 uint8 byte = D weights`, **zero integer divisions**). Measured on heavy-tailed outlier activations: **`SVQ-3D`** (`3.03 bpw`) achieves **4.28× lower activation-output MSE** than Base-3 (`13.90 dB`, `cos = 0.984`), while **`SVQ-2D`** (`4.37 bpw`) reaches **`20.89 dB` (`cos = 0.9968`) — beating uniform 4-bit `INT4` by 2.23× lower MSE!**
- **Dynamic Boundary-Layer Sensitivity + Lossless Ultra-Sparse Attention (`v1.3.0`):** Automatically boosts the first 3 and last 3 MoE layers (`SVQ-2D` in `EXTREME`, `SVQ-3D` in `HYPER`), keeps ultra-sparse Full Attention (`q/k/v/o_proj`) and PLE key/value projections in 100% lossless BF16, shrinks low-utility Tucker cores automatically on high-rank experts, and upgrades CPU-resident PLE N-Gram tables to 2D row-aligned `SVQ-2D/3D` (`20.7 dB`, `0 GB GPU VRAM`, 10× faster CPU lookups).
- **Zero-Division Embedded Triton GPU Kernels (`triton_svq.py` + `ultron_x_loader.py` v5.0):** Compiles `tl.static_range(0, D)` unrolled zero-copy `expert_ids` Triton GEMV directly inside the Hugging Face checkpoint's standalone `ultron_x_loader.py` so published models run at full GPU speed **without requiring the UltronForge repository**.
- **3-Tier Fused Kernel Engine (Native CUDA C++ -> Triton -> PyTorch Factored, `v1.1.0`):** Computes shared $x W_{\text{mean}}^T$, $x V^T$, and $x H$ **once per layer** across all active experts and dispatches through our JIT-compiled native CUDA C++ fused kernel (`ultron_x_fused.cu` — warp-reduced register-level Base-3 + atomicAdd COO sparse FP16 outliers) -> Fused Triton Base-3 -> Zero-Materialization PyTorch fallback (**7.93x decode speedup**, $< 10^{-5}$ error).
- **OCP Microscaling `MXFP4` & `NVFP4` On-the-Fly Dequantizer (`v0.7.0`):** Natively ingests modern 4-bit Microscaling (`E2M1` + `UE8M0` / `FP8 E4M3`) checkpoints in both flat and blocked 4D layouts alongside `BF16`, `FP16`, `FP32`, and `Block-FP8`.
- **Universal 2D Separated-Expert `DeltaMoE` Streaming (`v0.8.0`):** Automatically detects and cross-shard stacks separated 2D MoE experts (**Mixtral, DeepSeek-V3/R1, Qwen3-MoE, Kimi K2.5**) into shared-subspace `ultron_x_deltamoE_2d` banks—running Zero-Materialization Factored GEMV through lightweight `UltronXDeltaMoELinear` drop-ins with zero duplicated shared bases.
- **Zipfian Hot-Expert LRU Cache + Async CUDA Stream Lookahead Prefetcher (`v0.8.0`):** Pins shared $(W_{\text{mean}}, U, V)$ bases in GPU VRAM while caching only the hot Zipfian subset of expert cores in VRAM (`expert_cache_fraction`) and asynchronously DMA-prefetching Layer $L+1$ experts from pinned host RAM via `LookaheadExpertPredictor`.
- **1-Pass Activation Hessian Calibration + Post-Residual Exact Error Cancellation (`v0.8.0`):** Optional forward-hook diagonal Hessian calibrator ($H_{jj} = \mathbb{E}[X_j^2]$) paired with post-Hadamard residual outlier rescue ($W_{\text{est}} = W_{\text{core}} + \hat{Z}H + \text{Sparse}(R - \hat{Z}H)$) eliminates inverse-Hadamard quantization noise bleed on outlier channels—delivering a measured **10.3x reduction in activation-output MSE** (cosine `0.925 -> 0.993`) at **zero extra storage bytes**.
- **Zero-RAM Batched On-the-Fly Inference (`ultron_x_loader.py` v3.1):** Instantiates models on `torch.device("meta")` (0 bytes allocated), serves massive N-gram tables via **O(1) bit-exact row slicing** directly from CPU RAM (0 GB VRAM), and supports 3D Fused MoE, 2D Separated-Expert DeltaMoE, and Dense layers out-of-the-box.

### 2. Reproducible Public Benchmark Arena (`ultronforge bench --arena`)

<p align="center">
  <img src="docs/assets/benchmark_pareto.svg" alt="UltronForge 3-Architecture Pareto Benchmark Arena" width="100%" />
</p>

Measured head-to-head in live PyTorch across three frontier topologies (`ultronforge bench --arena --seed 42`):

| Architecture | Method | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Pareto |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Dense SwiGLU** | `INT4_RTN` *(4-bit baseline)* | `4.50` | `3.56x` | `0.01888` | `89.2%` | - |
| **Dense SwiGLU** | `INT2_RTN` *(2-bit baseline)* | `2.50` | `6.40x` | `0.34914` | `41.9%` | YES |
| **Dense SwiGLU** | **`ULTRON_X_EXTREME`** | **`3.44`** | **`4.66x`** | **`0.00358`** | **`89.8%`** | **YES** |
| **Dense SwiGLU** | **`ULTRON_X_HYPER`** | **`3.31`** | **`4.83x`** | **`0.00845`** | **`91.9%`** | **YES** |
| **2D MoE (16E top-2)** | `INT4_RTN` *(4-bit baseline)* | `4.50` | `3.56x` | `0.01288` | `89.9%` | - |
| **2D MoE (16E top-2)** | `INT2_RTN` *(2-bit baseline)* | `2.50` | `6.40x` | `0.26767` | `36.2%` | - |
| **2D MoE (16E top-2)** | **`ULTRON_X_EXTREME`** | **`3.99`** | **`4.01x`** | **`0.00213`** | **`96.4%`** | **YES** |
| **2D MoE (16E top-2)** | **`ULTRON_X_HYPER`** | **`2.05`** | **`7.82x`** | **`0.01106`** | **`90.6%`** | **YES** |
| **3D MoE + PLE N-Gram** | `INT2_RTN` *(2-bit baseline)* | `2.50` | `6.40x` | `0.31641` | `54.4%` | - |
| **3D MoE + PLE N-Gram** | **`ULTRON_X_EXTREME`** | **`3.41`** | **`4.69x`** | **`0.02517`** | **`78.3%`** | **YES** |
| **3D MoE + PLE N-Gram** | **`ULTRON_X_HYPER`** | **`1.50`** | **`10.67x`** | **`0.11597`** | **`57.2%`** | **YES** |

> On 2D Separated-Expert MoE, **`ULTRON_X_HYPER`** (`2.05 bpw`, **7.82×** smaller than BF16) beats uniform 4-bit `INT4_RTN` (`4.50 bpw`) in both Logit KL-Divergence and Top-1 Agreement at **less than half the size**—and delivers **24× lower KL** and **+54.4% higher Top-1** than `INT2_RTN`.

### 3. Complete Format & Fidelity Matrix

| Format Family | Target Format | Typical Ratio vs BF16 | Intelligence Retention Profile | Best Runtime Ecosystem |
| :--- | :--- | :---: | :--- | :--- |
| **Lossless / Near-Lossless** | `FP8_E4M3` *(2D + 3D MoE)* | **~2.0x** | Virtually indistinguishable (~99.8% parity) | `vLLM`, `SGLang`, `Transformers` |
| **ULTRON-X v5.0** | `ULTRON_X_ULTRA` | **~3.8x – 4.2x** | Studio Parity: Adaptive `SVQ-2D` (`20.89 dB`, **2.23× lower MSE than INT4**) | `ultron_x_loader.py`, `ultronforge serve` |
| **ULTRON-X v5.0** | `ULTRON_X_EXTREME` *(Recommended)* | **~5.0x – 6.2x** | Near-BF16 Parity Sweet Spot: `SVQ-3D` + Boundary `SVQ-2D` + Lossless Attention | `ultron_x_loader.py`, `ultronforge serve`, `vLLM` |
| **ULTRON-X v5.0** | `ULTRON_X_HYPER` *(Adaptive)* | **~6.0x – 10x+** | Hyper-Density Adaptive: 0-plane -> `SVQ-4D/3D` + Lossless Attention | `ultron_x_loader.py`, `ultronforge serve`, `vLLM` |
| **GGUF Standard** | `Q4_K_M` / `IQ4_XS` | **~3.3x – 3.8x** | Industry-standard balanced 4-bit + Multi-Domain `imatrix` | Ollama, LM Studio, `llama.cpp` |
| **GGUF Compact** | `IQ3_M` / `IQ2_M` | **~4.5x – 6.0x** | Ultra-compact GGUF with protected `Q6_K` output/embeddings | Ollama, LM Studio, `llama.cpp` |

### 4. Production Infrastructure Features
- **Crash-Safe DiskGuard & External Volume Spillover:** Automatically inspects exact checkpoint byte size prior to downloading, purges ephemeral blobs after every shard, isolates staging per format (`publish_staging_<format>`), and supports mounted external cloud/network volumes for massive GGUF conversions.
- **Editorial White & Black Modular Studio Web UI (`v1.1.0`):** Modularized pure-white + obsidian-black workbench (`styles.css` + `app.js` + `index.html`) featuring live model architecture introspection, visual format selector, ULTRON-X Research Lab & 3-Architecture Benchmark Arena, **Built-In Model Chat Playground**, **Live WebSocket CLI Job Streaming** (`/ws/jobs/{id}`), and YAML/Model-Card IDE.
- **Built-in OpenAI & Ollama-Compatible API Server + Public HTTPS Tunnel:** Serve **ULTRON-X**, **GGUF** (`llama-server`), or **Hugging Face** checkpoints via `/v1/chat/completions` (SSE streaming), `/v1/models`, `/api/chat`, and `/api/tags`—with one-click zero-signup Cloudflare Quick Tunneling (`--tunnel`).

---

## Quickstart

### 1. Install Locally

```bash
git clone https://github.com/bamboysan/ultronforge.git
cd ultronforge

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

pip install -e .
# For GPU compression, low-VRAM inference & Hugging Face Hub publishing:
pip install -e ".[gpu]"
```

### 2. Launch UltronForge Studio UI

```bash
ultronforge studio
# Open http://127.0.0.1:8765
```

### 3. CLI Workflows

```bash
# Inspect any model architecture without downloading weights
ultronforge inspect https://huggingface.co/org/model-name
ultronforge inspect "ollama run namespace/model:tag"

# Run reproducible 3-Architecture Benchmark Arena (exports JSON, Markdown & SVG Pareto chart)
ultronforge bench --arena --seed 42 -o runs/bench_arena

# Benchmark any live ULTRON-X / HF checkpoint or OpenAI API endpoint (Perplexity, KL vs BF16, GSM8K, tok/s)
ultronforge bench --model ./publish_staging_ultron_x_hyper --reference ./source_checkpoint

# Run live head-to-head mathematical proof (ULTRON-X vs INT4, INT2, BitNet 1.58, ASVD)
ultronforge prove

# Compress 1-to-1 with optional 1-pass Auto-Hessian calibration and publish directly to Hugging Face Hub
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_X_HYPER \
  --auto-hessian-calib \
  --storage auto \
  --push-to-hub "username/my-compressed-model"

# Audit real numerical & activation-output fidelity (Original vs Compressed)
ultronforge verify ./source_checkpoint ./publish_staging_ultron_x_hyper

# Serve any ULTRON-X, GGUF, or HF model (URL or Repo ID) as an OpenAI/Ollama API + Public HTTPS Tunnel
ultronforge serve "https://huggingface.co/username/my-compressed-model" --port 8000 --tunnel
```

### 4. Cloud / Google Colab Notebooks

1. **Compress, Verify & Publish (5-Cell Runner):** Open [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb) in Google Colab (**GPU** runtime):
   - **Cell 1:** Clone / update UltronForge & install GPU dependencies.
   - **Cell 2:** Configure `MODEL_INPUT`, select 1 `OUTPUT_FORMAT` (`ULTRON_X_HYPER`, `ULTRON_X_EXTREME`, `GGUF`, `FP8`, etc.), toggle optional `AUTO_HESSIAN_CALIB` or External Volume Spillover (Google Drive), and set `HF_REPO_ID`.
   - **Cell 3:** Execute live-streaming compression with progress bars, ETA, and automatic Hugging Face Hub release.
   - **Cell 4:** Run real Original-vs-Compressed fidelity audit + live low-VRAM chat test.
   - **Cell 5 (Standalone — can run directly after Cell 1!):** Download & serve **ANY** Hugging Face URL/Repo ID (`ULTRON-X`, `GGUF`, or HF) as an **OpenAI & Ollama-Compatible API Server + Public HTTPS Tunnel**.
2. **1-Click Serve Any Model from Hugging Face → Tunnel (2-Cell Runner):** Open [notebooks/serve_ultronforge_colab.ipynb](notebooks/serve_ultronforge_colab.ipynb) when you only want to download an already-compressed model from Hugging Face and immediately get a public OpenAI/Ollama HTTPS Tunnel URL (zero compression needed!).

---

## Testing & Verification

```bash
pip install -e ".[dev]"
pytest -v
```

---

## Documentation, Whitepaper & Community

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — **ULTRON-X v4.0 Technical Whitepaper** (math derivations, benchmarks & BibTeX)
- [docs/VLLM_INTEGRATION.md](docs/VLLM_INTEGRATION.md) — **Production Serving Guide** (`ultronforge serve`, `vLLM` plugin, OpenAI/Ollama SDK, HTTPS Tunnel)
- [docs/LAUNCH_PLAYBOOK.md](docs/LAUNCH_PLAYBOOK.md) — **Global Launch Playbook & Open-Core Blueprint**
- [CHANGELOG.md](CHANGELOG.md) — Release history and engineering milestones (`v0.4.0` → `v1.0.0`)
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contribution guidelines and development workflow
- [SECURITY.md](SECURITY.md) — Security architecture and vulnerability reporting
- [LICENSE](LICENSE) — MIT License

### Citation

```bibtex
@software{ultronforge2026,
  title   = {UltronForge: Sub-2-Bit Cross-Expert Factored MoE Compression and Zero-Materialization Runtime},
  author  = {UltronForge Contributors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/bamboysan/ultronforge}
}
```
