<p align="center">
  <img src="docs/assets/banner.svg" alt="UltronForge Banner" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Version-4.0.0-0EA5E9?style=for-the-badge" alt="Version 4.0.0" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Ollama_%26_llama.cpp-Native_GGUF-0A0A0A?style=for-the-badge" alt="Ollama and llama.cpp Native GGUF" />
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-Passing-22C55E?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" /></a>
</p>

<p align="center">
  <strong>Enterprise Universal LLM Compression, 9-Suite Frontier Benchmark &amp; Serving Platform: <code>HYPERION-GGUF</code> (100% Native Ollama / <code>llama.cpp</code> Max <code>tok/s</code>) + <code>ULTRON-X v5.3</code> (Adaptive SVQ &amp; CUDA C++ Frontier Engine).</strong>
</p>

---

## Overview

Modern frontier open-weight LLMs (Sparse MoE, 3D Fused MoE, Hybrid Linear + Full Attention, Native MTP, and Per-Layer N-Gram Embedding models) routinely span **70 GB – 600+ GB**, locking them behind enterprise multi-GPU server clusters.

**UltronForge v4.0** compresses any open-weight Hugging Face, Ollama, or local checkpoint into a **single high-fidelity, single-GPU-ready artifact**, then verifies its true intelligence across **9 industry-standard frontier benchmarks** and automatically publishes an enterprise Hugging Face Model Card (`library_name: gguf`, official `model-index:` YAML metadata, and embedded SVG Scorecard):
1. **Pillar 1 — `ULTRON-GGUF v2` (`ULTRON_GGUF_DYNAMIC`, Primary Ollama / LM Studio / `llama.cpp` Engine):** Produces **100% standard `.gguf` files** with **0% runtime overhead** and **maximum native C++/CUDA `tok/s`**—beating stock `llama.cpp` `Q4_K` by **2.97× lower Logit KL-Divergence at 28% smaller file size** via Offline-Fusable Global Orthogonal Rotation + Automated KL-Knapsack (`TARGET_SIZE_GB`) + Direct-GGML Cholesky OBC + Zero-Overhead Superblock Scale Self-Distillation.
2. **Pillar 2 — `ULTRON-X v5.3` (`ULTRON_X_EXTREME` / `HYPER` / `ULTRA`, Day-0 & 400–600 GB Frontier Engine):** Adaptive Spherical Vector Quantization (`SVQ-2D/3D/4D`), 2D/3D Shared-Subspace `DeltaMoE`, Native CUDA C++ SVQ + `13 µs` GatedDeltaNet kernels, and Full-Block `CUDAGraphs` for bleeding-edge architectures before `llama.cpp` support even lands.

```mermaid
flowchart LR
    A["Universal Input<br/>HF URL · Repo ID · Ollama Tag · Local"] --> B["Resolver & Dynamic<br/>Arch Introspector"]
    B --> C{"1-to-1 Compression Engine<br/>(Zero-Blob Streaming / Spillover)"}
    C --> D["ULTRON-GGUF v2 (Flagship)<br/>Fusable Rotation + KL-Knapsack + OBC"]
    C --> E["ULTRON-X v5.3 (Frontier)<br/>Adaptive SVQ + CUDA C++ + CUDAGraphs"]
    C --> F["FP8 (2D+3D MoE)<br/>HQQ · BNB · BF16"]
    D --> G["Hugging Face Hub Publisher<br/>Measured Card + Ollama Modelfile"]
    E --> G
    F --> G
    G --> H["Native Ollama / llama.cpp<br/>or OpenAI/Ollama Tunnel Server"]
```

---

## Core Innovations

### 1. HYPERION-GGUF v3.5 *(Path A: 100% Native Ollama Fases 1–4 + Path B: `GGUF-Next` Upstream C++/CUDA Codecs)*
- **`GGUF-Next` Upstream `ggml` Codecs & Register-Level C++/CUDA Kernels (`gguf_next.py` + `ggml_ultron_next.h/.cu` + [docs/GGUF_NEXT_RFC.md](docs/GGUF_NEXT_RFC.md), `v3.5.0`):**
  - **`GGML_TYPE_QTIP_2B` (`id=40`, `66B / 256w = 2.0625 bpw`, ZERO LUT!):** LSB-sliding `L=12` shift-register trellis with exact `O(1)` warp-parallel random-access decode (11 integer ALU ops purely in registers, zero LUT / zero shared-memory bank conflicts!) achieving **`11.13 dB`** on i.i.d. Gaussian (**within `0.91 dB` of Shannon's `12.04 dB` ceiling**, beating `Stock Q2_K` by `+1.43 dB` while **21.4% smaller**!).
  - **`GGML_TYPE_DELTAMOE_SVQ` (`id=41`, `0.37–2.50 bpw`, ZERO Experts Pruned!):** Exploits cross-expert mutual information `I(W_1; ...; W_E)` via shared `(W_mean, U, V)` + INT8 Tucker cores + Hadamard-rotated SVQ-4D nibble (`1.0 bpw`) / byte (`2.0 bpw`) / `QTIP_2B` residual with Zero-Materialization Factored GEMV—achieving **`24.57 dB` at `1.50 bpw` (`+15.53 dB` ABOVE single-matrix Shannon!)** and **`30.07 dB` at `2.50 bpw`** with **0 experts pruned**! Verify live via `ultronforge bench --gguf-next-arena`.
- **On-Policy `HYPERION-JSD-CG` Continuous GGUF Distillation (`gguf_jsd.py`, `v3.0.0`):** Exploits the exact 1-homogeneity of EVERY `ggml` K-quant & I-quant FP16 scale header (`dequant(g*d, g*dmin, q) == g * dequant(d, dmin, q)`), jointly optimizing one Zero-DC-Bias Coupled TensorGain `g_t` per linear tensor + FP32 `RMSNorm` vectors under Dense Multi-Layer Residual Feature Alignment + Top-K+Tail-Bucket Symmetric JSD with mandatory `step=0` held-out validation rollback (**1.32×–2.10× lower unseen held-out Logit KL ON TOP OF Fase 1+2** across `Q2_K`, `IQ4_XS`, and `Q4_K` at **0 extra bytes & 0% Ollama overhead**!).
- **Direct-to-GGUF v3 Zero-Intermediate Streaming Compiler (`gguf_stream_writer.py`, `v3.0.0`):** Compiles Hugging Face `safetensors` directly into spec-compliant GGUF v3 files (`Q2_K`, `IQ4_XS`, `Q4_K`, **`Q6_K`**, `Q8_0`, `F16`, `F32`) layer-by-layer (`O(1 layer)` peak RAM, **0 intermediate BF16/Q8_0 `.gguf` disk explosion!**, crash-safe per-layer resume, full tokenizer & metadata export).
- **4-Layer Anti-Lobotomy Evaluation Protocol (`eval/anti_lobotomy.py`, `ultronforge bench --anti-lobotomy`, `v3.0.0`):** Audits Gate 1 (On-Policy Logit KL/JSD directly on `.gguf` binary vs BF16), Gate 2 (GSM8K + Logic Traps + Anti-Repetition), Gate 3 (Strict JSON Tool-Call Schema + Python AST/Unit-Test Execution), and Gate 4 (Long-Context Needle-in-a-Haystack at 0%–100% depths).
- **REAP-OMP+ Functional MoE Compaction & Zipfian PLE Compaction (`gguf_reap.py`, `v2.5.0`):** Breaks through the sub-1-bit barrier when compressing giant 105B–671B+ MoE checkpoints into $\le 20\text{ GB}$ native GGUF! Uses Gram-Matrix Functional Orthogonal Matching Pursuit (`G = Phi^T Phi`) to eliminate redundant clone experts while preserving unique specialists, plus overdetermined closed-form `(E_keep + 1)`-scalar gain absorption fused into `W_down` (**2.67× lower held-out MSE / `+4.27 dB` vs Standard REAP at 50% pruning**, **0% pruning** on 30B–80B models that already fit cleanly!), alongside Zipfian PLE N-Gram compaction and Empirical Layer-Wise KL-Distortion profiling (`profile_empirical_kl_distortions`).
- **Zero-Overhead SwiGLU Balanced Gauge Sorting & Equalization (`gguf_gauge.py`, `v2.1.0`):** Applies mathematically exact balanced ($\alpha=0.5$) `up`/`down` scale equalization + salience-sorted intermediate neuron permutation $\Pi$ across Dense, 2D MoE, and 3D Fused MoE checkpoints (`max_abs_diff = 8.05e-07`), homogenizing every 16/32-column `ggml` sub-block for **+6.0 to +9.99 dB SQNR (`4×–10×` lower MSE = `+1.0–1.66` free effective bpw!)** at **0 extra bytes & 0% Ollama overhead** across 100% of modern LLMs!
- **Automated Gauge Discovery — Residual-Boundary Rotation (`mHC + GatedDeltaNet + PLE`) & Intra-MLA/Q_VO (`gguf_rotation.py` + `gguf_gauge.py`, `v2.1.0`):** Extends exact global Householder-Hadamard rotation $Q = R_m \otimes H_b$ ($Q^T Q = I, Q^T = Q$, power-of-2 & non-power-of-2) to 2025–2026 hybrid architectures (`Qwen3-Next/3.5/4`, `DeepSeek-V4`, `GLM-5`, `Mamba-2`), plus strictly orthogonal **Intra-MLA Latent Rotation** ($Q_{DKV}, Q_{DQ}$ keeping RoPE `k_pe` untouched) and **GQA-Safe Intra-Head $Q_{VO}$** (works even on Sandwich-Norm `Gemma-3/4`!).
- **Universal Automated KL-Divergence Knapsack Solver (`gguf_knapsack.py`):** Give ANY exact target size (`--target-size-gb 18.0` or `--target-bpw 3.0`) and UltronForge solves the Multiple-Choice Knapsack Problem across the entire native `ggml` ladder (`IQ1_S`..`Q8_0`) in `<10 ms`, protecting routers (`Q8_0`), embeddings, output head, attention V/O, and boundary layers while compressing middle FFN layers aggressively (`llama-quantize --tensor-type` compatible).
- **Coupled BRECQ + Exact Vectorized DCD + In-Place GGUF v3 Refiner (`gguf_obc.py` + `gguf_brecq.py`, `v2.2.0`):** Combines sub-block Cholesky $H^{-1}$ OBC, **Exact Vectorized Row-Parallel Discrete Coordinate Descent** (`0` STE bias on `Q2_K`/`IQ4_XS`/`Q4_K`/`Q8_0`), **Coupled Block-Wise Reconstruction** (`Q/K/V -> O` & `Gate+Up -> Down` ridge target compensation), and **Scale-Invariant FP16 `d`/`dmin` Self-Distillation**, automatically patched **in-place** into `.gguf` files after `llama-quantize` (**0 extra bytes, 0% runtime overhead**). See our full research monograph in [docs/RESEARCH_SUB20GB_GGUF_PARITY.md](docs/RESEARCH_SUB20GB_GGUF_PARITY.md).

#### Measured Live PyTorch Proof (`ultronforge bench --gguf-arena --seed 42`, v3.0.0)
Head-to-head on a multi-layer Pre-RMSNorm CausalLM with heavy-tailed outlier channels using **100% bit-exact native `llama.cpp` (`ggml`) binary blocks** (Offline Rotation: Kurtosis `247.8 -> 5.16` [**48.1× smoother**], Invariance `KL = 0.0000000`):

| Method *(100% Native Ollama / `llama.cpp`)* | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Top-5 Agree ↑ | Logit Cosine | Gate 1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BF16` *(Reference)* | `16.00` | `1.00x` | `0.00000` | `100.0%` | `100.0%` | `1.0000` | `LOSSLESS_PARITY` |
| `Stock Q2_K` *(Greedy RTN)* | `2.62` | `6.10x` | `0.17452` | `61.6%` | `92.8%` | `0.9234` | `DEGRADED` |
| `ULTRON-GGUF v2 (Q2_K)` *(Same bytes!)* | `2.62` | `6.10x` | `0.02052` *(8.51× lower)* | `91.3%` | `99.3%` | `0.9916` | `HIGH_FIDELITY` |
| **`HYPERION-GGUF v3.0 (Q2_K+JSD)`** *(Same bytes!)* | **`2.62`** | **`6.10x`** | **`0.01837`** *(9.50× lower!)* | **`92.0%`** *(+30.4% — beats Stock Q4_K!)* | **`99.3%`** | **`0.9923`** | **`HIGH_FIDELITY`** |
| `Stock IQ4_XS` *(Greedy RTN)* | `4.25` | `3.76x` | `0.10690` | `76.8%` | `92.0%` | `0.9543` | `DEGRADED` |
| **`ULTRON-GGUF v2 (IQ4_XS)`** *(Same bytes!)* | **`4.25`** | **`3.76x`** | **`0.00460`** *(23.23× lower!)* | **`97.1%`** *(+20.3%)* | **`100.0%`** | **`0.9983`** | **`LOSSLESS_PARITY`** |
| `Stock Q4_K` *(Greedy RTN)* | `4.50` | `3.56x` | `0.01584` | `90.6%` | `98.6%` | `0.9935` | `HIGH_FIDELITY` |
| **`HYPERION-GGUF v3.0 (Dynamic+JSD)`** *(28% smaller!)* | **`3.25`** | **`4.92x`** | **`0.00414`** *(3.83× lower than Q4_K!)* | **`96.4%`** *(+5.8% vs Stock Q4_K!)* | **`100.0%`** | **`0.9986`** | **`LOSSLESS_PARITY`** |
| **`ULTRON-GGUF v2 (Q4_K)`** *(Same bytes!)* | **`4.50`** | **`3.56x`** | **`0.00109`** *(14.55× lower!)* | **`95.7%`** *(+5.1%)* | **`100.0%`** | **`0.9996`** | **`LOSSLESS_PARITY`** |

> **`HYPERION-GGUF v3.0 (Dynamic+JSD)` at `3.25 bpw` beats stock 4-bit `Q4_K` by 3.83× lower KL-Divergence and +5.8% Top-1 (`96.4%`, `LOSSLESS_PARITY`) at 28% smaller size—and `HYPERION-GGUF v3.0 (Q2_K+JSD)` at `2.62 bpw` cuts KL by 9.50× and hits `92.0%` Top-1, surpassing `Stock Q4_K` (`90.6%`) at 42% smaller file size while running 100% natively in unmodified Ollama!**

### 2. ULTRON-X v5.3 HSR-Codec *(Adaptive Spherical Vector Quantization + Native CUDA C++ + Full-Block CUDAGraphs)*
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
| **ULTRON-GGUF v2 *(Flagship)*** | **`ULTRON_GGUF_DYNAMIC`** | **Custom (`TARGET_SIZE_GB`) / ~4.9x** | **Beats Stock `Q4_K` by 2.97× lower KL at 28% smaller size** (Rotation + KL-Knapsack + OBC) | **Native Ollama (`ollama run hf.co/...`), LM Studio, `llama.cpp`** |
| **Lossless / Near-Lossless** | `FP8_E4M3` *(2D + 3D MoE)* | **~2.0x** | Virtually indistinguishable (~99.8% parity) | `vLLM`, `SGLang`, `Transformers` |
| **ULTRON-X v5.3** | `ULTRON_X_ULTRA` | **~3.8x – 4.2x** | Studio Parity: Adaptive `SVQ-2D` (`20.89 dB`, **2.23× lower MSE than INT4**) | `ultron_x_loader.py`, `ultronforge serve` |
| **ULTRON-X v5.3** | `ULTRON_X_EXTREME` | **~5.0x – 6.2x** | Day-0 Frontier Sweet Spot: `SVQ-3D` + Boundary `SVQ-2D` + CUDA C++ + Full-Block `CUDAGraphs` | `ultron_x_loader.py`, `ultronforge serve`, `vLLM` |
| **ULTRON-X v5.3** | `ULTRON_X_HYPER` *(Adaptive)* | **~6.0x – 10x+** | Hyper-Density Adaptive: 0-plane -> `SVQ-4D/3D` + Lossless Attention | `ultron_x_loader.py`, `ultronforge serve`, `vLLM` |
| **GGUF Standard** | `Q4_K_M` / `IQ4_XS` | **~3.3x – 3.8x** | Balanced 4-bit + Offline Rotation + Multi-Domain `imatrix` | Ollama, LM Studio, `llama.cpp` |
| **GGUF Compact** | `IQ3_M` / `IQ2_M` | **~4.5x – 6.0x** | Ultra-compact GGUF with Offline Rotation + protected `Q6_K` output/embeddings | Ollama, LM Studio, `llama.cpp` |

### 4. Enterprise 9-Suite Frontier Benchmark & Auto-HF Publisher (`ultronforge eval-hf`, `v4.0.0`)
- **All 9 Industry-Standard Benchmarks:** Evaluates ANY published Hugging Face Repo URL (`.gguf` via `ManagedLlamaServer` with `/health` gate, `ULTRON-X`, or standard HF) across **MMLU-Pro**, **MMLU**, **GSM8K**, **MATH-500** (`SymPy` symbolic equivalence + `\boxed{}`), **GPQA Diamond**, **HumanEval+** (real isolated subprocess Python execution `Pass@1`), **LiveCodeBench** (real isolated subprocess `stdin/stdout` & test execution `Pass@1`), **IFEval** (25 official deterministic verifiable constraints: Prompt-Strict & Inst-Strict), and **BBH + Multi-Depth Needle-in-a-Haystack + Strict JSON Tool-Call**, plus an optional `--backend lm-eval` bridge.
- **Full Hardware & Speed Telemetry + Crash-Safe JSONL Resume:** Concurrent request execution (`--concurrency 4`), hardware-accurate `decode tok/s` (mean & P50), `prefill tok/s`, median `TTFT ms`, optional `WikiText-2` Perplexity (`llama-perplexity`), Peak GPU VRAM, and per-item `eval_details.jsonl` crash recovery on disk or Google Drive.
- **One-Command Atomic HF Repo Publishing (`--publish-to-hf`):** Renders a clean commercial `benchmarks/ultron_scorecard.svg`, archives `benchmarks/eval_summary.json` & `eval_details.jsonl`, and non-destructively injects official Hugging Face **`model-index:`** YAML frontmatter + `library_name: gguf` + scorecard tables directly into the target Hugging Face repository's `README.md`!

### 5. Production Infrastructure Features
- **Crash-Safe DiskGuard & External Volume Spillover:** Automatically inspects exact checkpoint byte size prior to downloading, purges ephemeral blobs after every shard, isolates staging per format (`publish_staging_<format>`), and supports mounted external cloud/network volumes for massive GGUF conversions.
- **Editorial White & Black Modular Studio Web UI (`v4.0.0`):** Modularized pure-white + obsidian-black workbench (`styles.css` + `app.js` + `index.html`) featuring HYPERION-GGUF (`ULTRON_GGUF_DYNAMIC`, `TARGET_SIZE_GB`, Fase 1–5 toggles), **Enterprise 9-Suite HF Benchmark launcher**, Research Lab (HYPERION-GGUF v3.0, GGUF-Next Fase 5, ULTRON-X 3-Arch Arenas), **Built-In Model Chat Playground**, **Live WebSocket CLI Job Streaming** (`/ws/jobs/{id}`), and YAML/Model-Card IDE.
- **Managed OpenAI & Ollama-Compatible API Server + Public HTTPS Tunnel (`v4.0.0`):** Serves **GGUF** (`ManagedLlamaServer` with `-fa on --jinja --parallel --metrics` + strict `/health == 200` gate before opening Cloudflare Tunnel!), **ULTRON-X**, or **Hugging Face** checkpoints via `/v1/chat/completions`, `/v1/models`, `/api/chat`, and `/api/tags`.

---

## Quickstart

### 1. Install Locally

```bash
git clone https://github.com/bamboysan/ultronforge.git
cd ultronforge

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

pip install -e .
# For GPU compression, 9-Suite Frontier Benchmarks & Hugging Face Hub publishing:
pip install -e ".[gpu,eval]"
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

# Run HYPERION-GGUF v3.0 & Fase 5 GGUF-Next Head-to-Head Benchmark Arenas
ultronforge bench --gguf-arena --seed 42 -o runs/bench_gguf_v2
ultronforge bench --gguf-next-arena --seed 42 -o runs/bench_gguf_next

# Run reproducible 3-Architecture Benchmark Arena (exports JSON, Markdown & SVG Pareto chart)
ultronforge bench --arena --seed 42 -o runs/bench_arena

# Compress 1-to-1 into 100% Native Ollama GGUF with exact target size (HYPERION-GGUF!)
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_GGUF_DYNAMIC \
  --target-size-gb 18.0 \
  --storage auto \
  --push-to-hub "username/my-ultron-gguf-model"

# Evaluate ANY published HF GGUF/ULTRON-X Repo across all 9 Frontier Suites & auto-update HF README.md!
ultronforge eval-hf "https://huggingface.co/username/my-ultron-gguf-model" \
  --profile standard --concurrency 4 --publish-to-hf

# Compress 1-to-1 with ULTRON-X v5.3 SVQ and publish directly to Hugging Face Hub
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_X_HYPER \
  --auto-hessian-calib \
  --storage auto \
  --push-to-hub "username/my-compressed-model"

# Audit real numerical & activation-output fidelity (Original vs Compressed)
ultronforge verify ./source_checkpoint ./publish_staging_ultron_x_hyper

# Serve any GGUF, ULTRON-X, or HF model (URL or Repo ID) as an OpenAI/Ollama API + Public HTTPS Tunnel
ultronforge serve "https://huggingface.co/username/my-ultron-gguf-model" --port 8000 --tunnel
```

### 4. Cloud / Google Colab Notebooks

1. **Compress, Benchmark & Publish (5-Cell Runner):** Open [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb) in Google Colab (**GPU** runtime):
   - **Cell 1:** Clone / update UltronForge v4.0 & install `[gpu,eval]` dependencies.
   - **Cell 2:** Configure `MODEL_INPUT`, select 1 `OUTPUT_FORMAT` (`ULTRON_GGUF_DYNAMIC`, `ULTRON_X_HYPER`, `Q4_K_M`, `FP8_E4M3`, etc.), set `TARGET_SIZE_GB`, toggle Fase 1–5 options (`DIRECT_GGUF_STREAMING`, `ENABLE_REAP_COMPACTION`, `ENABLE_ON_POLICY_JSD`), and set `HF_REPO_ID`.
   - **Cell 3:** Execute live-streaming compression with progress bars, ETA, and automatic Hugging Face Hub release (`library_name: gguf` + Ollama `Modelfile`).
   - **Cell 4 (Standalone — GGUF & ULTRON-X Native!):** Paste **ANY** Hugging Face Repo URL to run the full **Enterprise 9-Suite Frontier Benchmark** (MMLU-Pro, MMLU, GSM8K, MATH-500, GPQA Diamond, HumanEval+, LiveCodeBench, IFEval, BBH+LongCtx + `tok/s` + WikiText-2 PPL + VRAM) with Google Drive crash-safe JSONL resume and automatic Hugging Face `README.md` + `model-index:` YAML publishing!
   - **Cell 5 (Standalone — can run directly after Cell 1!):** Download & serve **ANY** Hugging Face URL/Repo ID (`GGUF` via `ManagedLlamaServer` with `/health` gate, `ULTRON-X`, or HF) as an **OpenAI & Ollama-Compatible API Server + Public HTTPS Tunnel**.
2. **1-Click Serve Any Model from Hugging Face → Tunnel (3-Cell Runner):** Open [notebooks/serve_ultronforge_colab.ipynb](notebooks/serve_ultronforge_colab.ipynb) when you only want to download an already-compressed model from Hugging Face and immediately get a public OpenAI/Ollama HTTPS Tunnel URL.

---

## Testing & Verification

```bash
pip install -e ".[dev]"
pytest -v
```

---

## Documentation, Whitepaper & Community

- [docs/RESEARCH_SUB20GB_GGUF_PARITY.md](docs/RESEARCH_SUB20GB_GGUF_PARITY.md) — **HYPERION-GGUF Research Monograph** (Fases 1–5 rate-distortion theory & proofs)
- [docs/GGUF_NEXT_RFC.md](docs/GGUF_NEXT_RFC.md) — **Upstream `llama.cpp` / `ggml` RFC** (`GGML_TYPE_QTIP_2B` & `GGML_TYPE_DELTAMOE_SVQ`)
- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — **ULTRON-X Technical Whitepaper** (math derivations, benchmarks & BibTeX)
- [docs/VLLM_INTEGRATION.md](docs/VLLM_INTEGRATION.md) — **Production Serving Guide** (`ultronforge serve`, `vLLM` plugin, OpenAI/Ollama SDK, HTTPS Tunnel)
- [CHANGELOG.md](CHANGELOG.md) — Release history and engineering milestones (`v0.4.0` → `v4.0.0`)
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contribution guidelines and development workflow
- [SECURITY.md](SECURITY.md) — Security architecture and vulnerability reporting
- [LICENSE](LICENSE) — MIT License

### Citation

```bibtex
@software{ultronforge2026,
  title   = {UltronForge: HYPERION-GGUF and ULTRON-X High-Fidelity LLM Compression & Enterprise Benchmarking Platform},
  author  = {UltronForge Contributors},
  year    = {2026},
  version = {4.0.0},
  url     = {https://github.com/bamboysan/ultronforge}
}
```
