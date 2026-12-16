<p align="center">
  <img src="docs/assets/banner.svg" alt="UltronForge Banner" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Version-5.0.0-0A0A0A?style=for-the-badge" alt="Version 5.0.0" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Ollama_%26_llama.cpp-100%25_Native_GGUF-0EA5E9?style=for-the-badge" alt="Ollama and llama.cpp Native GGUF" />
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-Passing-22C55E?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" /></a>
</p>

<p align="center">
  <strong>HYPERION-GGUF High-Fidelity LLM Compression Engine, 9-Suite Frontier Benchmark &amp; Hugging Face Publishing Platform — 100% Native Ollama / LM Studio / <code>llama.cpp</code> with 0% Runtime Overhead.</strong>
</p>

---

## Overview

Modern frontier open-weight LLMs (Sparse MoE, 3D Fused MoE, Hybrid Linear + Full GQA Attention, Native MTP, and Per-Layer N-Gram Embedding models) routinely span **70 GB – 600+ GB in BF16**, while naive uniform quantization collapses reasoning accuracy at aggressive bit budgets.

**UltronForge v5.0** focuses 100% on one clear mission: **compress any open-weight Hugging Face, Ollama, or local LLM into a single, maximum-fidelity native `.gguf` (or FP8) artifact that runs unmodified at full C++/CUDA speed in Ollama, LM Studio, and `llama.cpp`** — then verify its true intelligence across **9 industry-standard frontier benchmarks** and automatically publish a publication-grade Hugging Face Model Card (`library_name: gguf`, `model-index:` YAML metadata, and SVG Scorecard).

Zero proprietary loaders. Zero custom runtime lock-in. Zero decoding overhead.

```mermaid
flowchart LR
    A["Universal Input<br/>HF URL · Repo ID · Ollama · Local"] --> B["Dynamic Architecture<br/>Introspector"]
    B --> C["Stage 1: Automated Gauge Discovery<br/>Global Rotation · Safe Q_VO · SwiGLU Gauge"]
    C --> D["Stage 2: KL-Knapsack + imatrix<br/>Exact TARGET_SIZE_GB · MoE CPU Offload"]
    D --> E["Stage 3: Refinement & Export<br/>REAP-OMP+ · BRECQ/OBC/DCD · JSD-CG"]
    E --> F["Native GGUF v3 / FP8<br/>0% Runtime Overhead"]
    F --> G["9-Suite Frontier Benchmark<br/>Auto-Publish HF model-index & SVG"]
    F --> H["Ollama · LM Studio<br/>ultronforge serve --tunnel"]
```

---

## Core Compression Pipeline (`HYPERION-GGUF`)

Every optimization inside `ULTRON_GGUF_DYNAMIC` is mathematically fused into standard `ggml` weights and superblock headers, producing bit-standard `.gguf` files that run on **unmodified Ollama, LM Studio, and `llama.cpp`**:

1. **Automated Gauge Discovery (`gguf_rotation.py` + `gguf_gauge.py`) — 0% Runtime Overhead:**
   - **Offline-Fusable Global Orthogonal Rotation:** Applies exact Householder-Hadamard orthogonal transforms ($Q^T Q = I$) across Pre-RMSNorm residual boundaries (supporting power-of-2 and non-power-of-2 dimensions, plus hybrid `GatedDeltaNet` / `mHC` / `PLE` checkpoints) to crush activation/weight outlier kurtosis prior to quantization.
   - **Gated-Attention-Safe Intra-MLA & GQA `Q_VO` Rotation:** Rotates MLA latent projections ($Q_{DKV}, Q_{DQ}$, keeping RoPE untouched) and standard GQA $V \to O$ subspaces while automatically guarding Gated-Attention layers (where element-wise output gates do not commute with $Q$).
   - **SwiGLU Balanced Gauge Equalization & Salience Sorting:** Applies exact $\alpha = 0.5$ `up`/`down` scale balancing and salience-sorted intermediate neuron permutation $\Pi$ across Dense, 2D MoE, and 3D Fused MoE layers (`max_abs_diff < 1e-6`), homogenizing every 16/32-column `ggml` sub-block at zero extra bytes.
2. **Exact-Budget KL-Divergence Knapsack + MoE-Offload `imatrix` (`gguf_knapsack.py` + `runner.py`):**
   - Formulates mixed-precision quantization across the native `ggml` ladder (`IQ1_S`..`Q8_0`) as a Multiple-Choice Knapsack Problem driven by target size (`--target-size-gb`) or target BPW (`--target-bpw`), protecting routers (`Q8_0`), embeddings, output head, attention V/O, and shared experts while compacting cold routed experts.
   - Enforces exact `ggml` block-size legality (`QK_K=256` vs `QK=32`) for narrow-row tables such as Per-Layer N-Gram Embeddings (`per_layer_token_embd`), and offloads 3D MoE experts to CPU during `llama-imatrix` calibration so giant MoE models calibrate cleanly on a single GPU.
3. **REAP-OMP+ Functional MoE Compaction (`gguf_reap.py`):**
   - Activates automatically when compressing giant MoE checkpoints into aggressive budgets (`< 1.85 bpw`), using `O(1 layer)` shard-streaming Functional Orthogonal Matching Pursuit with closed-form gain absorption fused into `W_down` (zero pruning on models that already fit cleanly).
4. **In-Place Coupled BRECQ + Exact DCD + On-Policy `HYPERION-JSD-CG` (`gguf_obc.py`, `gguf_brecq.py`, `gguf_jsd.py`):**
   - Refines quantized `Q2_K`, `IQ4_XS`, `Q4_K`, `Q6_K`, and `Q8_0` blocks directly in-place inside `.gguf` files using sub-block Cholesky OBC, vectorized Discrete Coordinate Descent, Coupled Attention & SwiGLU/Shared-Expert BRECQ (strict monotonic MSE acceptance), and Zero-DC 1-homogeneous FP16 superblock scale + RMSNorm JSD distillation.
5. **Direct-to-GGUF v3 Zero-Intermediate Streaming & Dual-Volume DiskGuard (`gguf_stream_writer.py`, `runner.py`):**
   - Optional `--direct-gguf` compiles `safetensors` directly to GGUF v3 layer-by-layer with zero intermediate BF16/Q8_0 file explosion, paired with Smart Dual-Volume DiskGuard (local NVMe + external mount spillover) and crash-safe per-shard resume.

---

## Reproducible Head-to-Head Proof (`ultronforge bench --gguf-arena --seed 42`)

<p align="center">
  <img src="docs/assets/benchmark_pareto.svg" alt="HYPERION-GGUF vs Stock llama.cpp Pareto Chart" width="100%" />
</p>

Measured head-to-head in live PyTorch on a multi-layer Pre-RMSNorm CausalLM with heavy-tailed outlier channels using **bit-exact native `llama.cpp` (`ggml`) binary blocks** at identical file bytes (Offline Rotation: Kurtosis `247.8 -> 5.16`, Invariance `KL = 0.0000000`):

| Method *(100% Native Ollama / `llama.cpp`)* | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Top-5 Agree ↑ | Logit Cosine | Gate 1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BF16` *(Reference)* | `16.00` | `1.00x` | `0.00000` | `100.0%` | `100.0%` | `1.0000` | `LOSSLESS_PARITY` |
| `Stock Q2_K` *(Greedy RTN)* | `2.62` | `6.10x` | `0.17452` | `61.6%` | `92.8%` | `0.9234` | `DEGRADED` |
| **`HYPERION-GGUF (Q2_K+JSD)`** *(Same bytes)* | **`2.62`** | **`6.10x`** | **`0.01837`** *(9.50× lower)* | **`92.0%`** *(+30.4%)* | **`99.3%`** | **`0.9923`** | **`HIGH_FIDELITY`** |
| `Stock IQ4_XS` *(Greedy RTN)* | `4.25` | `3.76x` | `0.10690` | `76.8%` | `92.0%` | `0.9543` | `DEGRADED` |
| **`ULTRON-GGUF v2 (IQ4_XS)`** *(Same bytes)* | **`4.25`** | **`3.76x`** | **`0.00460`** *(23.23× lower)* | **`97.1%`** *(+20.3%)* | **`100.0%`** | **`0.9983`** | **`LOSSLESS_PARITY`** |
| `Stock Q4_K` *(Greedy RTN)* | `4.50` | `3.56x` | `0.01584` | `90.6%` | `98.6%` | `0.9935` | `HIGH_FIDELITY` |
| **`HYPERION-GGUF (Dynamic+JSD)`** *(28% smaller)* | **`3.25`** | **`4.92x`** | **`0.00414`** *(3.83× lower)* | **`96.4%`** *(+5.8%)* | **`100.0%`** | **`0.9986`** | **`LOSSLESS_PARITY`** |
| **`ULTRON-GGUF v2 (Q4_K)`** *(Same bytes)* | **`4.50`** | **`3.56x`** | **`0.00109`** *(14.55× lower)* | **`95.7%`** *(+5.1%)* | **`100.0%`** | **`0.9996`** | **`LOSSLESS_PARITY`** |

---

## Supported Output Formats

| Format Family | Target Format | Typical Ratio vs BF16 | Best Use Case | Native Runtime |
| :--- | :--- | :---: | :--- | :--- |
| **HYPERION-GGUF *(Flagship)*** | **`ULTRON_GGUF_DYNAMIC`** | **Custom (`--target-size-gb`)** | Exact size budget with AGD + KL-Knapsack + `imatrix` + BRECQ + JSD | Ollama, LM Studio, `llama.cpp` |
| **Standard GGUF** | `Q4_K_M`, `IQ4_XS`, `IQ4_NL`, `Q5_K_M`, `Q6_K`, `Q8_0` | **~2.0x – 4.0x** | Fixed-preset GGUF with AGD + balanced `imatrix` + protected output/embed | Ollama, LM Studio, `llama.cpp` |
| **Compact GGUF** | `Q3_K_M`, `IQ3_M`, `IQ3_XS`, `Q2_K`, `IQ2_M`, `IQ2_XXS`, `IQ1_M` | **~4.5x – 8.0x** | Tight VRAM budgets with AGD + multi-domain `imatrix` | Ollama, LM Studio, `llama.cpp` |
| **Native GPU Safetensors** | `FP8_E4M3`, `FP8_E5M2`, `HQQ_4BIT`, `BNB_NF4`, `FULL_BF16` | **~1.0x – 4.0x** | Zero-blob shard streaming for `vLLM`, `SGLang`, `Transformers` | `vLLM`, `SGLang`, `Transformers` |

---

## Enterprise 9-Suite Frontier Benchmark & Auto-HF Publisher (`ultronforge eval-hf`)

Verify real compressed intelligence on ANY published Hugging Face Repo URL (`.gguf` or safetensors) across **9 industry-standard suites**:
- **Knowledge & Reasoning:** `MMLU-Pro` (10-choice), `MMLU` (57 subjects), `GPQA Diamond` (PhD STEM), `BBH + LongCtx Needle + Strict JSON ToolCall`
- **Mathematics:** `GSM8K`, `MATH-500` (`\boxed{}` + `SymPy` symbolic equivalence)
- **Real Code Execution:** `HumanEval+` (isolated subprocess `Pass@1`), `LiveCodeBench` (direct JSONL + `MBPP+` fallback, isolated subprocess `Pass@1`)
- **Instruction Following:** `IFEval` (25 official deterministic verifiable constraints, Prompt-Strict & Inst-Strict)
- **Hardware Telemetry & Auto-Publish:** Concurrent `llama-server` execution (`decode tok/s`, `prefill tok/s`, `TTFT ms`, `WikiText-2 PPL`, Peak VRAM), thinking-model `<think>` budget & orphan-`</think>` stripping, crash-safe JSONL resume, and `--publish-to-hf` atomic upload of `benchmarks/ultron_scorecard.svg`, `eval_summary.json`, and official Hugging Face `model-index:` YAML metadata.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/bamboysan/ultronforge.git
cd ultronforge

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

pip install -e .
# For GPU compression, 9-Suite Frontier Benchmarks & HF Hub publishing:
pip install -e ".[gpu,eval]"
```

### 2. Core CLI Commands

```bash
# Check local runtime & llama.cpp toolchain
ultronforge info

# Inspect any model architecture without downloading weights
ultronforge inspect https://huggingface.co/org/model-name

# Compress 1-to-1 into 100% Native Ollama GGUF with exact target size
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_GGUF_DYNAMIC \
  --target-size-gb 24.0 \
  --storage auto \
  --push-to-hub "username/my-model-GGUF"

# Verify GGUF binary integrity & per-type quantization histogram
ultronforge verify ./path/to/model.gguf

# Benchmark any published HF GGUF repo across all 9 Frontier Suites & update HF README.md
ultronforge eval-hf "https://huggingface.co/username/my-model-GGUF" \
  --profile standard --concurrency 4 --publish-to-hf

# Serve any GGUF or HF model via OpenAI/Ollama API + instant public HTTPS Tunnel
ultronforge serve "https://huggingface.co/username/my-model-GGUF" --port 8000 --tunnel

# Launch UltronForge Studio Web UI (http://127.0.0.1:8765)
ultronforge studio

# Run reproducible HYPERION-GGUF PyTorch Head-to-Head Arena
ultronforge bench --gguf-arena --seed 42 -o runs/bench_gguf
```

### 3. Cloud / Google Colab Notebooks

1. **Compress, Benchmark & Serve (5-Cell Runner):** [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb)
   - **Cell 1:** Clone/update UltronForge v5.0 & install `[gpu,eval]`.
   - **Cell 2:** Configure `MODEL_INPUT`, `OUTPUT_FORMAT` (`ULTRON_GGUF_DYNAMIC`, `Q4_K_M`, `IQ4_XS`, `FP8_E4M3`, etc.), `TARGET_SIZE_GB`, storage mount, and `HF_REPO_ID`.
   - **Cell 3:** Run HYPERION-GGUF compression with Dual-Volume DiskGuard, crash-safe resume, and Hugging Face Hub release (`Modelfile` + Model Card).
   - **Cell 4 (Standalone):** Benchmark any published HF Repo across all 9 Frontier Suites and auto-publish the scorecard to Hugging Face.
   - **Cell 5 (Standalone):** Serve any HF GGUF/safetensors model via `ManagedLlamaServer` + public Cloudflare HTTPS Tunnel.
2. **Serve-Only Runner (3 Cells):** [notebooks/serve_ultronforge_colab.ipynb](notebooks/serve_ultronforge_colab.ipynb)

---

## Honest Engineering Boundaries

UltronForge respects information theory and hardware physics:
- **Rate-Distortion Trade-off:** Every bit reduction trades precision for footprint. Above `~4.0–4.5 bpw` (`Q4_K_M` / `IQ4_XS` / balanced `ULTRON_GGUF_DYNAMIC`), models typically retain near-FP16 reasoning fidelity; pushing below `2.5 bpw` reduces multi-step math, coding, and long-tail factual recall even with AGD + `imatrix` + JSD.
- **MoE & PLE Offload:** Giant checkpoints with Per-Layer N-Gram Embeddings (`per_layer_token_embd`) or >200B parameters cannot fit 100% inside a 16–24 GB VRAM budget at 4-bit; UltronForge automatically offloads cold N-gram tables to system RAM (`-ot per_layer_token_embd=CPU`) while keeping hot Transformer/MoE layers on GPU.
- **Single-GPU `imatrix` & BRECQ Scale:** On 100+ GB BF16 models, `llama-imatrix` runs with MoE CPU offload to stay within single-GPU VRAM, and in-place BRECQ refines standard GQA, per-tensor Q/K/V, Dense MLP, and MoE Shared-Expert blocks with strict monotonic MSE acceptance.

---

## Testing & Documentation

```bash
pip install -e ".[dev]"
pytest -v
```

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — HYPERION-GGUF Technical Architecture & Mathematical Foundations
- [docs/RESEARCH_SUB20GB_GGUF_PARITY.md](docs/RESEARCH_SUB20GB_GGUF_PARITY.md) — Sub-20 GB GGUF Parity Research Monograph
- [docs/LAUNCH_PLAYBOOK.md](docs/LAUNCH_PLAYBOOK.md) — Release & Community Playbook
- [CHANGELOG.md](CHANGELOG.md) — Version History (`v0.4.0` → `v5.0.0`)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [LICENSE](LICENSE)

### Citation

```bibtex
@software{ultronforge2026,
  title   = {UltronForge: HYPERION-GGUF High-Fidelity LLM Compression & 9-Suite Frontier Benchmark Platform},
  author  = {UltronForge Contributors},
  year    = {2026},
  version = {5.0.0},
  url     = {https://github.com/bamboysan/ultronforge}
}
```
