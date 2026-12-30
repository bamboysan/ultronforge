<div align="center">

# UltronForge

**Automated GGUF / FP8 quantization pipeline, bit-exact BF16 `.culp v2.2` lossless compression (`ultronforge.lossless`), 9-suite benchmark runner, head-to-head comparator, and Hugging Face Hub publisher.**

<p>
  <a href="https://github.com/bamboysan/ultronforge/releases/tag/v6.0.0"><img src="https://img.shields.io/badge/Release-v6.0.0-111827?style=for-the-badge&logo=github&logoColor=white" alt="Release v6.0.0" /></a>
  <a href="https://github.com/bamboysan/ultronforge/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/bamboysan/ultronforge/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=for-the-badge" alt="MIT License" /></a>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+" />
  <img src="https://img.shields.io/badge/Format-GGUF%20v3%20%7C%20.culp%20v2.2%20%7C%20FP8-0284C7?style=flat-square" alt="GGUF v3, .culp v2.2 and FP8" />
  <img src="https://img.shields.io/badge/Runtime-llama.cpp%20%7C%20Ollama%20%7C%20LM%20Studio-4B5563?style=flat-square" alt="llama.cpp, Ollama, LM Studio" />
  <a href="notebooks/run_ultronforge_colab.ipynb"><img src="https://img.shields.io/badge/Notebook-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Google Colab Notebook" /></a>
</p>

</div>

> **Empirical Positioning (Data-Only):** UltronForge automates end-to-end GGUF quantization, 9-suite reproducible benchmarking, head-to-head comparison (`ultronforge compare`), and Hugging Face `model-index:` publishing. In real 730-item head-to-head testing on a 56B-parameter hybrid MoE checkpoint (see table below), `ULTRON_GGUF_DYNAMIC` delivered **+9.9% faster mean decode** and **+17.9% faster prefill** at a slightly smaller file size (`28.56 GB` vs `28.76 GB`), while trailing a heavily calibrated third-party dynamic quant (`UD-Q3_K_XL`) by **-1.63 unweighted points** (`-7` of `730` items, concentrated in `LiveCodeBench`). Use `ultronforge eval-hf` and `ultronforge compare` to verify trade-offs on your own target model.

---

## What UltronForge Does

UltronForge automates three steps for open-weight Hugging Face, Ollama, or local checkpoints:

1. **Quantize (`ultronforge.runner`)**: Converts a source checkpoint into a single target artifact (`ULTRON_GGUF_DYNAMIC`, fixed `llama.cpp` GGUF presets, or `FP8` / `HQQ` / `BNB` safetensors). All GGUF outputs use standard `ggml` block formats compatible with `llama.cpp`, Ollama, and LM Studio with no custom loader or runtime modifications.
2. **Evaluate (`ultronforge eval-hf`)**: Runs 9 public benchmark suites against the resulting `.gguf` (via `llama-server`) or safetensors checkpoint, recording accuracy/Pass@1 with binomial `±SE`, decode/prefill throughput, TTFT, peak VRAM, and optional WikiText-2 perplexity, with per-item JSONL resume.
3. **Publish & Serve (`ultronforge serve`, `--push-to-hub`, `--publish-to-hf`)**: Uploads the artifact, generated `Modelfile`, SVG summary chart, raw JSONL evaluation logs, and standard Hugging Face `model-index:` YAML metadata, or serves the model locally / over a Cloudflare Quick Tunnel.

```mermaid
flowchart LR
    A["Input<br/>HF Repo · Ollama Tag · Local Path"] --> B["Architecture Introspector"]
    B --> C["Stage 1: Gauge Transforms<br/>Global Rotation · Safe Q_VO · SwiGLU"]
    C --> D["Stage 2: Allocation & Calibration<br/>KL-Knapsack · MoE-Offload imatrix"]
    D --> E["Stage 3: Quantize & Refine<br/>llama-quantize · BRECQ/DCD · JSD-CG"]
    E --> F["Standard GGUF v3 / FP8"]
    F --> G["9-Suite Benchmark Runner<br/>JSONL Logs · SVG · HF model-index"]
    F --> H["Ollama · LM Studio · llama-server"]
```

---

## Implemented Methods (`ULTRON_GGUF_DYNAMIC`)

1. **Pre-Quantization Gauge Transforms (`gguf_rotation.py`, `gguf_gauge.py`):**
   - **Pre-RMSNorm Orthogonal Rotation:** Fuses block Householder-Hadamard orthogonal matrices ($Q^T Q = I$) across residual boundaries (power-of-2 and non-power-of-2 dimensions) to spread channel outliers prior to quantization.
   - **Intra-Attention `Q_VO` / MLA Rotation:** Rotates standard GQA $V \to O$ and MLA latent subspaces while skipping layers with gated-Q output shapes (`q_proj.shape[0] != num_heads * head_dim`) where element-wise gating does not commute with $Q$.
   - **SwiGLU Balanced Gauge Equalization & Sorting:** Applies $\alpha = 0.5$ `up`/`down` scale equalization and salience sorting across Dense, 2D MoE, and 3D Fused MoE layers.
2. **Budget-Constrained Mixed-Precision Allocation (`gguf_knapsack.py`, `runner.py`):**
   - Solves a Multiple-Choice Knapsack problem over legal `ggml` block types (`QK_K=256` vs `QK=32`) for a given `--target-size-gb` or `--target-bpw`, enforcing higher minimum bit-widths on routers, embeddings, `lm_head`, attention projections, and shared experts.
   - Offloads 3D MoE experts and `per_layer_token_embd` tensors to CPU during `llama-imatrix` calibration when GPU VRAM is bounded.
3. **Optional Functional MoE Compaction (`gguf_reap.py`):**
   - `O(1 layer)` shard-streaming expert compaction with closed-form `W_down` gain scaling; activates only when the target bit budget falls below `1.85 bpw`.
4. **In-Place GGUF Refinement (`gguf_obc.py`, `gguf_brecq.py`, `gguf_jsd.py`):**
   - Optional in-place patching of `Q2_K`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q6_K`, and `Q8_0` blocks via Cholesky OBC, Discrete Coordinate Descent, Coupled Attention / SwiGLU / Shared-Expert BRECQ (patches accepted only when calibration MSE decreases), and 1-homogeneous FP16 superblock scale + RMSNorm JSD refinement (with `step=0` held-out rollback).
5. **Direct GGUF v3 Streaming & Storage Management (`gguf_stream_writer.py`, `runner.py`):**
   - Optional `--direct-gguf` writes quantized GGUF v3 tensors layer-by-layer without an intermediate BF16 GGUF file.
   - Dual-volume `DiskGuard` routes source downloads, intermediate files, and staging across local NVMe and mounted external storage with per-shard crash recovery.

---

## Verification Data

### A0. Measured GPU Silicon Data — `v6.0.0` Bit-Exact BF16 `.culp v2.2` & Self-Speculative MoE (`ultronforge.lossless`)

`v6.0.0` introduces `ultronforge.lossless` — an independent, bit-exact BF16 conditional residual codec (`.culp v2.2` + per-layer `Shared-LUT`), 32 KB static-SRAM CUDA kernel (`decode_into` & 2D-grid `decode_batch_shared_lut`), Concave Cache Knapsack, and `Optimal-J*` multi-layer speculative controller. Instead of discarding BF16 precision permanently, `.culp v2.2` encodes exact `uint16` BF16 residuals conditioned on an in-VRAM `GGML Q4_K`/`IQ4_NL` draft base.

Measured directly on a **24 GB Ada datacenter GPU (22.03 GB usable VRAM, 58 SMs, 48 KB static SRAM, 12.34 GB/s PCIe)** on real pre-trained checkpoints (`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` and `allenai/OLMoE-1B-7B-0125-Instruct`):

| Real-Hardware Silicon Verification (`24 GB Ada GPU`) | Measured Baseline | Measured `.culp v2.2` / `UltronSpec v6.0` | Observed Delta / Notes |
| :--- | :---: | :---: | :--- |
| **Real `Qwen4-35B-A3B` 12-Tensor Mean (`Q4_K` + AGD)** | `DFloat11: 10.767 bpw` | **`7.499 bpw`** (no AGD: `8.005`) | **`-30.35%` vs real DFloat11** (routed experts `7.356 bpw`) |
| **Real `Qwen4-35B-A3B` 16.78M-Weight CUDA Decode (`v2.1`)** | `Raw PCIe: 12.34 GB/s` | **`83.68 GB/s`** (`0.401 ms`) · **`0` bit errors** | **`6.78x` faster than host PCIe** |
| **Real `Qwen4-35B-A3B` Dual-Stream Pipelined H2D + Decode** | `12.34 GB/s` (`2.720 ms`) | **`25.63 GB/s` (`1.309 ms`)** · **`0` bit errors** | **`2.08x` real speedup** (`95.4%` of `2.18x` PCIe roofline) |
| **Real `OLMoE-1B-7B` 64-Expert Layer `Shared-LUT` (8 → 56 unseen)** | `Raw BF16: 16.000 bpw` | **`7.315 → 7.320 bpw`** | **KL generalization gap: `+0.005 bpw`** across 56 unseen experts |
| **Real `OLMoE-1B-7B` 2D-Grid Batched CUDA (`M=8` unseen, 1 launch)** | `Raw H2D: 0.685 ms` | **`98.5–100.8 GB/s`** (`0.083–0.085 ms`) · **`0` errors** | **`1.67x–1.68x`** single-batch serial speedup |
| **Real `OLMoE-1B-7B` Live Coding/Math/Reasoning (`144` tokens)** | `Q4_K: 0.0% seq / 39.58% tok` | **`100.00%` exact BF16 (`144/144` tok, `3/3` seq)** | **`alpha = 0.8108` → `5.54` exact tokens/verify pass** (`26` vs `144` passes) |
| **Real `OLMoE-1B-7B` 16-Layer Router Locality (`25%` VRAM budget)** | `Uniform: 52.85%` | `Concave Knapsack: 53.03%` (`sticky = 0.419`) | Modest `+0.17 pts` gain on load-balanced OLMoE |

**Honest hardware boundaries:** `.culp v2.2` lossless offloading targets **Sparse MoE** checkpoints (`<= 10%` active parameters) paired with local RAM/NVMe; direct cloud-drive streaming (~`0.12 GB/s`) caps around `0.02 tok/s`, and full-precision 70B Dense checkpoints over a single Gen5 NVMe remain below interactive speed (~`1.4 tok/s`).

```bash
# Pack real safetensors weights into a bit-exact .culp2 archive (32 KB SRAM LUT)
ultronforge pack-culp /path/to/checkpoint --output model.culp2 --base-quant Q4_K --apply-agd --verify

# Audit .culp2 header integrity & bit-exact uint16 BF16 equality against source weights
ultronforge verify-culp model.culp2 --source /path/to/checkpoint

# Run self-contained bit-exactness, Shared-LUT KL, and live CUDA silicon benchmark
ultronforge bench-lossless --num-weights 131072 --base-quant Q4_K --json
```

### A. Measured Real-Model Head-to-Head (`ultronforge eval-hf --profile standard`)

Measured on `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` (56.8B total / 3B active hybrid Gated-DeltaNet + Full-GQA MoE with 256 experts and PLE) using identical **730 items** (`--profile standard`, `concurrency=2`, `ctx=8192`, `llama-server` on a 24 GB datacenter GPU):

| Suite / Metric | UltronForge v5.0.0 (`28.39 GB`, no imatrix) | UltronForge v5.0.1 (`28.56 GB`, 8-chunk CPU imatrix) | Third-Party `UD-Q3_K_XL` (`28.76 GB`) | Delta (`v5.0.1` vs `UD-Q3_K_XL`) |
| :--- | ---: | ---: | ---: | ---: |
| **MMLU-Pro** (`n=100`) | 75.00% (75) | **77.00% (77)** | 74.00% (74) | +3.00% (+3) |
| **MMLU** (`n=100`) | 88.00% (88) | 85.00% (85) | **88.00% (88)** | -3.00% (-3) |
| **GSM8K** (`n=100`) | 98.00% (98) | 98.00% (98) | 98.00% (98) | 0.00% (0) |
| **MATH-500** (`n=100`) | 86.00% (86) | 83.00% (83) | **85.00% (85)** | -2.00% (-2) |
| **GPQA Diamond** (`n=60`) | 80.00% (48) | 83.33% (50) | **85.00% (51)** | -1.67% (-1) |
| **HumanEval+** (`n=80`) | 91.25% (73) | **92.50% (74)** | **92.50% (74)** | 0.00% (0) |
| **LiveCodeBench** (`n=40`) | 47.50% (19) | 47.50% (19) | **57.50% (23)** | -10.00% (-4) |
| **IFEval** (`n=100`) | 76.00% (76) | **79.00% (79)** | 78.00% (78) | +1.00% (+1) |
| **BBH + LongCtx + ToolCall** (`n=50`) | **94.00% (47)** | 90.00% (45) | 92.00% (46) | -2.00% (-1) |
| **Unweighted Mean (9 Suites)** | 81.75 / 100 | **81.70 / 100** | **83.33 / 100** | **-1.63 pts** |
| **Weighted Total (`n=730`)** | 610 / 730 (83.56%) | 610 / 730 (83.56%) | **617 / 730 (84.52%)** | **-7 items (-0.96%)** |
| **Decode Speed (Mean / P50)** | 45.85 / 45.92 tok/s | **44.88 / 46.14 tok/s** | 40.83 / 41.86 tok/s | **+9.9% / +10.2%** |
| **Prefill Speed / TTFT P50** | 354.5 tok/s / 316.6 ms | **378.8 tok/s / 319.1 ms** | 321.2 tok/s / 364.6 ms | **+17.9% / -45.5 ms** |
| **WikiText-2 PPL** (`32 chunks, ctx=512`) | — | **6.895** | *(not measured)* | — |
| **File Size / Peak GPU VRAM** | 28.39 GB / 19.68 GB | **28.56 GB / 19.85 GB** | 28.76 GB / 20.02 GB | **-0.20 GB / -0.17 GB** |

**Key takeaway:** On this 56B hybrid MoE checkpoint, UltronForge prioritized faster quantized MoE blocks (`IQ4_XS` / `IQ3_S`), gaining ~10% decode speed and ~18% prefill speed at `-0.20 GB` smaller size, while `UD-Q3_K_XL` (calibrated with a broader multi-domain imatrix and higher-precision `Q4_K`/`Q8_0`/`BF16` allocations on selected tensors) scored `+7` more items out of `730` (`+4` of those on `LiveCodeBench`). Notice also that 8-chunk CPU `imatrix` (`v5.0.1`) did not improve weighted total over the imatrix-free run (`v5.0.0`, both `610/730`), which is why v5.1.0 exposes `--imatrix-mode gpu_only` and `--no-agd` to avoid multi-hour CPU bottlenecks on large checkpoints.

### B. Controlled Synthetic Unit Benchmark (`ultronforge bench --gguf-arena --seed 42`)

The chart and table below come from a **controlled synthetic 3-layer Pre-RMSNorm PyTorch Transformer (`hidden=256`, `inter=512`, `vocab=512`, synthetic heavy-tailed outlier channels)** using identical `ggml` binary block sizes. This verifies numerical behavior of the implemented algorithms; **it is not a multi-billion-parameter LLM benchmark**. Real-world LLM results depend on architecture, target size, and calibration data and must be measured separately via `ultronforge eval-hf`.

<p align="center">
  <img src="docs/assets/benchmark_pareto.svg" alt="Synthetic 3-Layer Micro-Benchmark Chart" width="100%" />
</p>

| Method *(Synthetic 3-Layer Model, `seed=42`)* | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Top-5 Agree ↑ | Logit Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16` *(Reference)* | `16.00` | `1.00x` | `0.00000` | `100.0%` | `100.0%` | `1.0000` |
| `Greedy Q2_K` | `2.62` | `6.10x` | `0.17452` | `61.6%` | `92.8%` | `0.9234` |
| `HYPERION-GGUF (Q2_K+JSD)` | `2.62` | `6.10x` | `0.01837` | `92.0%` | `99.3%` | `0.9923` |
| `Greedy IQ4_XS` | `4.25` | `3.76x` | `0.10690` | `76.8%` | `92.0%` | `0.9543` |
| `ULTRON-GGUF v2 (IQ4_XS)` | `4.25` | `3.76x` | `0.00460` | `97.1%` | `100.0%` | `0.9983` |
| `Greedy Q4_K` | `4.50` | `3.56x` | `0.01584` | `90.6%` | `98.6%` | `0.9935` |
| `HYPERION-GGUF (Dynamic+JSD)` | `3.25` | `4.92x` | `0.00414` | `96.4%` | `100.0%` | `0.9986` |
| `ULTRON-GGUF v2 (Q4_K)` | `4.50` | `3.56x` | `0.00109` | `95.7%` | `100.0%` | `0.9996` |

### C. 9-Suite Real Model Evaluation & Head-to-Head Diff (`ultronforge eval-hf`, `ultronforge compare`)

Use `ultronforge eval-hf` to measure real quantized checkpoints directly across:
- **Multiple-Choice / Knowledge:** `MMLU-Pro`, `MMLU`, `GPQA Diamond`
- **Mathematics:** `GSM8K`, `MATH-500` (`\boxed{}` + SymPy symbolic equivalence)
- **Code Execution (isolated subprocess):** `HumanEval+`, `LiveCodeBench` (direct JSONL with `evalplus/mbppplus` fallback)
- **Constraints & Structured Output:** `IFEval` (25 rule checkers), `BBH + LongCtx Needle + JSON ToolCall`
- **Measurements:** per-suite score `±SE`, sample count `n`, decode/prefill `tok/s`, median TTFT, peak GPU VRAM, file size (GB), optional `WikiText-2` perplexity (`llama-perplexity`), and raw per-item `eval_details.jsonl` logs.

Three profiles are built in: `quick` (smoke subset, wide `±SE`), `standard` (~730 items), and `full` (full splits). Hugging Face `model-index:` metadata automatically records the profile and sample count `n` for every metric.

---

## Supported Output Formats

### UltronForge Named Dynamic GGUF Presets (`UF-*` — Auto-Scaled, Standard GGUF v3)

Select any `UF-*` preset directly (`--format UF-Q4_K_XL`) with **zero manual `--target-size-gb` calculation**. Each preset scales automatically to any model size (0.5B–671B+) while enforcing per-role protection floors (`mHC` / `DeltaNet` / `PLE` / routers / output / attention / shared experts) via KL-Knapsack and standard `ggml` blocks runnable in Ollama, LM Studio, and `llama.cpp`:

| Preset ID | Target Eff. BPW | Critical-Role Protection Floors | ~8B / ~32B / ~70B Size |
| :--- | :---: | :--- | :---: |
| **`UF-IQ2_XXS`** | `2.25` | Micro/Router `Q8_0`, Out/Embed `Q4_K`, Attn/ShExp `IQ4_XS`, PLE `IQ4_NL`, FFN `IQ1_M`/`IQ2_XXS` | ~2.4 / ~9.1 / ~19.8 GB |
| **`UF-Q2_K_XL`** | `2.85` | Micro/Router `Q8_0`, Out `Q6_K`, Attn/ShExp `Q4_K`, PLE `IQ4_NL`, FFN `Q2_K` *(imatrix-safe)* | ~3.0 / ~11.5 / ~25.1 GB |
| **`UF-Q3_K_XL`** | `3.75` | Micro/Router `Q8_0`, Out/Embed `Q6_K`, Attn V/O `Q5_K`, Q/K & ShExp `Q4_K`, PLE `IQ4_NL`, FFN `Q3_K` | ~3.9 / ~15.1 / ~32.9 GB |
| **`UF-IQ4_XS`** | `4.35` | Micro/Router `Q8_0`, Out/Embed/Attn V-O `Q6_K`, Q/K & ShExp `Q4_K`, PLE `IQ4_NL`, FFN `IQ4_XS` | ~4.5 / ~17.5 / ~38.2 GB |
| **`UF-Q4_K_XL`** *(Default)* | `4.75` | Micro/Router/Out `Q8_0`, Embed/Attn V-O `Q6_K`, Q/K & ShExp `Q5_K`, PLE `IQ4_NL`, FFN `Q4_K` | ~4.9 / ~19.1 / ~41.7 GB |
| **`UF-Q5_K_XL`** | `5.75` | Micro/Router/Out/Embed/Attn V-O `Q8_0`, Q/K & ShExp `Q6_K`, PLE `IQ4_NL`, FFN `Q5_K` | ~5.9 / ~23.1 / ~50.4 GB |
| **`UF-Q6_K_XL`** | `6.75` | Micro/Router/Out/Embed/Attn/ShExp/PLE `Q8_0`, FFN `Q6_K` | ~6.9 / ~27.1 / ~59.2 GB |
| **`UF-Q8_K_XL`** | `8.55` | Micro-critical `F16`, all other matrices `Q8_0` | ~8.7 / ~34.3 / ~74.9 GB |

Run `ultronforge presets` to inspect the full table from the CLI.

### All Format Groups

| Format Group | Format IDs | Compatible Runtime |
| :--- | :--- | :--- |
| **Named Dynamic GGUF (`UF-*`)** | `UF-Q4_K_XL`, `UF-Q3_K_XL`, `UF-IQ4_XS`, `UF-Q5_K_XL`, `UF-Q6_K_XL`, `UF-Q8_K_XL`, `UF-Q2_K_XL`, `UF-IQ2_XXS` | Ollama, LM Studio, `llama.cpp` |
| **Custom-Budget Dynamic GGUF** | `ULTRON_GGUF_DYNAMIC` (with explicit `--target-size-gb`, `--target-bpw`, or `--tier vram_24gb_fit`) | Ollama, LM Studio, `llama.cpp` |
| **Fixed GGUF Presets** | `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `IQ4_XS`, `IQ4_NL`, `Q3_K_M`, `IQ3_M`, `IQ3_XS`, `Q2_K`, `IQ2_M`, `IQ2_XXS`, `IQ1_M` | Ollama, LM Studio, `llama.cpp` |
| **Safetensors / GPU Formats** | `FP8_E4M3`, `FP8_E5M2`, `HQQ_4BIT`, `HQQ_3BIT`, `BNB_NF4`, `BNB_INT8`, `FULL_BF16` | `vLLM`, `SGLang`, `Transformers` |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/bamboysan/ultronforge.git
cd ultronforge

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

pip install -e .
# Optional GPU quantization, evaluation datasets, and HF Hub dependencies:
pip install -e ".[gpu,eval]"
```

### 2. CLI Usage

```bash
# Check local PyTorch, CUDA, and llama.cpp PATH status
ultronforge info

# Inspect architecture metadata without downloading weights
ultronforge inspect https://huggingface.co/org/model-name

# List named UltronForge Dynamic GGUF presets (`UF-*`) with BPW & size projections
ultronforge presets

# Quantize with a named auto-scaled preset (no manual GB target needed!)
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format UF-Q4_K_XL \
  --imatrix-mode gpu_only \
  --storage auto \
  --push-to-hub "username/model-gguf"

# Or target an exact file size budget with ULTRON_GGUF_DYNAMIC
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_GGUF_DYNAMIC \
  --target-size-gb 24.0 \
  --imatrix-mode gpu_only \
  --storage auto \
  --push-to-hub "username/model-gguf"

# Verify GGUF v2/v3 binary header and per-type quantization histogram
ultronforge verify ./path/to/model.gguf

# Run 9-suite evaluation in full uncapped native mode (supports --gguf-pattern & remote --api-url/--api-model)
ultronforge eval-hf "https://huggingface.co/username/model-gguf" \
  --profile standard --eval-mode full --thinking auto --sampling native --ctx-size auto --kv-cache q8_0 --publish-to-hf

# Compare two eval_summary.json runs side-by-side and export a Markdown H2H table
ultronforge compare runs/baseline/eval_summary.json runs/candidate/eval_summary.json -o comparison.md

# Serve a GGUF or HF checkpoint via OpenAI/Ollama-compatible HTTP API
ultronforge serve "https://huggingface.co/username/model-gguf" --port 8000 --tunnel

# Launch local web UI (http://127.0.0.1:8765)
ultronforge studio

# Run synthetic 3-layer unit micro-benchmark
ultronforge bench --gguf-arena --seed 42 -o runs/bench_gguf
```

### 3. Colab Notebooks

- [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb): 5-cell notebook (install, configure, quantize/publish, 9-suite benchmark, serve).
- [notebooks/serve_ultronforge_colab.ipynb](notebooks/serve_ultronforge_colab.ipynb): 3-cell notebook for downloading and serving an existing model.

---

## Known Limitations

- **Information-Theoretic Trade-off:** Lower bit-widths reduce precision. In practice, quality degradation increases noticeably below ~3.0 bpw, especially on multi-step math, strict instruction following, and competitive coding.
- **No Unverified Claims:** Synthetic micro-benchmark ratios (`ultronforge bench --gguf-arena`) do not transfer 1:1 to real 30B–600B checkpoints; always compare against a baseline using `ultronforge eval-hf --profile standard` or `full`.
- **VRAM Offloading:** Checkpoints larger than available GPU VRAM (including models with large `per_layer_token_embd` tables) require partial CPU offloading, which reduces decoding throughput relative to full-VRAM residency.
- **In-Place BRECQ Scope:** Currently supports standard GQA attention, per-tensor Q/K/V on hybrid gated-Q layers, Dense SwiGLU MLP, and MoE Shared Experts (`Q2_K`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q6_K`, `Q8_0`); 3D fused routed expert banks rely on AGD + `imatrix` + `llama-quantize`.

---

## Testing & Documentation

```bash
pip install -e ".[dev]"
pytest -v
```

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — Technical specification and mathematical formulation
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [LICENSE](LICENSE)
