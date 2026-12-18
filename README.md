<p align="center">
  <img src="docs/assets/banner.svg" alt="UltronForge Banner" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Version-5.0.0-0A0A0A?style=for-the-badge" alt="Version 5.0.0" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Format-GGUF_v3_%7C_FP8-0EA5E9?style=for-the-badge" alt="GGUF v3 and FP8" />
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-Passing-22C55E?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" /></a>
</p>

<p align="center">
  <strong>Experimental open-source GGUF / FP8 quantization pipeline, 9-suite benchmark runner, and Hugging Face Hub publisher.</strong>
</p>

> **Project Status — Active Research & Trial-and-Error:** UltronForge is an experimental research codebase currently under iterative testing. **No real-world multi-billion-parameter accuracy claims are made yet.** Any quality or throughput figures for real LLMs must be measured directly on your target checkpoint and compared against a baseline using `ultronforge eval-hf --profile standard` or `full`.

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
   - Optional in-place patching of `Q2_K`, `IQ4_XS`, `Q4_K`, `Q6_K`, and `Q8_0` blocks via Cholesky OBC, Discrete Coordinate Descent, Coupled Attention / SwiGLU / Shared-Expert BRECQ (patches accepted only when calibration MSE decreases), and 1-homogeneous FP16 superblock scale + RMSNorm JSD refinement (with `step=0` held-out rollback).
5. **Direct GGUF v3 Streaming & Storage Management (`gguf_stream_writer.py`, `runner.py`):**
   - Optional `--direct-gguf` writes quantized GGUF v3 tensors layer-by-layer without an intermediate BF16 GGUF file.
   - Dual-volume `DiskGuard` routes source downloads, intermediate files, and staging across local NVMe and mounted external storage with per-shard crash recovery.

---

## Verification Data

### A. Controlled Synthetic Unit Benchmark (`ultronforge bench --gguf-arena --seed 42`)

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

### B. 9-Suite Real Model Evaluation (`ultronforge eval-hf`)

Use `ultronforge eval-hf` to measure real quantized checkpoints directly across:
- **Multiple-Choice / Knowledge:** `MMLU-Pro`, `MMLU`, `GPQA Diamond`
- **Mathematics:** `GSM8K`, `MATH-500` (`\boxed{}` + SymPy symbolic equivalence)
- **Code Execution (isolated subprocess):** `HumanEval+`, `LiveCodeBench` (direct JSONL with `evalplus/mbppplus` fallback)
- **Constraints & Structured Output:** `IFEval` (25 rule checkers), `BBH + LongCtx Needle + JSON ToolCall`
- **Measurements:** per-suite score `±SE`, sample count `n`, decode/prefill `tok/s`, median TTFT, peak GPU VRAM, file size (GB), optional `WikiText-2` perplexity (`llama-perplexity`), and raw per-item `eval_details.jsonl` logs.

Three profiles are built in: `quick` (smoke subset, wide `±SE`), `standard` (~730 items), and `full` (full splits). Hugging Face `model-index:` metadata automatically records the profile and sample count `n` for every metric.

---

## Supported Output Formats

| Format Group | Format IDs | Compatible Runtime |
| :--- | :--- | :--- |
| **Dynamic Mixed-Precision GGUF** | `ULTRON_GGUF_DYNAMIC` (with `--target-size-gb` or `--target-bpw`) | Ollama, LM Studio, `llama.cpp` |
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

# Quantize to standard GGUF with a target file size budget
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format ULTRON_GGUF_DYNAMIC \
  --target-size-gb 24.0 \
  --storage auto \
  --push-to-hub "username/model-gguf"

# Verify GGUF v2/v3 binary header and per-type quantization histogram
ultronforge verify ./path/to/model.gguf

# Run 9-suite evaluation and optionally update the HF repo README.md
ultronforge eval-hf "https://huggingface.co/username/model-gguf" \
  --profile standard --concurrency 4 --publish-to-hf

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
- **In-Place BRECQ Scope:** Currently supports standard GQA attention, per-tensor Q/K/V on hybrid gated-Q layers, Dense SwiGLU MLP, and MoE Shared Experts (`Q2_K`, `IQ4_XS`, `Q4_K`, `Q6_K`, `Q8_0`); 3D fused routed expert banks rely on AGD + `imatrix` + `llama-quantize`.

---

## Testing & Documentation

```bash
pip install -e ".[dev]"
pytest -v
```

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — Technical specification and mathematical formulation
- [docs/LAUNCH_PLAYBOOK.md](docs/LAUNCH_PLAYBOOK.md) — Verification and release checklist
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [LICENSE](LICENSE)
