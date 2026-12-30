# HYPERION-GGUF: Pre-Quantization Gauge Transforms, Budgeted Mixed-Precision Allocation & In-Place Refinement for Standard GGUF

**UltronForge Technical Specification — Version 5.3.0**  
*Repository:* <https://github.com/bamboysan/ultronforge> · *License:* MIT

---

## Abstract

Standard `.gguf` files executed by `llama.cpp`, Ollama, and LM Studio avoid custom runtime lock-in, but naive uniform quantization degrades accuracy under tight size budgets—particularly when weights or activations exhibit heavy-tailed outlier channels or heterogeneous layer sensitivity.

This document specifies the methods implemented in **UltronForge v5.3** (`UF-*` / `ULTRON_GGUF_DYNAMIC`) that operate within standard `ggml` block formats without modifying inference runtimes:

1. **Pre-Quantization Gauge Transforms (AGD):** Offline-fusable Pre-RMSNorm orthogonal rotation ($Q^T Q = I$), Gated-Attention-safe intra-attention $Q_{VO}$ / MLA latent rotation, and $\alpha = 0.5$ SwiGLU scale equalization + salience sorting.
2. **Budget-Constrained Mixed-Precision Allocation:** Multiple-Choice Knapsack allocation over block-size-legal `ggml` types (`QK_K=256` vs `QK=32`) combined with MoE-offload `llama-imatrix` calibration.
3. **Optional Functional MoE Compaction (`REAP-OMP+`):** `O(1 layer)` shard-streaming expert compaction triggered only below `1.85 bpw`.
4. **In-Place Block Refinement:** Cholesky OBC, Discrete Coordinate Descent, Coupled Attention / SwiGLU / Shared-Expert BRECQ with strict monotonic calibration-MSE gating, and 1-homogeneous superblock FP16 scale + RMSNorm JSD refinement with `step=0` held-out rollback.

---

## 1. Mathematical Formulation

### 1.1 Pre-RMSNorm Orthogonal Rotation

For Pre-RMSNorm Transformer residual streams, an orthogonal matrix $Q \in \mathbb{R}^{d \times d}$ ($Q^T Q = I$) commutes with RMS normalization once RMSNorm gain $\gamma$ is absorbed into downstream linear weights:

$$W_{\text{in}}' = W_{\text{in}} \operatorname{diag}(\gamma) Q, \qquad W_{\text{out}}' = Q^T W_{\text{out}}$$

UltronForge constructs block Householder-Hadamard transforms $Q = R_m \otimes H_b$ supporting both power-of-2 and non-power-of-2 hidden sizes. Because $Q$ is fused offline into adjacent weights, runtime execution requires no additional operations.

### 1.2 Gated-Attention Guard & Intra-Subspace Gauges

- **Intra-MLA / GQA $Q_{VO}$:** When $V$ feeds linearly into $O$, rotating head coordinates by orthogonal $Q_{VO}$ preserves exact layer outputs. When a layer applies an element-wise output gate $\sigma(g) \odot \operatorname{Attn}(Q, K, V)$ between $V$ and $O$, element-wise multiplication does not commute with $Q_{VO}$. UltronForge checks `q_proj.shape[0] == num_heads * head_dim` (and architecture metadata) and skips $Q_{VO}$ rotation whenever gating is detected.
- **SwiGLU Balanced Gauge:** For $\bigl(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}$, scaling row $c$ of $W_{\text{up}}$ by $s_c$ and column $c$ of $W_{\text{down}}$ by $s_c^{-1}$ ($\alpha = 0.5$ equalization) followed by joint permutation $\Pi$ of `(gate, up, down)` preserves layer outputs up to floating-point rounding while grouping similar-magnitude channels into contiguous `ggml` sub-blocks.

### 1.3 Multiple-Choice KL-Divergence Knapsack

Given tensor $i$ with element count $n_i$, sensitivity weight $w_i$, and legal candidate quant types $q \in \mathcal{Q}_i$ (filtered by `N_col % QK(q) == 0` and `imatrix` availability), the allocator solves:

$$\min_{\{q_i \in \mathcal{Q}_i\}} \sum_i w_i \, D(q_i) \quad \text{subject to} \quad \sum_i \operatorname{bytes}(n_i, q_i) \le B$$

Minimum bit-width floors are enforced on routers, embeddings, `lm_head`, attention projections, and shared experts before relaxing routed FFN layers via a marginal-distortion-per-byte min-heap.

### 1.4 In-Place Refinement (`gguf_brecq.py`, `gguf_jsd.py`)

1. **Coupled Block Refinement:** Propagates calibration activations sequentially with $O(1\text{ layer})$ memory, applying Coupled GQA Attention, per-tensor Q/K/V OBC+DCD on gated-Q layers, and Coupled SwiGLU / Shared-Expert BRECQ. Existing GGUF bytes are overwritten only if $\text{MSE}_{\text{new}} < \text{MSE}_{\text{existing}}$.
2. **1-Homogeneous Scale & RMSNorm JSD Refinement:** Uses the 1-homogeneity of `ggml` superblock FP16 scale headers:
   $$\operatorname{dequant}(g \cdot d,\; g \cdot d_{\min},\; q) = g \cdot \operatorname{dequant}(d,\; d_{\min},\; q)$$
   Optimizing scalar gain $g_t$ per linear tensor and FP32 RMSNorm weights under symmetric JSD with mandatory `step=0` validation rollback ensures updates are applied only when held-out validation loss decreases.

---

## 2. Controlled Synthetic Unit Benchmark

Reproducible via `ultronforge bench --gguf-arena --seed 42` on a synthetic 3-layer Pre-RMSNorm Transformer (`hidden=256`, `inter=512`, `vocab=512`, synthetic heavy-tailed outlier channels):

![Synthetic 3-Layer Micro-Benchmark Chart](assets/benchmark_pareto.svg)

| Method *(Synthetic 3-Layer Model, `seed=42`)* | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Top-5 Agree ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `BF16` *(Reference)* | `16.00` | `1.00x` | `0.00000` | `100.0%` | `100.0%` |
| `Greedy Q2_K` | `2.62` | `6.10x` | `0.17452` | `61.6%` | `92.8%` |
| `HYPERION-GGUF (Q2_K+JSD)` | `2.62` | `6.10x` | `0.01837` | `92.0%` | `99.3%` |
| `Greedy IQ4_XS` | `4.25` | `3.76x` | `0.10690` | `76.8%` | `92.0%` |
| `ULTRON-GGUF v2 (IQ4_XS)` | `4.25` | `3.76x` | `0.00460` | `97.1%` | `100.0%` |
| `Greedy Q4_K` | `4.50` | `3.56x` | `0.01584` | `90.6%` | `98.6%` |
| `HYPERION-GGUF (Dynamic+JSD)` | `3.25` | `4.92x` | `0.00414` | `96.4%` | `100.0%` |
| `ULTRON-GGUF v2 (Q4_K)` | `4.50` | `3.56x` | `0.00109` | `95.7%` | `100.0%` |

> **Scope note:** Synthetic micro-benchmark results confirm algorithm mechanics under controlled outlier distributions and should not be extrapolated as real multi-billion-parameter LLM accuracy guarantees. Real checkpoints should be evaluated end-to-end with `ultronforge eval-hf --profile standard` or `full`.

---

## 3. End-to-End Model Evaluation (`ultronforge eval-hf`)

UltronForge evaluates real quantized models via OpenAI-compatible HTTP endpoints (`llama-server` or `transformers`) across 9 public benchmarks (`MMLU-Pro`, `MMLU`, `GSM8K`, `MATH-500`, `GPQA Diamond`, `HumanEval+`, `LiveCodeBench`, `IFEval`, `BBH + LongCtx`) and archives per-item `eval_details.jsonl`, `eval_summary.json`, and `ultron_scorecard.svg`. Every Hugging Face `model-index:` entry includes the evaluation profile and exact sample count `n`.

---

## 4. Limitations

- **Rate-Distortion Limits:** Reducing average precision below ~3.0 bpw introduces measurable accuracy loss on complex reasoning, strict instruction following, and coding tasks regardless of pre-quantization transforms.
- **Large MoE & PLE Checkpoints:** Models whose quantized footprint exceeds GPU VRAM require CPU offloading (`-ot per_layer_token_embd=CPU` or partial layer offload), trading throughput for memory fit.
- **Per-Architecture Behavior:** Novel attention or normalization variants outside standard Pre-RMSNorm / GQA / MLA / SwiGLU fall back selectively to safe transforms (`imatrix` + Knapsack) without applying non-invariant rotations.
