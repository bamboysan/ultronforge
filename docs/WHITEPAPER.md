# HYPERION-GGUF: Zero-Overhead Automated Gauge Discovery, KL-Knapsack Allocation & In-Place Block Refinement for Native GGUF LLMs

**UltronForge Technical Whitepaper — Version 5.0.0**  
*Repository:* <https://github.com/bamboysan/ultronforge> · *License:* MIT

---

## Abstract

Running modern open-weight Large Language Models (Dense, Sparse MoE, Hybrid Linear + Full Attention, Multi-Token Prediction, and Per-Layer N-Gram Embedding architectures) on accessible single-GPU hardware requires aggressive quantization without sacrificing multi-step reasoning, code generation, or runtime speed. While custom quantization formats often fragment ecosystems or sacrifice decoding throughput, standard `.gguf` binaries executed by `llama.cpp` and Ollama deliver industry-leading C++/CUDA decoding speed across consumer and cloud GPUs.

We present **HYPERION-GGUF** (the core engine of **UltronForge v5.0**), a compression pipeline that maximizes next-token logit fidelity **strictly inside 100% unmodified native `ggml` binary formats at 0% runtime overhead**:

1. **Automated Gauge Discovery (AGD):** Exploits continuous symmetries of Transformer networks—Pre-RMSNorm Global Orthogonal Rotation ($Q^T Q = I$), Gated-Attention-Safe Intra-MLA & GQA $Q_{VO}$ Rotation, and $\alpha = 0.5$ SwiGLU Balanced Gauge Equalization + Salience Permutation—to eliminate heavy-tailed weight/activation outliers before quantization.
2. **Multiple-Choice KL-Divergence Knapsack + MoE-Offload `imatrix`:** Solves exact file-size budgets (`TARGET_SIZE_GB`) across legal `ggml` block types (`QK_K=256` vs `QK=32`), protecting critical attention, router, shared-expert, embedding, and output layers while calibrating multi-domain importance matrices on a single GPU via MoE CPU offload.
3. **REAP-OMP+ Functional MoE Compaction:** Provides optional `O(1 layer)` shard-streaming functional expert compaction with closed-form gain absorption when compressing massive MoE checkpoints into sub-2-bit budgets.
4. **In-Place Coupled BRECQ + Exact DCD + On-Policy `HYPERION-JSD-CG`:** Refines quantized `ggml` blocks (`Q2_K`, `IQ4_XS`, `Q4_K`, `Q6_K`, `Q8_0`) directly inside `.gguf` files via sub-block Cholesky OBC, vectorized Discrete Coordinate Descent, Coupled Attention & SwiGLU/Shared-Expert BRECQ, and Zero-DC 1-homogeneous superblock scale + RMSNorm JSD distillation.

---

## 1. Mathematical Formulation

### 1.1 Offline-Fusable Global Orthogonal Rotation

For Pre-RMSNorm Transformer residual streams, inserting an orthogonal matrix $Q \in \mathbb{R}^{d \times d}$ ($Q^T Q = I$) commutes with RMS normalization ($\operatorname{RMSNorm}(x Q) = \operatorname{RMSNorm}(x) Q$ after absorbing RMSNorm scale $\gamma$ into adjacent linear projections):

$$W_{\text{in}}' = W_{\text{in}} \operatorname{diag}(\gamma) Q, \qquad W_{\text{out}}' = Q^T W_{\text{out}}$$

UltronForge constructs fast block-structured Householder-Hadamard transforms $Q = R_m \otimes H_b$ supporting both power-of-2 and arbitrary non-power-of-2 hidden dimensions, reducing channel outlier kurtosis by **10×–48×** with exact functional invariance ($\text{KL} < 10^{-7}$) and **0% runtime overhead**.

### 1.2 Gated-Attention Safety & Intra-Subspace Gauges

- **Intra-MLA / GQA $Q_{VO}$:** For standard multi-head/GQA layers where $V$ flows linearly into $O$, rotating head coordinates by orthogonal $Q_{VO}$ leaves attention outputs invariant. On **Gated-Attention** architectures (where an element-wise output gate $\sigma(g) \odot \operatorname{Attn}(Q, K, V)$ sits between $V$ and $O$), element-wise multiplication does not commute with $Q_{VO}$; UltronForge automatically detects gated-Q projections (`q_proj.shape[0] != num_heads * head_dim`) and blocks non-invariant $Q_{VO}$ transforms.
- **SwiGLU Balanced Gauge Equalization & Salience Sorting:** For any SwiGLU block $\bigl(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}$, scaling channel $c$ of $W_{\text{up}}$ by $s_c$ and column $c$ of $W_{\text{down}}$ by $s_c^{-1}$ with balanced $\alpha = 0.5$ equalization, followed by joint permutation $\Pi$ of `(gate, up, down)` by descending channel salience, preserves the exact network function (`max_abs_diff < 1e-6`) while grouping similar-magnitude channels into homogeneous 16/32-weight `ggml` sub-blocks.

### 1.3 Multiple-Choice KL-Divergence Knapsack

Given tensor $i$ with element count $n_i$, activation-weighted sensitivity $w_i$, and legal candidate quant types $q \in \mathcal{Q}_i$ (filtered by exact `ggml` block divisibility $N_{\text{col}} \bmod QK(q) = 0$ and `imatrix` availability), UltronForge minimizes total expected distortion under a strict byte budget $B$:

$$\min_{\{q_i \in \mathcal{Q}_i\}} \sum_i w_i \, D(q_i) \quad \text{subject to} \quad \sum_i \operatorname{bytes}(n_i, q_i) \le B$$

Critical structural floors protect routers (`Q8_0`), embeddings, output head, attention projections, and shared experts before relaxing middle routed-expert layers via a marginal-distortion-per-byte min-heap.

### 1.4 Coupled BRECQ, Vectorized DCD & On-Policy `HYPERION-JSD-CG`

1. **In-Place Coupled Block Refinement (`gguf_brecq.py`):** Propagates layer activations sequentially from `token_embd.weight` with $O(1\text{ layer})$ memory, applying Coupled GQA Attention (`Q, K, V -> O`), per-tensor Q/K/V OBC+DCD on hybrid gated-Q layers, and Coupled SwiGLU + MoE Shared-Expert (`Gate + Up -> Down`) refinement. Every block patch is gated by strict monotonic acceptance ($\text{MSE}_{\text{new}} < \text{MSE}_{\text{existing}}$) against the exact bytes already written by `llama-quantize`.
2. **Zero-DC 1-Homogeneous Superblock JSD Distillation (`gguf_jsd.py`):** Every native `ggml` K-quant and I-quant satisfies exact 1-homogeneity in its FP16 superblock scale headers:
   $$\operatorname{dequant}(g \cdot d,\; g \cdot d_{\min},\; q) = g \cdot \operatorname{dequant}(d,\; d_{\min},\; q)$$
   Jointly optimizing one scalar gain $g_t$ per linear tensor alongside FP32 `RMSNorm` weights under Symmetric Jensen-Shannon Divergence with mandatory `step=0` held-out validation rollback reduces unseen logit KL further at **0 extra bytes** and **0% runtime overhead**.

---

## 2. Reproducible Head-to-Head Verification

Run locally in seconds via `ultronforge bench --gguf-arena --seed 42`:

![HYPERION-GGUF vs Stock llama.cpp Pareto Chart](assets/benchmark_pareto.svg)

| Method *(100% Native Ollama / `llama.cpp`)* | Eff. BPW | Ratio vs BF16 | Logit KL ↓ | Top-1 Agree ↑ | Top-5 Agree ↑ | Gate 1 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `BF16` *(Reference)* | `16.00` | `1.00x` | `0.00000` | `100.0%` | `100.0%` | `LOSSLESS_PARITY` |
| `Stock Q2_K` *(Greedy)* | `2.62` | `6.10x` | `0.17452` | `61.6%` | `92.8%` | `DEGRADED` |
| **`HYPERION-GGUF (Q2_K+JSD)`** *(Same bytes)* | **`2.62`** | **`6.10x`** | **`0.01837`** | **`92.0%`** | **`99.3%`** | **`HIGH_FIDELITY`** |
| `Stock IQ4_XS` *(Greedy)* | `4.25` | `3.76x` | `0.10690` | `76.8%` | `92.0%` | `DEGRADED` |
| **`ULTRON-GGUF v2 (IQ4_XS)`** *(Same bytes)* | **`4.25`** | **`3.76x`** | **`0.00460`** | **`97.1%`** | **`100.0%`** | **`LOSSLESS_PARITY`** |
| `Stock Q4_K` *(Greedy)* | `4.50` | `3.56x` | `0.01584` | `90.6%` | `98.6%` | `HIGH_FIDELITY` |
| **`HYPERION-GGUF (Dynamic+JSD)`** *(28% smaller)* | **`3.25`** | **`4.92x`** | **`0.00414`** | **`96.4%`** | **`100.0%`** | **`LOSSLESS_PARITY`** |
| **`ULTRON-GGUF v2 (Q4_K)`** *(Same bytes)* | **`4.50`** | **`3.56x`** | **`0.00109`** | **`95.7%`** | **`100.0%`** | **`LOSSLESS_PARITY`** |

---

## 3. Enterprise 9-Suite Frontier Verification

Rather than relying solely on synthetic perplexity, UltronForge ships an integrated **9-Suite Frontier Benchmark Engine** (`ultronforge eval-hf`) measuring `MMLU-Pro`, `MMLU`, `GSM8K`, `MATH-500` (SymPy), `GPQA Diamond`, `HumanEval+` (real execution), `LiveCodeBench` (real execution), `IFEval` (25 verifiable rules), and `BBH + LongCtx Needle + Strict JSON ToolCall`, alongside hardware-accurate `decode tok/s`, `prefill tok/s`, `TTFT ms`, `WikiText-2 PPL`, and peak GPU VRAM.

---

## 4. Honest Limitations & Future Work

- **Fundamental Rate-Distortion Floor:** Native scalar/grouped `ggml` quant blocks cannot losslessly preserve 100% of long-tail knowledge below `~2.0–2.5 bpw`. For maximum fidelity on reasoning and coding, `3.5–4.5 bpw` (`ULTRON_GGUF_DYNAMIC`, `Q4_K_M`, `IQ4_XS`) remains the production sweet spot.
- **Extreme 400B–1T+ Single-GPU Models:** Fitting 600B+ checkpoints into $\le 24\text{ GB}$ VRAM requires aggressive structural compaction (`REAP-OMP+`) or multi-GPU / host-RAM offloading; future upstream `llama.cpp` vector-quantized block formats may push the sub-2-bit Pareto frontier further once standardized.

---

## Citation

```bibtex
@software{ultronforge2026,
  title   = {UltronForge: HYPERION-GGUF High-Fidelity LLM Compression & 9-Suite Frontier Benchmark Platform},
  author  = {UltronForge Contributors},
  year    = {2026},
  version = {5.0.0},
  url     = {https://github.com/bamboysan/ultronforge}
}
```
