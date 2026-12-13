# ULTRON-X v4.0: Sub-2-Bit Cross-Expert Factored MoE Compression with Zero-Materialization GEMV, Post-Residual Hessian Error Cancellation & Zipfian Async Prefetching

**UltronForge Technical Whitepaper — Version 1.0.0**  
*Repository:* <https://github.com/bamboysan/ultronforge> · *License:* MIT

---

## Abstract

Frontier open-weight Large Language Models increasingly rely on ultra-sparse Mixture-of-Experts (MoE) routing (64–512+ experts per layer, top-2 to top-8 active), hybrid attention, Multi-Token Prediction (MTP), and giant Per-Layer N-Gram Embedding (PLE) tables. While active compute per generated token remains modest, total checkpoint size routinely exceeds **100 GB–600+ GB in BF16**, creating a severe GPU memory-capacity and HBM-bandwidth wall.

We present **ULTRON-X v4.0** (*Hybrid Spectral-Residual Codec*), an open-source 1-to-1 architectural compression codec and single-GPU runtime built inside **UltronForge**. Rather than treating every expert weight matrix as an independent 2D block for uniform quantization, ULTRON-X exploits cross-expert manifold correlation, algebraic factorization, and post-quantization error geometry through five coupled innovations:

1. **Cross-Expert Shared-Subspace `DeltaMoE` Factorization (2D & 3D):** Decomposes $E$ experts into a shared FP16 mean expert $W_{\text{mean}}$, shared orthonormal Tucker bases $(U, V)$, tiny INT8 expert-specific cores $C_e$, sparse FP16 salient residuals $S_e$, and Hadamard-rotated Base-3 (`5 trits/byte = 1.600 bpw`) residual planes, guarded by a millisecond **Adaptive Energy-Guarded Fidelity Floor** ($\ge 0.90$ cosine).
2. **Zero-Materialization Factored MoE GEMV + Fused Triton Base-3 LUT Kernel:** Evaluates $x W_e^T$ directly in factored space without ever materializing $(M, N)$ expert weights in HBM, computing shared projections once per layer across all active experts (**7.93× measured decode speedup** at Qwen4 dimensions with $< 3 \times 10^{-6}$ max diff).
3. **Post-Residual Exact Error Cancellation + 1-Pass Activation Hessian Calibration:** Quantizes Hadamard Base-3 planes *before* selecting sparse FP16 outliers so rescued entries exactly cancel inverse-Hadamard quantization noise bleed on heavy-tailed activation channels (**10.3× lower activation-output MSE**, cosine `0.925 -> 0.993`, at **zero extra storage bytes**).
4. **Zipfian Hot-Expert LRU Cache + Async CUDA Stream Lookahead Prefetcher:** Pins shared bases $(W_{\text{mean}}, U, V)$ in GPU VRAM while paging cold expert cores from pinned host RAM via $O(1)$ OrderedDict LRU and Layer $L \to L+1$ router lookahead prediction.
5. **Universal Frontier Ingestion & O(1) PLE N-Gram Slicing:** Streams `BF16`, `FP16`, `FP32`, `Block-FP8`, and OCP Microscaling `MXFP4`/`NVFP4` one shard at a time (zero-blob disk footprint) and serves compressed multi-million-row N-gram tables directly from CPU RAM via bit-exact $O(1)$ row slicing.

---

## 1. The Ultra-Sparse MoE Memory Wall

In modern sparse MoE architectures, $>92\%$ of checkpoint bytes reside in feed-forward expert weights and auxiliary N-gram lookup tables, yet only $k / E \approx 1.5\% - 6\%$ of experts activate for any given decode token. Conventional post-training quantization (e.g., uniform INT4/GGUF `Q4_K_M`) treats each expert matrix $W_e \in \mathbb{R}^{M \times N}$ independently:

- At 4 bits/weight (`~4.5 bpw`), a 105 GB BF16 checkpoint still occupies **~30 GB**, exceeding typical single-GPU VRAM.
- Pushing uniform quantization down to 2 bits/weight (`~2.5 bpw`) causes severe logit KL-divergence spikes and catastrophic reasoning degradation because uniform bit budgets cannot absorb heavy-tailed activation channels or cross-expert structure.

ULTRON-X breaks the uniform bit-rate barrier by separating **shared cross-expert structure**, **low-rank expert specialization**, **Hadamard-smoothed bulk residuals**, and **exact Hessian-salient outlier cancellation**.

---

## 2. Mathematical Formulation of ULTRON-X v4.0

### 2.1 Cross-Expert `DeltaMoE` Decomposition (3D Fused & 2D Separated Experts)

Given a layer's expert tensor stack $\{W_e\}_{e=0}^{E-1} \subset \mathbb{R}^{M \times N}$ (either natively fused 3D `(E, M, N)` or automatically grouped across shards from 2D separated experts `experts.{0..E}.{gate,up,down}_proj.weight`):

$$W_e \approx \underbrace{W_{\text{mean}}}_{\text{Shared FP16}} + \underbrace{U \, C_e \, V}_{\text{Shared } (U,V) \text{ + INT8 Core } C_e} + \underbrace{\hat{Z}_e H}_{\text{Block-Hadamard Base-3}} + \underbrace{S_e}_{\text{Sparse FP16 Post-Residual}}$$

1. **Universal Mean Expert:** $W_{\text{mean}} = \frac{1}{E}\sum_{e=0}^{E-1} W_e$ stored once in FP16.
2. **Streaming Shared Subspace $(U, V)$:** Accumulated via bounded chunk Gram matrices on GPU without materializing full float32 copies:
   $$G_L = \sum_{e=0}^{E-1} \Delta_e \Delta_e^T, \quad G_R = \sum_{e=0}^{E-1} \Delta_e^T \Delta_e, \quad \Delta_e = W_e - W_{\text{mean}}$$
   Top-$r_u$ eigenvectors of $G_L$ form $U \in \mathbb{R}^{M \times r_u}$ and top-$r_v$ eigenvectors of $G_R$ form $V \in \mathbb{R}^{r_v \times N}$ (quantized row-wise to INT8).
3. **Tiny Per-Expert Tucker Core:** $C_e = U^T \Delta_e V^T \in \mathbb{R}^{r_u \times r_v}$ quantized to INT8 (~36 KB per expert — small enough to fit cleanly in GPU L1/SRAM).
4. **Adaptive Energy-Guarded Fidelity Floor:** For ultra-compact 0-plane MoE presets (`ULTRON_X_HYPER`, legacy alias `ULTRON_X_SUB10GB`), ULTRON-X probes 4 evenly spaced experts in ~5 ms prior to packing. If estimated 0-plane cosine similarity falls below $\tau_{\text{floor}} = 0.90$ (indicating a high-rank, highly specialized layer), the layer automatically escalates to 1-plane Block-Hadamard Base-3 (`1.600 bpw`).

### 2.2 Post-Residual Exact Error Cancellation + 1-Pass Activation Hessian

A subtle geometric failure mode occurs when sparse FP16 outliers are extracted *before* Block-Hadamard ternary quantization:

- Suppose entry $(i, j)$ in heavy-tailed activation channel $j$ is removed prior to Hadamard rotation $Z = R H$.
- Quantizing $Z \to \hat{Z} = Z - E_Z$ introduces noise $E_Z$ across rotated coordinates.
- Upon inverse rotation $\hat{R} = \hat{Z} H = R - E_Z H$, quantization noise from all other columns spreads back onto coordinate $(i, j)$ and gets amplified by the outlier activation variance $H_{jj} = \mathbb{E}[X_j^2]$!

**ULTRON-X v4.0 Solution — Post-Residual Exact Error Cancellation:**  
We quantize the Block-Hadamard Base-3 planes *first*, recover the exact post-ternary residual in weight space at zero extra unpacking cost:

$$E_{\text{post}} = R - \hat{Z} H = E_Z H$$

and select the top-$k$ sparse FP16 rescue entries strictly by second-order OBQ importance:

$$\text{Salience}(i, j) = \left|(E_{\text{post}})_{ij}\right| \sqrt{H_{jj}}$$

storing $S_e[i, j] = (E_{\text{post}})_{ij}$ in FP16. At inference time, for every rescued entry $(i, j) \in \text{supp}(S_e)$:

$$\hat{W}_e[i, j] = W_{\text{core}}[i, j] + \hat{R}[i, j] + \bigl(R[i, j] - \hat{R}[i, j]\bigr) = W_e[i, j]$$

yielding **exact zero quantization error** (down to FP16 epsilon) on critical outlier channels. On heavy-tailed activation benchmarks (`25x` spiked channels), this single algebraic reordering reduces activation-output MSE by **10.3×** (`0.48208 -> 0.04663`, cosine `0.92545 -> 0.99303`) at **zero additional bytes**. When calibration data is unavailable, ULTRON-X automatically falls back to zero-pass Spectral-Leverage × Excess-Kurtosis salience.

### 2.3 Zero-Materialization Factored MoE GEMV & Fused Triton Base-3 Kernel

Rather than reconstructing $W_e \in \mathbb{R}^{M \times N}$ in HBM for each of the $k$ active experts during decode ($T \le 64$), ULTRON-X computes:

$$y_e = x W_e^T = \underbrace{x W_{\text{mean}}^T}_{\text{Computed } 1\times/\text{layer}} + \Bigl(\bigl(\underbrace{x V^T}_{1\times/\text{layer}}\bigr) C_e^T\Bigr) U^T + x S_e^T + \bigl(\underbrace{x H}_{1\times/\text{layer}}\bigr) \hat{Z}_e^T$$

- Shared projections $x W_{\text{mean}}^T$, $x V^T$, and $x H$ are computed **once per layer**, eliminating redundant FLOPs across all $k$ active experts.
- Sparse outlier multiplication $x S_e^T$ gathers only the $\sim 1\%$ active input columns and scatter-adds into the output vector.
- Our fused Triton kernel (`src/ultronforge/kernels/triton_base3.py`) decodes 5-trits-per-byte `uint8` weights directly inside GPU registers via integer modulo/division without writing intermediate float matrices to HBM.

**Measured PyTorch Benchmark** at Qwen4 expert dimensions (`M=1024, N=2048, top-8, T=1`):
- Full-matrix reconstruction baseline: `210.2 ms`
- Zero-Materialization Factored MoE GEMV: **`26.5 ms`** (**7.93× faster**, max abs diff `2.1e-6` on 0-plane and `1.0e-7` on 1-plane Base-3).

### 2.4 Zipfian Hot-Expert LRU Cache & Lookahead Prefetching

Because real MoE routing follows a heavy-tailed Zipfian distribution, `ZipfianExpertCache` (`src/ultronforge/kernels/expert_cache.py`) keeps $(W_{\text{mean}}, U, V)$ permanently resident in GPU VRAM while caching only the hot fraction (`expert_cache_fraction`) of expert cores in an $O(1)$ `OrderedDict` VRAM LRU cache. `LookaheadExpertPredictor` projects Layer $L$ hidden states through Layer $L+1$'s lightweight router weight to schedule non-blocking DMA transfers over a secondary CUDA stream from pinned CPU RAM.

---

## 3. Reproducible 3-Architecture Benchmark Arena

All numbers below are reproducible on any machine via `ultronforge bench --arena --seed 42`:

![UltronForge 3-Architecture Pareto Benchmark Arena](assets/benchmark_pareto.svg)

| Architecture | Method | Eff. BPW | Ratio vs BF16 | PPL | Logit KL ↓ | Top-1 Agree ↑ | Pareto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Dense SwiGLU** | `BF16` *(Reference)* | `16.00` | `1.00x` | `105.33` | `0.00000` | `100.0%` | YES |
| **Dense SwiGLU** | `FP8_E4M3` | `8.25` | `1.94x` | `105.56` | `0.00135` | `98.9%` | - |
| **Dense SwiGLU** | `INT4_RTN` | `4.50` | `3.56x` | `112.90` | `0.01888` | `89.2%` | - |
| **Dense SwiGLU** | `INT2_RTN` | `2.50` | `6.40x` | `160.40` | `0.34914` | `41.9%` | YES |
| **Dense SwiGLU** | **`ULTRON_X_ULTRA`** | **`5.76`** | **`2.78x`** | **`105.72`** | **`0.00064`** | **`100.0%`** | **YES** |
| **Dense SwiGLU** | **`ULTRON_X_EXTREME`** | **`3.44`** | **`4.66x`** | **`105.69`** | **`0.00358`** | **`89.8%`** | **YES** |
| **Dense SwiGLU** | **`ULTRON_X_HYPER`** | **`3.31`** | **`4.83x`** | **`105.88`** | **`0.00845`** | **`91.9%`** | **YES** |
| **2D MoE (16E top-2)** | `BF16` *(Reference)* | `16.00` | `1.00x` | `97.66` | `0.00000` | `100.0%` | YES |
| **2D MoE (16E top-2)** | `FP8_E4M3` | `8.25` | `1.94x` | `97.48` | `0.00100` | `99.3%` | - |
| **2D MoE (16E top-2)** | `INT4_RTN` | `4.50` | `3.56x` | `98.19` | `0.01288` | `89.9%` | - |
| **2D MoE (16E top-2)** | `INT2_RTN` | `2.50` | `6.40x` | `120.89` | `0.26767` | `36.2%` | - |
| **2D MoE (16E top-2)** | **`ULTRON_X_ULTRA`** | **`6.23`** | **`2.57x`** | **`97.84`** | **`0.00044`** | **`94.9%`** | **YES** |
| **2D MoE (16E top-2)** | **`ULTRON_X_EXTREME`** | **`3.99`** | **`4.01x`** | **`98.25`** | **`0.00213`** | **`96.4%`** | **YES** |
| **2D MoE (16E top-2)** | **`ULTRON_X_HYPER`** | **`2.05`** | **`7.82x`** | **`99.28`** | **`0.01106`** | **`90.6%`** | **YES** |
| **3D MoE + PLE N-Gram** | `BF16` *(Reference)* | `16.00` | `1.00x` | `104.23` | `0.00000` | `100.0%` | YES |
| **3D MoE + PLE N-Gram** | `INT4_RTN` | `4.50` | `3.56x` | `101.81` | `0.01648` | `81.9%` | YES |
| **3D MoE + PLE N-Gram** | `INT2_RTN` | `2.50` | `6.40x` | `170.24` | `0.31641` | `54.4%` | - |
| **3D MoE + PLE N-Gram** | **`ULTRON_X_EXTREME`** | **`3.41`** | **`4.69x`** | **`105.78`** | **`0.02517`** | **`78.3%`** | **YES** |
| **3D MoE + PLE N-Gram** | **`ULTRON_X_HYPER`** | **`1.50`** | **`10.67x`** | **`123.88`** | **`0.11597`** | **`57.2%`** | **YES** |

### Live Cloud Checkpoint Proof
On a full 105.84 GB BF16 3D Fused MoE + PLE N-Gram checkpoint (256 experts/layer, 40 layers, 128 N-gram shards), UltronForge's Zero-Blob Streaming Engine compressed the entire checkpoint to **11.837 GB (`8.94x` compression)** in **4.39 minutes on a single GPU**, preserving all 1,099 critical router, norm, shared-expert, embedding, and LM-head tensors in lossless BF16 while achieving `23x` compression on fused MoE experts and `9.3x` on PLE N-gram tables.

---

## 4. Honest Limitations & Future Work

Scientific transparency is central to UltronForge:
- **High-Rank Orthogonal Experts:** If an MoE model is trained with strictly orthogonal, zero-correlation experts, the Adaptive Fidelity Guard automatically escalates 0-plane layers to 1-plane Base-3, trading extreme 20× expert ratios for ~5.5×–7× compression to preserve $\ge 0.90$ cosine fidelity.
- **Ultra-Large Batch Prefill:** Zero-Materialization Factored GEMV maximizes single-user / small-batch decode throughput ($T \le 64$). For massive batch prefill ($T > 64$), the runtime automatically switches to bounded Tensor-Core batched reconstruction.
- **Native CUDA/CUTLASS Multi-GPU Kernels:** Future work includes fused CUTLASS/CuTe Tensor-Core Base-3 kernels and Tensor-Parallel / Expert-Parallel sharding for multi-node cluster inference.

---

## Citation

```bibtex
@software{ultronforge2026,
  title   = {UltronForge: Sub-2-Bit Cross-Expert Factored MoE Compression and Zero-Materialization Runtime},
  author  = {UltronForge Contributors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/bamboysan/ultronforge}
}
```
