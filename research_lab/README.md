# UltronForge Autonomous AI Research Lab (`v5.3.0` -> `v6.0` Frontier)

> **Strict Workspace Isolation:** Everything inside `research_lab/` is an isolated experimental research sandbox. Production code in `src/ultronforge/` (`v5.3.0`) is **never** modified until a breakthrough passes both local PoC verification and real-GPU Gate 1–2 validation.

## Mission
Static low-bit lossy quantization (`UF-Q3_K_XL`, `UF-Q4_K_XL`, `ULTRON_GGUF_DYNAMIC`, `UD-Q3_K_XL`) faces a hard Shannon rate-distortion ceiling on precision-sensitive reasoning (LiveCodeBench, MATH-500), and multi-hundred-billion / trillion-parameter checkpoints still exceed single consumer GPUs (16–24 GB VRAM).

This lab investigates **post-training, inference-time, compression, memory-hierarchy, CUDA kernel, caching, and scheduling algorithms** that extract **100% bit-exact BF16/FP8 intelligence** from existing pre-trained Dense & Sparse MoE checkpoints on **single consumer GPUs + commodity RAM/NVMe**.

## 4-Role Autonomous Research Protocol
1. **Principal Investigator (PI):** Formulates high-leverage, non-incremental hypotheses (`H1`–`H12`) with explicit quantitative kill criteria.
2. **Algorithm & Information Theorist:** Derives closed-form mathematical bounds before coding.
3. **ML Systems & Kernel Engineer:** Implements deterministic PyTorch / NumPy / GGML / Disk-I/O / CUDA C++ PoCs in `research_lab/experiments/`.
4. **Red-Team Skeptic (Adversarial Reviewer):** Actively falsifies every win and permanently logs every negative or partial finding (`exp_002`, `exp_003`, `exp_006`, `exp_008`, `exp_011`).

## Directory Map
- [`v6_alpha/`](v6_alpha/) — Modular `UltronSpec-Lossless v6.0-alpha` prototype package (`culp2_codec.py`, `spec_scheduler.py`, `moe_offload_engine.py`, including 2D-grid `decode_batch_shared_lut` CUDA kernel).
- [`state/hypotheses.json`](state/hypotheses.json) — Structured hypothesis registry (`H1`–`H16`) with mathematical bounds, kill criteria, and verdicts.
- [`state/experiments.jsonl`](state/experiments.jsonl) — Append-only structured telemetry log of all executed PoC & real NVIDIA L4 silicon runs.
- [`state/findings.md`](state/findings.md) — Rolling lab notebook documenting Phase 1–4 breakthroughs, falsifications, real L4 silicon passes, and Red-Team audits.
- [`state/real_l4_v21_turbo_gate1_gate2_report.json`](state/real_l4_v21_turbo_gate1_gate2_report.json) — Verified REAL NVIDIA L4 silicon report (`83.68 GB/s` CUDA decode, `2.08x` dual-stream PCIe doubling, `0` bit errors across `16.78M` real `Qwen4-35B-A3B` weights).
- [`experiments/`](experiments/) — Reproducible PoCs (`exp_001` through `exp_016`).
- [`notebooks/UltronForge_v6_Gate1_Gate2_Colab_Validator.ipynb`](notebooks/UltronForge_v6_Gate1_Gate2_Colab_Validator.ipynb) — Gate 1–2 Real-Checkpoint & `.culp v2.1 Turbo` CUDA Silicon Validator.
- [`notebooks/UltronForge_v6_Gate3_Live_MoE_Colab.ipynb`](notebooks/UltronForge_v6_Gate3_Live_MoE_Colab.ipynb) — Gate 3 Live Open-Weight MoE (`OLMoE-1B-7B` / `Qwen1.5-MoE-A2.7B`) End-to-End Validator.
- [`dashboard/`](dashboard/) — Live Preview Web App v4.0 (`python research_lab/dashboard/server.py`, default `http://127.0.0.1:8799`).
- [`papers/breakthrough_blueprint_v6.md`](papers/breakthrough_blueprint_v6.md) — Formal technical whitepaper & v6 systems blueprint.

## Quickstart
```bash
# Phase 1 PoCs (H1-H5)
python research_lab/experiments/exp_001_roofline_moe_storage_physics.py
python research_lab/experiments/exp_002_dfloat11_lossless_entropy_coding.py
python research_lab/experiments/exp_002b_cond_ulp_v2.py
python research_lab/experiments/exp_003_speculative_tree_moe_coalescing.py
python research_lab/experiments/exp_003b_moe_specstop_cold_budget.py
python research_lab/experiments/exp_004_tiered_hot_expert_prefetch_sim.py
python research_lab/experiments/exp_005_adaptive_precision_verifier_hybrid.py

# Phase 2 PoCs (H6-H9)
python research_lab/experiments/exp_006_multilayer_moe_specstop.py
python research_lab/experiments/exp_007_condulp_v2_gpu_parallel_format.py
python research_lab/experiments/exp_008_hybrid_cpu_gpu_cold_compute.py
python research_lab/experiments/exp_009_colab_real_gpu_validation_harness.py --smoke

# Phase 3 PoCs (H10-H12: 32 KB Static-SRAM CUDA Kernel, Shared-LUT Engine, Colab Gate 1-2 Notebook)
python research_lab/experiments/exp_010_culp_v2_cuda_triton_kernel.py
python research_lab/experiments/exp_011_e2e_culp2_slab_engine_sim.py
python research_lab/experiments/exp_011b_shared_layer_lut_slab_engine.py
python research_lab/experiments/exp_012_verify_colab_gate_suite.py

# Launch the Live Preview Research Dashboard v3.0 (http://127.0.0.1:8799)
python research_lab/dashboard/server.py
```
