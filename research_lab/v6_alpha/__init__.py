"""UltronSpec-Lossless `v6.0-alpha` — Isolated Research Prototype (`research_lab/v6_alpha/`).

Strictly isolated from production `src/ultronforge/` (`v5.3.0`) until Gate 3 real-MoE live validation passes.
Modules:
  - `culp2_codec`: Shared-LUT `.culp v2.2` encoder, aligned-u32 CPU verifier, and Batched Shared-LUT CUDA C++ kernel.
  - `spec_scheduler`: Data-driven Concave Cache Knapsack, Decaying LFU-LRU cache, Optimal-J* MultiLayer-SpecStop,
    and exact Leviathan rejection sampling.
  - `moe_offload_engine`: End-to-end PyTorch MoE self-speculative offload wrapper (`UltronSpecMoEEngine`).
"""

from __future__ import annotations

__version__ = "6.0.0-alpha.1"
