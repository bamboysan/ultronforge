"""UltronForge v6.0 Lossless Subsystem (`ultronforge.lossless`).

Bit-exact BF16 conditional residual compression (`.culp v2.2` + Shared-LUT),
32 KB static-SRAM batched CUDA decoding, and multi-layer MoE speculative scheduling.
"""

from __future__ import annotations

from ultronforge.lossless.cuda_kernel import (
    CULP2_CUDA_KERNEL_SOURCE,
    benchmark_culp2_cuda_silicon,
    get_culp2_cuda_module,
)
from ultronforge.lossless.culp2 import (
    CULP2_ARCHIVE_MAGIC,
    CULP2_DIRECT_LIMIT,
    CULP2_ESC_OFF,
    CULP2_ESC_SYM,
    CULP2_LUT_SIZE,
    CULP2_MAGIC,
    CULP2_MAX_LEN,
    PackedExpertCulp2,
    SharedLayerCodebook,
    apply_hadamard_block_rotation,
    bf16_to_uint16,
    decode_batch_shared_cpu,
    decode_culp2_cpu,
    fit_shared_layer_codebook,
    infer_bucket_int_exact,
    pack_batch_shared_streams,
    pack_culp2_container,
    pack_safetensors_to_culp2,
    pack_tensor_shared_culp2,
    parse_culp2_container,
    verify_culp2_archive,
)
from ultronforge.lossless.scheduler import (
    DecayingLfuLruLayerCache,
    OptimalJStarController,
    exact_verify_speculative_tokens,
    solve_concave_cache_knapsack,
)

__all__ = [
    "CULP2_ARCHIVE_MAGIC",
    "CULP2_CUDA_KERNEL_SOURCE",
    "CULP2_DIRECT_LIMIT",
    "CULP2_ESC_OFF",
    "CULP2_ESC_SYM",
    "CULP2_LUT_SIZE",
    "CULP2_MAGIC",
    "CULP2_MAX_LEN",
    "DecayingLfuLruLayerCache",
    "OptimalJStarController",
    "PackedExpertCulp2",
    "SharedLayerCodebook",
    "apply_hadamard_block_rotation",
    "benchmark_culp2_cuda_silicon",
    "bf16_to_uint16",
    "decode_batch_shared_cpu",
    "decode_culp2_cpu",
    "exact_verify_speculative_tokens",
    "fit_shared_layer_codebook",
    "get_culp2_cuda_module",
    "infer_bucket_int_exact",
    "pack_batch_shared_streams",
    "pack_culp2_container",
    "pack_safetensors_to_culp2",
    "pack_tensor_shared_culp2",
    "parse_culp2_container",
    "solve_concave_cache_knapsack",
    "verify_culp2_archive",
]
