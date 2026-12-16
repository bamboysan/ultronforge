"""UltronForge v4.0 Flagship Compression Engines: HYPERION-GGUF (Fases 1–5) & ULTRON-X v5.3."""

from ultronforge.compress.calibration import BALANCED_CALIBRATION_CORPUS, write_calibration_text_file
from ultronforge.compress.gguf_brecq import (
    quantize_coupled_attention_ggml,
    quantize_coupled_swiglu_ggml,
    refine_gguf_inplace_from_checkpoint,
)
from ultronforge.compress.gguf_gauge import (
    apply_agd_checkpoint_streaming,
    apply_intra_attention_rotation_state_dict,
    apply_swiglu_gauge_state_dict,
)
from ultronforge.compress.gguf_jsd import (
    distill_gguf_continuous_jsd,
    distill_gguf_file_inplace,
    topk_tail_jsd_loss,
)
from ultronforge.compress.gguf_knapsack import (
    KnapsackMixedPrecisionPlan,
    TensorSensitivityItem,
    profile_checkpoint_for_knapsack,
    profile_empirical_kl_distortions,
    solve_knapsack_mixed_precision,
)
from ultronforge.compress.gguf_next import (
    deltamoe_svq_factored_gemv,
    pack_deltamoe_svq_tensor,
    pack_qtip_2b_blocks,
    unpack_deltamoe_svq_tensor,
    unpack_qtip_2b_blocks,
)
from ultronforge.compress.gguf_obc import (
    dcd_refine_ggml_blocks,
    distill_ggml_scales_zero_overhead,
    inspect_gguf_tensors,
    pack_ggml_tensor,
    patch_gguf_tensors_inplace,
    quantize_obc_ggml,
    scale_ggml_superblock_headers_inplace,
    unpack_ggml_tensor,
)
from ultronforge.compress.gguf_reap import (
    compact_moe_checkpoint_streaming,
    prune_moe_layer_reap_omp,
    solve_joint_reap_knapsack_budget,
)
from ultronforge.compress.gguf_rotation import (
    check_rotation_compatibility,
    fuse_orthogonal_rotation_state_dict,
    rotate_checkpoint_streaming,
)
from ultronforge.compress.gguf_stream_writer import (
    DirectGGUFStreamingWriter,
    build_gguf_metadata_from_hf,
    compile_checkpoint_direct_gguf_v3,
)
from ultronforge.compress.quantize import (
    GGUF_QUANT_CATALOG,
    GPU_QUANT_CATALOG,
    build_gguf_pipeline_commands,
    generate_ollama_modelfile,
    get_full_quantization_catalog,
    profile_checkpoint_quantization,
    quantize_groupwise_symmetric,
)
from ultronforge.compress.svq import (
    dequantize_svq_pt,
    get_universal_svq_codebook,
    quantize_svq_pt,
)

__all__ = [
    "BALANCED_CALIBRATION_CORPUS",
    "DirectGGUFStreamingWriter",
    "GGUF_QUANT_CATALOG",
    "GPU_QUANT_CATALOG",
    "KnapsackMixedPrecisionPlan",
    "TensorSensitivityItem",
    "apply_agd_checkpoint_streaming",
    "apply_intra_attention_rotation_state_dict",
    "apply_swiglu_gauge_state_dict",
    "build_gguf_metadata_from_hf",
    "build_gguf_pipeline_commands",
    "check_rotation_compatibility",
    "compact_moe_checkpoint_streaming",
    "compile_checkpoint_direct_gguf_v3",
    "dcd_refine_ggml_blocks",
    "deltamoe_svq_factored_gemv",
    "dequantize_svq_pt",
    "distill_ggml_scales_zero_overhead",
    "distill_gguf_continuous_jsd",
    "distill_gguf_file_inplace",
    "fuse_orthogonal_rotation_state_dict",
    "generate_ollama_modelfile",
    "get_full_quantization_catalog",
    "get_universal_svq_codebook",
    "inspect_gguf_tensors",
    "pack_deltamoe_svq_tensor",
    "pack_ggml_tensor",
    "pack_qtip_2b_blocks",
    "patch_gguf_tensors_inplace",
    "profile_checkpoint_for_knapsack",
    "profile_checkpoint_quantization",
    "profile_empirical_kl_distortions",
    "prune_moe_layer_reap_omp",
    "quantize_coupled_attention_ggml",
    "quantize_coupled_swiglu_ggml",
    "quantize_groupwise_symmetric",
    "quantize_obc_ggml",
    "quantize_svq_pt",
    "refine_gguf_inplace_from_checkpoint",
    "rotate_checkpoint_streaming",
    "scale_ggml_superblock_headers_inplace",
    "solve_joint_reap_knapsack_budget",
    "solve_knapsack_mixed_precision",
    "topk_tail_jsd_loss",
    "unpack_deltamoe_svq_tensor",
    "unpack_ggml_tensor",
    "unpack_qtip_2b_blocks",
    "write_calibration_text_file",
]
