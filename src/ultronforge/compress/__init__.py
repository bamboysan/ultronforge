"""Surgical compression, lossless rotation, sensitivity & KL quality gate, MoEfication, MTP, and quantization."""

from ultronforge.compress.calibration import BALANCED_CALIBRATION_CORPUS, write_calibration_text_file
from ultronforge.compress.engine import CompressionEngine, CompressionReport
from ultronforge.compress.moefy import (
    MoEfiedFFNLayer,
    merge_redundant_moe_experts,
    moefy_checkpoint_streaming,
    moefy_ffn_weights,
)
from ultronforge.compress.mtp import build_speculative_mtp_draft_adapter, detect_mtp_tensors
from ultronforge.compress.pruning import (
    LayerImportance,
    compute_block_influence,
    estimate_layer_importance_from_weights,
    prune_layers_streaming,
    prune_magnitude,
    prune_semi_structured_2_4,
    prune_wanda,
    select_layers_to_drop,
)
from ultronforge.compress.quantize import (
    GGUF_QUANT_CATALOG,
    GPU_QUANT_CATALOG,
    build_gguf_pipeline_commands,
    get_full_quantization_catalog,
    profile_checkpoint_quantization,
    quantize_groupwise_symmetric,
)
from ultronforge.compress.rotation import (
    SmoothQuantResult,
    apply_block_hadamard,
    compute_offline_fusable_smoothquant,
    hadamard_matrix,
)
from ultronforge.compress.sensitivity import (
    MixedPrecisionPlan,
    ParityMetrics,
    build_mixed_precision_plan,
    compute_logit_parity_metrics,
    compute_tensor_sensitivity,
)
from ultronforge.compress.svd import SVDCompressionResult, compress_matrix_svd

__all__ = [
    "BALANCED_CALIBRATION_CORPUS",
    "CompressionEngine",
    "CompressionReport",
    "GGUF_QUANT_CATALOG",
    "GPU_QUANT_CATALOG",
    "LayerImportance",
    "MixedPrecisionPlan",
    "MoEfiedFFNLayer",
    "ParityMetrics",
    "SVDCompressionResult",
    "SmoothQuantResult",
    "apply_block_hadamard",
    "build_gguf_pipeline_commands",
    "build_mixed_precision_plan",
    "build_speculative_mtp_draft_adapter",
    "compress_matrix_svd",
    "compute_block_influence",
    "compute_logit_parity_metrics",
    "compute_offline_fusable_smoothquant",
    "compute_tensor_sensitivity",
    "detect_mtp_tensors",
    "estimate_layer_importance_from_weights",
    "get_full_quantization_catalog",
    "hadamard_matrix",
    "merge_redundant_moe_experts",
    "moefy_checkpoint_streaming",
    "moefy_ffn_weights",
    "profile_checkpoint_quantization",
    "prune_layers_streaming",
    "prune_magnitude",
    "prune_semi_structured_2_4",
    "prune_wanda",
    "quantize_groupwise_symmetric",
    "select_layers_to_drop",
    "write_calibration_text_file",
]
