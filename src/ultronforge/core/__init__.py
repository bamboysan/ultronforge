"""Core out-of-core tensor engine, FP8 dequantization, storage overflow manager, and estimator."""

from ultronforge.core.backend import get_runtime_capabilities
from ultronforge.core.estimator import QUANT_BITS_PER_PARAM, ResourceEstimate, estimate_recipe_resources
from ultronforge.core.storage import ResumeCheckpointState, StoragePlan, plan_storage_strategy
from ultronforge.core.streaming import (
    CheckpointStats,
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
    create_synthetic_checkpoint,
    dequantize_fp8_blockwise,
)

__all__ = [
    "CheckpointStats",
    "QUANT_BITS_PER_PARAM",
    "ResourceEstimate",
    "ResumeCheckpointState",
    "SafetensorsCheckpoint",
    "ShardedSafetensorsWriter",
    "StoragePlan",
    "create_synthetic_checkpoint",
    "dequantize_fp8_blockwise",
    "estimate_recipe_resources",
    "get_runtime_capabilities",
    "plan_storage_strategy",
]
