"""Self-Healing QLoRA & Multi-Teacher Offline Top-K Logit Distillation."""

from ultronforge.heal.distill import (
    TopKLogitCache,
    compute_distillation_loss,
    fuse_teacher_topk_distributions,
)

__all__ = [
    "TopKLogitCache",
    "compute_distillation_loss",
    "fuse_teacher_topk_distributions",
]
