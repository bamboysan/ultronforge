"""Unified Streaming Surgical Compression Engine (Depth Pruning -> Wanda/2:4 -> ASVD -> Quant Profiling)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ultronforge.compress.pruning import (
    estimate_layer_importance_from_weights,
    prune_layers_streaming,
    prune_magnitude,
    prune_semi_structured_2_4,
    prune_wanda,
    select_layers_to_drop,
)
from ultronforge.compress.quantize import profile_checkpoint_quantization
from ultronforge.compress.svd import compress_matrix_svd
from ultronforge.config import ForgeRecipe
from ultronforge.core.backend import cast_output_dtype
from ultronforge.core.streaming import (
    CheckpointStats,
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
)


@dataclass
class CompressionReport:
    input_stats: CheckpointStats
    output_stats: CheckpointStats
    dropped_layers: list[int] = field(default_factory=list)
    mean_weight_sparsity: float = 0.0
    svd_mean_energy_retained: float = 1.0
    svd_mean_rel_error: float = 0.0
    svd_effective_param_ratio: float = 1.0
    quantization_profile: dict[str, Any] = field(default_factory=dict)

    @property
    def structural_param_reduction_pct(self) -> float:
        if self.input_stats.total_params == 0:
            return 0.0
        return round((1.0 - self.output_stats.total_params / self.input_stats.total_params) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_params": self.input_stats.total_params,
            "output_params": self.output_stats.total_params,
            "input_layers": self.input_stats.num_layers,
            "output_layers": self.output_stats.num_layers,
            "structural_param_reduction_pct": self.structural_param_reduction_pct,
            "dropped_layers": self.dropped_layers,
            "mean_weight_sparsity_pct": round(self.mean_weight_sparsity * 100.0, 2),
            "svd_mean_energy_retained": round(self.svd_mean_energy_retained, 4),
            "svd_mean_rel_error": round(self.svd_mean_rel_error, 4),
            "svd_effective_param_ratio": round(self.svd_effective_param_ratio, 4),
            "quantization_profile": self.quantization_profile,
        }


class CompressionEngine:
    """Applies surgical compression stages out-of-core on any safetensors checkpoint."""

    def __init__(self, recipe: ForgeRecipe) -> None:
        self.recipe = recipe

    def run(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        activation_norms_map: Optional[dict[str, np.ndarray]] = None,
        layer_importances_override: Optional[list[float]] = None,
    ) -> CompressionReport:
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        in_stats = SafetensorsCheckpoint(in_path).stats()

        work_dir = in_path
        dropped_layers: list[int] = []
        comp = self.recipe.compress

        # Stage 1: Block-Influence Depth Pruning
        if comp.depth_pruning.enabled:
            ckpt = SafetensorsCheckpoint(work_dir)
            if layer_importances_override is not None:
                from ultronforge.compress.pruning import LayerImportance

                imps = [LayerImportance(i, val) for i, val in enumerate(layer_importances_override)]
            else:
                imps = estimate_layer_importance_from_weights(ckpt)

            dropped_layers = select_layers_to_drop(
                imps,
                drop_layers=comp.depth_pruning.drop_layers,
                drop_ratio=comp.depth_pruning.drop_ratio,
                protect_first_n=comp.depth_pruning.protect_first_n,
                protect_last_n=comp.depth_pruning.protect_last_n,
                explicit_drop_indices=comp.depth_pruning.explicit_drop_indices or None,
            )
            if dropped_layers:
                stage1_dir = out_path / "_stage_depth_pruned"
                prune_layers_streaming(
                    work_dir,
                    stage1_dir,
                    dropped_layers,
                    dtype=self.recipe.runtime.dtype,
                    max_shard_size_bytes=int(self.recipe.runtime.max_shard_size_gb * (1024**3)),
                )
                work_dir = stage1_dir

        # Stage 2 & 3: Streaming Weight Pruning (Wanda / 2:4 / Magnitude) + ASVD Low-Rank Compression
        ckpt = SafetensorsCheckpoint(work_dir)
        writer = ShardedSafetensorsWriter(
            out_path, max_shard_size_bytes=int(self.recipe.runtime.max_shard_size_gb * (1024**3))
        )

        sparsities: list[float] = []
        svd_energies: list[float] = []
        svd_errors: list[float] = []
        svd_ratios: list[float] = []
        act_map = activation_norms_map or {}

        for key, arr in ckpt.iter_tensors():
            w = arr.astype(np.float32)

            # Weight pruning on matching 2D linear projections
            if (
                comp.weight_pruning.enabled
                and w.ndim == 2
                and any(tag in key for tag in comp.weight_pruning.target_modules)
            ):
                act = act_map.get(key)
                if comp.weight_pruning.method == "wanda":
                    w, sp = prune_wanda(w, act, comp.weight_pruning.sparsity)
                elif comp.weight_pruning.method == "semi_structured_2_4":
                    w, sp = prune_semi_structured_2_4(w, act)
                else:
                    w, sp = prune_magnitude(w, comp.weight_pruning.sparsity)
                sparsities.append(sp)

            # ASVD / Truncated SVD low-rank compression on matching 2D linear projections
            if (
                comp.svd.enabled
                and w.ndim == 2
                and min(w.shape) >= 8
                and any(tag in key for tag in comp.svd.target_modules)
            ):
                act = act_map.get(key) if comp.svd.method == "asvd" else None
                res = compress_matrix_svd(
                    w,
                    rank_ratio=comp.svd.rank_ratio,
                    min_energy=comp.svd.min_energy,
                    activation_scales=act,
                )
                w = res.reconstructed
                svd_energies.append(res.energy_retained)
                svd_errors.append(res.relative_frobenius_error)
                svd_ratios.append(res.param_compression_ratio)

            writer.add_tensor(key, cast_output_dtype(w, self.recipe.runtime.dtype))

        cfg = ckpt.load_config()
        cfg["ultron_compression"] = {
            "dropped_layers": dropped_layers,
            "weight_pruning": comp.weight_pruning.method if comp.weight_pruning.enabled else None,
            "svd": comp.svd.method if comp.svd.enabled else None,
        }
        out_stats = writer.finalize(
            config=cfg,
            copy_auxiliary_from=ckpt.dir,
            manifest={
                "recipe_name": self.recipe.name,
                "dropped_layers": dropped_layers,
                "mean_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
                "svd_energy_retained": float(np.mean(svd_energies)) if svd_energies else 1.0,
            },
        )

        # Clean intermediate temp dir if created
        if work_dir != in_path and work_dir.name == "_stage_depth_pruned":
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)

        # Stage 4: Quantization sensitivity profile (INT4 simulated analysis)
        quant_prof: dict[str, Any] = {}
        if comp.quantization.enabled and comp.quantization.format != "none":
            bits = 4
            if comp.quantization.format == "gguf" and comp.quantization.gguf_quants:
                first_q = comp.quantization.gguf_quants[0].upper()
                if "2" in first_q:
                    bits = 2
                elif "3" in first_q:
                    bits = 3
            quant_prof = profile_checkpoint_quantization(
                out_path, bits=bits, group_size=comp.quantization.group_size
            )

        return CompressionReport(
            input_stats=in_stats,
            output_stats=out_stats,
            dropped_layers=dropped_layers,
            mean_weight_sparsity=float(np.mean(sparsities)) if sparsities else 0.0,
            svd_mean_energy_retained=float(np.mean(svd_energies)) if svd_energies else 1.0,
            svd_mean_rel_error=float(np.mean(svd_errors)) if svd_errors else 0.0,
            svd_effective_param_ratio=float(np.mean(svd_ratios)) if svd_ratios else 1.0,
            quantization_profile=quant_prof,
        )
