"""Out-of-core streaming MergeEngine supporting tensor-by-tensor fusion, Passthrough, and FrankenMoE upcycling."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ultronforge.config import ForgeRecipe
from ultronforge.core.backend import cast_output_dtype
from ultronforge.core.streaming import (
    CheckpointStats,
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
)
from ultronforge.merge.algorithms import (
    build_moe_router_weights,
    merge_dare_ties,
    merge_della,
    merge_linear,
    merge_slerp,
    merge_task_arithmetic,
    merge_ties,
)

LAYER_KEY_RE = re.compile(r"^(.*\.layers\.)(\d+)(\..*)$")


@dataclass
class MergeReport:
    method: str
    output_dir: str
    num_tensors_merged: int
    mean_sign_agreement: float
    mean_delta_l2_norm: float
    peak_single_tensor_mb: float
    output_stats: CheckpointStats
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "output_dir": self.output_dir,
            "num_tensors_merged": self.num_tensors_merged,
            "mean_sign_agreement": round(self.mean_sign_agreement, 4),
            "mean_delta_l2_norm": round(self.mean_delta_l2_norm, 4),
            "peak_single_tensor_mb": round(self.peak_single_tensor_mb, 3),
            "output_params": self.output_stats.total_params,
            "output_mb": self.output_stats.total_mb,
            "output_layers": self.output_stats.num_layers,
            "extra": self.extra,
        }


class MergeEngine:
    """Streams safetensors checkpoints tensor-by-tensor to forge merged models with tiny RAM usage."""

    def __init__(self, recipe: ForgeRecipe) -> None:
        self.recipe = recipe

    def run(
        self,
        checkpoint_paths: dict[str, str | Path],
        output_dir: str | Path,
        per_layer_weights: Optional[dict[int, list[float]]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> MergeReport:
        """Execute the configured merge strategy across local/downloaded safetensors checkpoints."""
        method = self.recipe.merge.method
        out_path = Path(output_dir)

        if method == "passthrough":
            return self._run_passthrough(checkpoint_paths, out_path, progress_cb)
        if method == "frankenmoe":
            return self._run_frankenmoe(checkpoint_paths, out_path, progress_cb)
        return self._run_tensor_fusion(checkpoint_paths, out_path, per_layer_weights, progress_cb)

    def _run_tensor_fusion(
        self,
        checkpoint_paths: dict[str, str | Path],
        output_dir: Path,
        per_layer_weights: Optional[dict[int, list[float]]],
        progress_cb: Optional[Callable[[int, int, str], None]],
    ) -> MergeReport:
        method = self.recipe.merge.method
        if method == "evolutionary":
            method = "della"

        base_spec = self.recipe.get_base_model()
        assert base_spec is not None
        base_ckpt = SafetensorsCheckpoint(checkpoint_paths[base_spec.id])

        # For linear/slerp, all models participate symmetrically; for delta methods, donors relative to base
        if method in ("linear", "slerp"):
            participating = self.recipe.models
        else:
            donors = self.recipe.get_donors()
            participating = donors if donors else self.recipe.models

        ckpts = [SafetensorsCheckpoint(checkpoint_paths[m.id]) for m in participating]
        default_weights = [m.weight for m in participating]
        densities = [m.density if m.density is not None else self.recipe.merge.density for m in participating]

        keys = base_ckpt.keys()
        max_shard_bytes = int(self.recipe.runtime.max_shard_size_gb * (1024**3))
        writer = ShardedSafetensorsWriter(output_dir, max_shard_size_bytes=max_shard_bytes)

        agreements: list[float] = []
        delta_norms: list[float] = []
        peak_tensor_bytes = 0

        for idx, key in enumerate(keys):
            base_tensor = base_ckpt.get_tensor(key)
            peak_tensor_bytes = max(peak_tensor_bytes, int(base_tensor.nbytes))

            # Optional per-layer weight override (used by Evolutionary optimizer!)
            active_weights = default_weights
            layer_match = LAYER_KEY_RE.match(key)
            if per_layer_weights is not None and layer_match is not None:
                l_idx = int(layer_match.group(2))
                if l_idx in per_layer_weights and len(per_layer_weights[l_idx]) == len(ckpts):
                    active_weights = per_layer_weights[l_idx]

            # Deterministic per-tensor seed so DARE/DELLA are 100% reproducible
            key_hash = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16)
            tensor_seed = (self.recipe.merge.seed + key_hash) & 0x7FFFFFFF

            donor_tensors: list[np.ndarray] = []
            valid_weights: list[float] = []
            valid_densities: list[float] = []
            for ckpt, w, dens in zip(ckpts, active_weights, densities):
                if ckpt.has_key(key):
                    t = ckpt.get_tensor(key)
                    if t.shape == base_tensor.shape:
                        donor_tensors.append(t)
                        valid_weights.append(w)
                        valid_densities.append(dens)

            if not donor_tensors:
                merged = base_tensor.astype(np.float32)
            elif method == "linear":
                merged, diag = merge_linear(donor_tensors, valid_weights, normalize=self.recipe.merge.normalize)
                agreements.append(diag.sign_agreement_rate)
                delta_norms.append(diag.delta_l2_norm)
            elif method == "slerp":
                if len(donor_tensors) >= 2:
                    t_val = (
                        valid_weights[1] / max(valid_weights[0] + valid_weights[1], 1e-8)
                        if per_layer_weights is not None
                        else self.recipe.merge.t
                    )
                    merged, diag = merge_slerp(donor_tensors[0], donor_tensors[1], t=t_val)
                    agreements.append(diag.sign_agreement_rate)
                    delta_norms.append(diag.delta_l2_norm)
                else:
                    merged = donor_tensors[0].astype(np.float32)
            elif method == "task_arithmetic":
                merged, diag = merge_task_arithmetic(
                    base_tensor, donor_tensors, valid_weights, lambda_scale=self.recipe.merge.lambda_scale
                )
                agreements.append(diag.sign_agreement_rate)
                delta_norms.append(diag.delta_l2_norm)
            elif method == "ties":
                merged, diag = merge_ties(
                    base_tensor,
                    donor_tensors,
                    valid_weights,
                    valid_densities,
                    lambda_scale=self.recipe.merge.lambda_scale,
                    normalize=self.recipe.merge.normalize,
                )
                agreements.append(diag.sign_agreement_rate)
                delta_norms.append(diag.delta_l2_norm)
            elif method == "dare_ties":
                merged, diag = merge_dare_ties(
                    base_tensor,
                    donor_tensors,
                    valid_weights,
                    drop_rate=self.recipe.merge.drop_rate,
                    density=self.recipe.merge.density,
                    lambda_scale=self.recipe.merge.lambda_scale,
                    normalize=self.recipe.merge.normalize,
                    seed=tensor_seed,
                )
                agreements.append(diag.sign_agreement_rate)
                delta_norms.append(diag.delta_l2_norm)
            elif method == "della":
                merged, diag = merge_della(
                    base_tensor,
                    donor_tensors,
                    valid_weights,
                    drop_rate=self.recipe.merge.drop_rate,
                    epsilon=self.recipe.merge.epsilon,
                    lambda_scale=self.recipe.merge.lambda_scale,
                    normalize=self.recipe.merge.normalize,
                    seed=tensor_seed,
                )
                agreements.append(diag.sign_agreement_rate)
                delta_norms.append(diag.delta_l2_norm)
            else:
                raise ValueError(f"Unsupported merge method: {method}")

            out_arr = cast_output_dtype(merged, self.recipe.runtime.dtype)
            writer.add_tensor(key, out_arr)

            if progress_cb is not None:
                progress_cb(idx + 1, len(keys), key)

        cfg = base_ckpt.load_config()
        manifest = {
            "recipe_name": self.recipe.name,
            "merge_method": method,
            "source_models": [m.model_dump() for m in self.recipe.models],
            "mean_sign_agreement": float(np.mean(agreements)) if agreements else 1.0,
            "mean_delta_l2_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
        }
        stats = writer.finalize(config=cfg, copy_auxiliary_from=base_ckpt.dir, manifest=manifest)
        return MergeReport(
            method=method,
            output_dir=str(output_dir),
            num_tensors_merged=len(keys),
            mean_sign_agreement=float(np.mean(agreements)) if agreements else 1.0,
            mean_delta_l2_norm=float(np.mean(delta_norms)) if delta_norms else 0.0,
            peak_single_tensor_mb=peak_tensor_bytes / (1024**2),
            output_stats=stats,
        )

    def _run_passthrough(
        self,
        checkpoint_paths: dict[str, str | Path],
        output_dir: Path,
        progress_cb: Optional[Callable[[int, int, str], None]],
    ) -> MergeReport:
        """Frankenmerge layer slicing: stack selected layer intervals from multiple models."""
        base_spec = self.recipe.get_base_model()
        assert base_spec is not None
        base_ckpt = SafetensorsCheckpoint(checkpoint_paths[base_spec.id])
        slices = self.recipe.merge.layer_slices
        if not slices:
            # Auto-build balanced interleaved slices from models
            n_layers = base_ckpt.infer_num_layers()
            mid = max(1, n_layers // 2)
            from ultronforge.config import LayerSliceSpec

            slices = [LayerSliceSpec(model_id=self.recipe.models[0].id, start_layer=0, end_layer=mid)]
            second_id = self.recipe.models[-1].id
            slices.append(LayerSliceSpec(model_id=second_id, start_layer=mid, end_layer=n_layers))

        ckpts = {mid: SafetensorsCheckpoint(p) for mid, p in checkpoint_paths.items()}
        writer = ShardedSafetensorsWriter(
            output_dir, max_shard_size_bytes=int(self.recipe.runtime.max_shard_size_gb * (1024**3))
        )

        # Copy non-layer tensors (embeddings, final norm, lm_head) from base
        total_written = 0
        peak_bytes = 0
        for key in base_ckpt.keys():
            if LAYER_KEY_RE.match(key) is None:
                arr = base_ckpt.get_tensor(key)
                peak_bytes = max(peak_bytes, int(arr.nbytes))
                writer.add_tensor(key, cast_output_dtype(arr.astype(np.float32), self.recipe.runtime.dtype))
                total_written += 1

        new_layer_idx = 0
        for sl in slices:
            src = ckpts[sl.model_id]
            for src_layer in range(sl.start_layer, sl.end_layer):
                for key in src.keys():
                    m = LAYER_KEY_RE.match(key)
                    if m is not None and int(m.group(2)) == src_layer:
                        new_key = f"{m.group(1)}{new_layer_idx}{m.group(3)}"
                        arr = src.get_tensor(key).astype(np.float32) * np.float32(sl.scale)
                        peak_bytes = max(peak_bytes, int(arr.nbytes))
                        writer.add_tensor(new_key, cast_output_dtype(arr, self.recipe.runtime.dtype))
                        total_written += 1
                new_layer_idx += 1
                if progress_cb is not None:
                    progress_cb(new_layer_idx, max(1, new_layer_idx), f"layer.{new_layer_idx - 1}")

        cfg = base_ckpt.load_config()
        cfg["num_hidden_layers"] = new_layer_idx
        stats = writer.finalize(
            config=cfg,
            copy_auxiliary_from=base_ckpt.dir,
            manifest={
                "recipe_name": self.recipe.name,
                "merge_method": "passthrough",
                "output_layers": new_layer_idx,
            },
        )
        return MergeReport(
            method="passthrough",
            output_dir=str(output_dir),
            num_tensors_merged=total_written,
            mean_sign_agreement=1.0,
            mean_delta_l2_norm=0.0,
            peak_single_tensor_mb=peak_bytes / (1024**2),
            output_stats=stats,
            extra={"output_layers": new_layer_idx},
        )

    def _run_frankenmoe(
        self,
        checkpoint_paths: dict[str, str | Path],
        output_dir: Path,
        progress_cb: Optional[Callable[[int, int, str], None]],
    ) -> MergeReport:
        """Sparse Upcycling (FrankenMoE): turn N dense specialist models into a Sparse Mixture-of-Experts."""
        expert_specs = self.recipe.models
        expert_ckpts = [SafetensorsCheckpoint(checkpoint_paths[m.id]) for m in expert_specs]
        base_ckpt = expert_ckpts[0]
        num_experts = len(expert_ckpts)
        cfg = base_ckpt.load_config()
        hidden_size = int(cfg.get("hidden_size", 64))
        num_layers = base_ckpt.infer_num_layers()
        weights = [m.weight for m in expert_specs]

        writer = ShardedSafetensorsWriter(
            output_dir, max_shard_size_bytes=int(self.recipe.runtime.max_shard_size_gb * (1024**3))
        )

        mlp_pattern = re.compile(r"^(.*\.layers\.)(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$")
        keys = base_ckpt.keys()
        written = 0
        peak_bytes = 0
        routed_layers: set[int] = set()

        for idx, key in enumerate(keys):
            m = mlp_pattern.match(key)
            if m is not None:
                prefix, layer_str, proj, param = m.group(1), m.group(2), m.group(3), m.group(4)
                layer_idx = int(layer_str)
                for e_idx, e_ckpt in enumerate(expert_ckpts):
                    arr = e_ckpt.get_tensor(key).astype(np.float32)
                    peak_bytes = max(peak_bytes, int(arr.nbytes))
                    moe_key = f"{prefix}{layer_str}.mlp.experts.{e_idx}.{proj}.{param}"
                    writer.add_tensor(moe_key, cast_output_dtype(arr, self.recipe.runtime.dtype))
                    written += 1

                if layer_idx not in routed_layers:
                    routed_layers.add(layer_idx)
                    router = build_moe_router_weights(
                        num_experts=num_experts,
                        hidden_size=hidden_size,
                        seed=self.recipe.merge.seed + layer_idx,
                    )
                    writer.add_tensor(
                        f"{prefix}{layer_str}.mlp.gate.weight",
                        cast_output_dtype(router, self.recipe.runtime.dtype),
                    )
                    written += 1
            else:
                # Shared backbone (embeddings, attention, norms, lm_head): weighted merge
                tensors = [ck.get_tensor(key) for ck in expert_ckpts if ck.has_key(key)]
                merged, _ = merge_linear(tensors, weights[: len(tensors)], normalize=True)
                peak_bytes = max(peak_bytes, int(merged.nbytes))
                writer.add_tensor(key, cast_output_dtype(merged, self.recipe.runtime.dtype))
                written += 1

            if progress_cb is not None:
                progress_cb(idx + 1, len(keys), key)

        cfg["num_local_experts"] = num_experts
        cfg["num_experts"] = num_experts
        cfg["num_experts_per_tok"] = min(self.recipe.merge.moe_num_experts_per_tok, num_experts)
        cfg["ultron_moe_upcycled"] = True

        stats = writer.finalize(
            config=cfg,
            copy_auxiliary_from=base_ckpt.dir,
            manifest={
                "recipe_name": self.recipe.name,
                "merge_method": "frankenmoe",
                "num_experts": num_experts,
                "num_experts_per_tok": cfg["num_experts_per_tok"],
                "experts": [m.id for m in expert_specs],
                "num_layers": num_layers,
            },
        )
        return MergeReport(
            method="frankenmoe",
            output_dir=str(output_dir),
            num_tensors_merged=written,
            mean_sign_agreement=1.0,
            mean_delta_l2_norm=0.0,
            peak_single_tensor_mb=peak_bytes / (1024**2),
            output_stats=stats,
            extra={
                "num_experts": num_experts,
                "num_experts_per_tok": cfg["num_experts_per_tok"],
                "active_param_ratio": round(0.34 + 0.66 * (cfg["num_experts_per_tok"] / num_experts), 3),
            },
        )
