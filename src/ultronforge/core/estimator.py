"""Hardware-agnostic resource, artifact size, and storage strategy estimator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ultronforge.config import ForgeRecipe

# Complete bit-per-parameter reference for GPU and GGUF quantization formats
QUANT_BITS_PER_PARAM: dict[str, float] = {
    # Full / High Precision
    "BF16": 16.0,
    "F16": 16.0,
    "FP16": 16.0,
    # GPU / HF Native Formats
    "FP8_E4M3": 8.2,
    "FP8_E5M2": 8.2,
    "BNB_INT8": 8.4,
    "AWQ_INT4": 4.5,
    "GPTQ_INT4": 4.5,
    "BNB_NF4": 4.4,
    "HQQ_4BIT": 4.4,
    "HQQ_3BIT": 3.4,
    "HQQ_2BIT": 2.4,
    # Complete GGUF + ULTRON-GGUF v2 Dynamic Catalog + Named UF-* Dynamic Presets
    "ULTRON_GGUF_DYNAMIC": 2.85,
    "UF-Q8_K_XL": 8.55,
    "UF-Q6_K_XL": 6.75,
    "UF-Q5_K_XL": 5.75,
    "UF-Q4_K_XL": 4.75,
    "UF-IQ4_XS": 4.35,
    "UF-Q3_K_XL": 3.75,
    "UF-Q2_K_XL": 2.85,
    "UF-IQ2_XXS": 2.25,
    "Q8_0": 8.5,
    "Q6_K": 6.56,
    "Q5_K_M": 5.69,
    "Q5_K_S": 5.54,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.58,
    "IQ4_NL": 4.50,
    "IQ4_XS": 4.25,
    "Q3_K_M": 3.91,
    "Q3_K_S": 3.50,
    "IQ3_M": 3.66,
    "IQ3_XS": 3.30,
    "Q2_K": 3.00,
    "IQ2_M": 2.70,
    "IQ2_XS": 2.31,
    "IQ2_XXS": 2.06,
    "IQ1_M": 1.75,
    "IQ1_S": 1.56,
}

# Neutral execution environment profiles (no personal device assumptions or artificial small disk caps)
HARDWARE_PROFILES: dict[str, dict[str, float | str]] = {
    "auto": {
        "label": "Auto-Detect Runtime (Local or Cloud)",
        "vram_gb": 24.0,
        "ram_gb": 64.0,
        "download_mbps": 400.0,
    },
    "local": {
        "label": "Local Workstation (Out-of-Core Streaming)",
        "vram_gb": 16.0,
        "ram_gb": 32.0,
        "download_mbps": 100.0,
    },
    "cloud_gpu": {
        "label": "Cloud GPU Notebook (Single GPU)",
        "vram_gb": 24.0,
        "ram_gb": 64.0,
        "download_mbps": 500.0,
    },
    "distributed_gpu": {
        "label": "High-Memory / Multi-GPU Node",
        "vram_gb": 80.0,
        "ram_gb": 256.0,
        "download_mbps": 1000.0,
    },
}

_LEGACY_PROFILE_MAP: dict[str, str] = {
    "colab_l4": "cloud_gpu",
    "colab_t4": "cloud_gpu",
    "colab_a100": "distributed_gpu",
    "local_cpu": "local",
    "multi_gpu": "distributed_gpu",
}


def infer_param_billions(model_id: str, explicit: float | None = None) -> float:
    """Infer parameter size in billions from a model identifier or explicit override."""
    if explicit is not None:
        return explicit
    # Match MoE patterns like `8x7B`
    m_moe = re.search(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB]", model_id)
    if m_moe:
        return float(m_moe.group(1)) * float(m_moe.group(2)) * 0.82
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])", model_id)
    if m:
        return float(m.group(1))
    m_small = re.search(r"(\d+(?:\.\d+)?)\s*[mM](?:\b|[-_])", model_id)
    if m_small:
        return max(0.05, float(m_small.group(1)) / 1000.0)
    return 8.0


@dataclass
class ResourceEstimate:
    profile: str
    profile_label: str
    num_models: int
    largest_model_b: float
    effective_output_params_b: float
    active_params_b: float
    streaming_peak_ram_gb: float
    calibration_peak_vram_gb: float
    full_artifact_gb: float
    artifact_sizes_gb: dict[str, float]
    total_output_artifacts_gb: float
    peak_workspace_gb: float
    recommended_storage_mode: str
    feasibility: str  # "READY" | "ADVISORY" | "HIGH_RESOURCE"
    notes: list[str] = field(default_factory=list)

    # Compatibility fields kept so existing callers / tests continue working seamlessly
    @property
    def merge_peak_ram_gb(self) -> float:
        return self.streaming_peak_ram_gb

    @property
    def heal_or_distill_peak_vram_gb(self) -> float:
        return self.calibration_peak_vram_gb

    @property
    def peak_disk_gb(self) -> float:
        return self.peak_workspace_gb

    @property
    def output_fp16_gb(self) -> float:
        return self.full_artifact_gb

    @property
    def output_gguf_sizes_gb(self) -> dict[str, float]:
        return {k: v for k, v in self.artifact_sizes_gb.items() if k.startswith(("ULTRON_GGUF", "Q", "IQ", "F16", "BF16"))}

    @property
    def estimated_download_minutes(self) -> float:
        prof = HARDWARE_PROFILES.get(self.profile, HARDWARE_PROFILES["auto"])
        dl_mbps = float(prof["download_mbps"])
        return round((self.largest_model_b * 2.0 * 1024.0) / max(dl_mbps, 1.0) / 60.0, 1)

    @property
    def estimated_total_minutes(self) -> float:
        return round(self.estimated_download_minutes + 2.0 + self.effective_output_params_b * 0.55, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "profile_label": self.profile_label,
            "num_models": self.num_models,
            "largest_model_b": round(self.largest_model_b, 2),
            "effective_output_params_b": round(self.effective_output_params_b, 2),
            "active_params_b": round(self.active_params_b, 2),
            "streaming_peak_ram_gb": round(self.streaming_peak_ram_gb, 2),
            "calibration_peak_vram_gb": round(self.calibration_peak_vram_gb, 2),
            "full_artifact_gb": round(self.full_artifact_gb, 2),
            "artifact_sizes_gb": {k: round(v, 2) for k, v in self.artifact_sizes_gb.items()},
            "total_output_artifacts_gb": round(self.total_output_artifacts_gb, 2),
            "peak_workspace_gb": round(self.peak_workspace_gb, 2),
            "recommended_storage_mode": self.recommended_storage_mode,
            "feasibility": self.feasibility,
            "notes": self.notes,
        }


def estimate_recipe_resources(recipe: ForgeRecipe) -> ResourceEstimate:
    """Compute hardware-agnostic memory, VRAM, storage, and complete artifact-matrix sizes."""
    norm_prof = _LEGACY_PROFILE_MAP.get(recipe.runtime.profile, recipe.runtime.profile)
    prof = HARDWARE_PROFILES.get(norm_prof, HARDWARE_PROFILES["auto"])

    sizes_b = [infer_param_billions(m.id, m.param_billions) for m in recipe.models]
    largest_b = max(sizes_b) if sizes_b else 8.0
    total_input_b = sum(sizes_b) if sizes_b else largest_b

    out_b = largest_b
    active_b = out_b
    notes: list[str] = []

    # Architectural transform effects
    arch_t = recipe.architecture_transform
    if arch_t.mode == "moefication":
        # Total FFN params remain same (partitioned into E experts), active FFN shrinks by K/E!
        active_ratio = 0.34 + 0.66 * (arch_t.moefy_active_experts / max(arch_t.moefy_num_experts, 1))
        active_b = out_b * active_ratio
        notes.append(
            f"Dense->MoE MoEfication ({arch_t.moefy_num_experts} experts, top-{arch_t.moefy_active_experts}): "
            f"active params reduced to ~{active_b:.2f}B/token. Enable Parity Recovery for optimal routing accuracy."
        )
    elif arch_t.mode == "moe_expert_compress":
        out_b *= 0.34 + 0.66 * arch_t.moe_target_keep_ratio
        notes.append(f"MoE Expert Compression targeting {int(arch_t.moe_target_keep_ratio*100)}% expert retention.")

    if arch_t.mtp_mode == "attach_draft":
        draft_overhead_b = max(0.08, out_b * 0.03 * arch_t.mtp_num_heads)
        notes.append(
            f"External Speculative MTP Draft Heads ({arch_t.mtp_num_heads} heads, +{draft_overhead_b:.2f}B separate adapter): "
            "base model weights remain 100% unmodified for lossless speculative acceleration."
        )

    # Structural compression effects (guarded by KL Quality Gate)
    if recipe.compress.depth_pruning.enabled:
        if recipe.compress.depth_pruning.drop_ratio > 0:
            out_b *= 1.0 - recipe.compress.depth_pruning.drop_ratio
        elif recipe.compress.depth_pruning.drop_layers > 0:
            approx_layers = 28 if largest_b <= 4 else (32 if largest_b <= 10 else (48 if largest_b <= 20 else 64))
            out_b *= 1.0 - min(0.5, recipe.compress.depth_pruning.drop_layers / approx_layers)
        active_b = min(active_b, out_b)

    if recipe.compress.svd.enabled:
        svd_savings = (1.0 - recipe.compress.svd.rank_ratio) * 0.50
        out_b *= max(0.40, 1.0 - svd_savings)
        active_b = min(active_b, out_b)

    # Streaming RAM (always O(single layer/tensor) when out-of-core enabled)
    if recipe.runtime.streaming_out_of_core:
        per_layer_gb = min(2.4, 0.045 * largest_b + 0.25)
        streaming_ram = 2.0 + per_layer_gb * max(2, len(recipe.models))
    else:
        streaming_ram = total_input_b * 2.1 + 2.0

    # Calibration / Parity Recovery VRAM (Sequential block-by-block drastically lowers peak VRAM!)
    if recipe.compress.calibration_mode == "sequential_block":
        # Only 1 transformer block + activations resident on GPU at any time -> scales to 70B-600B+!
        block_vram = min(4.5, 0.09 * out_b + 1.2)
        calib_vram = block_vram + 2.0
        notes.append("Sequential block-by-block GPU calibration active: scales cleanly to very large checkpoints without OOM.")
    else:
        calib_vram = out_b * 0.72 + 3.0 if out_b > 12 else out_b * 2.1 + 2.0

    if recipe.compress.parity_recovery.enabled or recipe.heal_distill.self_healing_enabled:
        qlora_vram = out_b * 0.70 + 3.0
        calib_vram = max(calib_vram, qlora_vram)
        notes.append("Original-as-Teacher KL Self-Distillation Parity Recovery enabled (4-bit QLoRA + BF16 adapters).")

    # Artifact Size Matrix (Full Compressed + GPU Quants + GGUF Matrix)
    qcfg = recipe.compress.quantization
    full_gb = (out_b * 16.0) / 8.0
    artifact_sizes: dict[str, float] = {}
    if qcfg.export_full_safetensors:
        artifact_sizes[f"FULL_{qcfg.full_dtype.upper()}"] = full_gb

    if qcfg.enabled and qcfg.format != "none":
        for gq in qcfg.gpu_quants:
            key = gq.upper()
            bpp = QUANT_BITS_PER_PARAM.get(key, 4.5)
            artifact_sizes[key] = (out_b * bpp) / 8.0 + 0.15
        for gg in qcfg.gguf_quants:
            key = gg.upper()
            from ultronforge.compress.gguf_knapsack import resolve_tier_target_gb, resolve_uf_preset

            uf_preset = resolve_uf_preset(key)
            if uf_preset is not None and qcfg.target_size_gb is None and qcfg.target_bpw is None:
                artifact_sizes[key] = (out_b * float(uf_preset.target_bpw)) / 8.0 + 0.12
                notes.append(
                    f"UltronForge Dynamic Preset '{uf_preset.id}' (~{uf_preset.target_bpw:.2f} bpw, "
                    "auto-scaled to model size with per-role KL-Knapsack protection)."
                )
                continue

            tier_target_gb, tier_target_bpw = resolve_tier_target_gb(
                recipe.compress.tier,
                out_b,
                explicit_target_gb=qcfg.target_size_gb,
                explicit_target_bpw=qcfg.target_bpw,
            )
            if (key == "ULTRON_GGUF_DYNAMIC" or uf_preset is not None) and tier_target_gb is not None:
                artifact_sizes[key] = float(tier_target_gb)
                tier_tag = f" (tier={recipe.compress.tier})" if qcfg.target_size_gb is None else ""
                notes.append(
                    f"ULTRON-GGUF v2 Dynamic Knapsack targeting {tier_target_gb:.2f} GB{tier_tag} "
                    "(Offline-Fusable Orthogonal Rotation + KL-Knapsack + Native Ollama GGUF)."
                )
            else:
                if (key == "ULTRON_GGUF_DYNAMIC" or uf_preset is not None) and qcfg.target_bpw is not None:
                    bpp = float(qcfg.target_bpw)
                elif key == "ULTRON_GGUF_DYNAMIC" and recipe.compress.tier == "ultra_fidelity" and tier_target_bpw is not None:
                    bpp = float(tier_target_bpw)
                else:
                    bpp = QUANT_BITS_PER_PARAM.get(key, 4.85)
                # Mixed-precision protection adds ~4-6% overhead on fixed presets (already accounted for in dynamic formats)
                mix_overhead = 1.05 if (recipe.compress.sensitivity_mixed_precision and bpp < 6.0 and key != "ULTRON_GGUF_DYNAMIC" and uf_preset is None) else 1.0
                artifact_sizes[key] = (out_b * bpp * mix_overhead) / 8.0 + 0.12

    total_out_gb = sum(artifact_sizes.values())
    # Peak workspace depends on storage mode (shard-by-shard avoids holding full source copy!)
    raw_source_gb = total_input_b * 2.0
    if recipe.storage.mode == "streaming_shard_by_shard":
        peak_workspace = min(raw_source_gb, 12.0) + total_out_gb + 4.0
        rec_storage = "streaming_shard_by_shard"
    else:
        inter_gguf = full_gb if qcfg.gguf_quants and qcfg.gguf_intermediate_type != "q8_0" else (full_gb * 0.55 if qcfg.gguf_quants else 0.0)
        peak_workspace = raw_source_gb + total_out_gb + (inter_gguf if not recipe.storage.cleanup_intermediates else min(inter_gguf, full_gb))
        rec_storage = (
            "streaming_shard_by_shard"
            if raw_source_gb >= 120.0
            else ("external_mount_spillover" if peak_workspace >= 150.0 and recipe.storage.mode == "auto" else recipe.storage.mode)
        )

    if recipe.compress.rotation_mode == "offline_fusable":
        notes.append("Offline-fusable outlier smoothing active: 100% drop-in compatible with llama.cpp, vLLM, and transformers.")
    elif recipe.compress.rotation_mode == "online_quarot_experimental":
        notes.append("Experimental online QuaRot rotation selected: requires Hadamard-aware runtime kernels.")

    if recipe.publish.push_to_hub:
        notes.append("Direct Hugging Face Hub `upload_folder` publishing configured for reliable large-artifact releases.")

    feasibility = "READY"
    if calib_vram > float(prof["vram_gb"]) * 1.15 and norm_prof != "auto":
        feasibility = "ADVISORY"
        notes.append(
            f"Estimated peak GPU memory ({calib_vram:.1f} GB) exceeds baseline single-GPU class; "
            "enable `calibration_mode: sequential_block` or distributed GPU runtime."
        )

    return ResourceEstimate(
        profile=norm_prof,
        profile_label=str(prof["label"]),
        num_models=len(recipe.models),
        largest_model_b=largest_b,
        effective_output_params_b=out_b,
        active_params_b=active_b,
        streaming_peak_ram_gb=streaming_ram,
        calibration_peak_vram_gb=calib_vram,
        full_artifact_gb=full_gb,
        artifact_sizes_gb=artifact_sizes,
        total_output_artifacts_gb=total_out_gb,
        peak_workspace_gb=peak_workspace,
        recommended_storage_mode=rec_storage,
        feasibility=feasibility,
        notes=notes,
    )
