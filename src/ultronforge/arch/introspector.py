"""Future-proof Universal LLM Architecture Introspector.

Dynamically inspects Hugging Face `config.json` and `model.safetensors.index.json` (or local checkpoints)
without downloading weights, supporting Dense, Sparse MoE, MLA, native MTP heads, FP8 pre-quantized
checkpoints, nested VLM text backbones, and arbitrary new/future architectures.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

from ultronforge.arch.resolver import ResolvedModelSource, resolve_model_input

# Families known to have mature convert_hf_to_gguf.py coverage in llama.cpp.
# Unknown future model_type values trigger a non-blocking pre-flight advisory (GPU formats always work!).
MATURE_GGUF_MODEL_TYPES: set[str] = {
    "llama",
    "llama4",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "qwen4",
    "qwen4_moe",
    "qwen4_moe_text",
    "mistral",
    "mixtral",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "deepseek_v2",
    "deepseek_v3",
    "phi3",
    "phi4",
    "internlm2",
    "cohere",
    "cohere2",
    "starcoder2",
    "gpt_neox",
    "falcon",
    "olmo2",
    "granite",
}


@dataclass
class ArchitectureProfile:
    repo_or_path: str
    source_kind: str
    model_type: str
    architecture_class: str
    is_moe: bool
    num_experts: int
    num_active_experts: int
    attention_type: str  # "MHA" | "GQA" | "MLA"
    has_native_mtp: bool
    mtp_num_layers: int
    layer_prefix: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    source_dtype: str
    is_prequantized_fp8: bool
    prequant_method: Optional[str]
    estimated_params_b: float
    source_disk_gb: float
    num_shards: int
    is_multimodal_vlm: bool
    requires_trust_remote_code: bool
    gguf_compatibility: str  # "supported" | "verify_preflight"
    protected_tensor_patterns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_or_path": self.repo_or_path,
            "source_kind": self.source_kind,
            "model_type": self.model_type,
            "architecture_class": self.architecture_class,
            "is_moe": self.is_moe,
            "num_experts": self.num_experts,
            "num_active_experts": self.num_active_experts,
            "attention_type": self.attention_type,
            "has_native_mtp": self.has_native_mtp,
            "mtp_num_layers": self.mtp_num_layers,
            "layer_prefix": self.layer_prefix,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "source_dtype": self.source_dtype,
            "is_prequantized_fp8": self.is_prequantized_fp8,
            "prequant_method": self.prequant_method,
            "estimated_params_b": round(self.estimated_params_b, 3),
            "source_disk_gb": round(self.source_disk_gb, 2),
            "num_shards": self.num_shards,
            "is_multimodal_vlm": self.is_multimodal_vlm,
            "requires_trust_remote_code": self.requires_trust_remote_code,
            "gguf_compatibility": self.gguf_compatibility,
            "protected_tensor_patterns": self.protected_tensor_patterns,
            "warnings": self.warnings,
        }


def _infer_params_from_name(name: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])", name)
    if m:
        return float(m.group(1))
    m2 = re.search(r"(\d+(?:\.\d+)?)\s*[mM](?:\b|[-_])", name)
    if m2:
        return max(0.05, float(m2.group(1)) / 1000.0)
    return None


def _estimate_params_from_config(cfg: dict[str, Any], is_moe: bool, num_experts: int) -> float:
    h = int(cfg.get("hidden_size", 4096))
    l = int(cfg.get("num_hidden_layers", 32))
    v = int(cfg.get("vocab_size", 128000))
    inter = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or (h * 4))
    n_heads = int(cfg.get("num_attention_heads", 32))
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", max(1, h // max(n_heads, 1))))

    embed_params = v * h * (1 if cfg.get("tie_word_embeddings", False) else 2)
    attn_per_layer = (h * n_heads * head_dim) * 2 + (h * n_kv * head_dim) * 2
    mlp_per_expert = 3 * h * inter  # SwiGLU gate/up/down
    shared_experts = int(cfg.get("n_shared_experts", 0))
    mlp_per_layer = mlp_per_expert * (max(1, num_experts) + shared_experts) if is_moe else mlp_per_expert
    total = embed_params + l * (attn_per_layer + mlp_per_layer)
    return max(0.05, total / 1e9)


def analyze_config_and_index(
    repo_or_path: str,
    source_kind: str,
    raw_config: dict[str, Any],
    weight_index: Optional[dict[str, Any]] = None,
) -> ArchitectureProfile:
    """Pure parser turning raw HF `config.json` + optional `model.safetensors.index.json` into an ArchitectureProfile."""
    warnings: list[str] = []
    is_vlm = "text_config" in raw_config or "vision_config" in raw_config
    cfg = raw_config.get("text_config", raw_config) if isinstance(raw_config.get("text_config"), dict) else raw_config

    model_type = str(cfg.get("model_type") or raw_config.get("model_type") or "custom_transformer").lower()
    archs = raw_config.get("architectures") or cfg.get("architectures") or ["AutoModelForCausalLM"]
    arch_class = str(archs[0]) if isinstance(archs, list) and archs else str(archs)

    weight_map: dict[str, str] = (weight_index or {}).get("weight_map", {})
    keys = list(weight_map.keys())
    shards = sorted(set(weight_map.values())) if weight_map else []
    total_size_bytes = int(((weight_index or {}).get("metadata") or {}).get("total_size", 0))

    # Detect layer prefix dynamically from weight map or VLM nesting
    layer_prefix = "language_model.model.layers" if is_vlm else "model.layers"
    for k in keys:
        m_pref = re.match(r"^((?:[A-Za-z0-9_]+\.)*?(?:layers|h))\.\d+\.", k)
        if m_pref:
            layer_prefix = m_pref.group(1)
            break

    # Detect MoE dynamically (config fields OR weight keys containing `.experts.`)
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or cfg.get("moe_num_experts")
        or 0
    )
    if num_experts == 0 and any(".experts." in k for k in keys):
        exp_indices = [
            int(m.group(1))
            for k in keys
            if (m := re.search(r"\.experts\.(\d+)\.", k)) is not None
        ]
        if exp_indices:
            num_experts = max(exp_indices) + 1
    is_moe = num_experts > 1
    num_active = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or (2 if is_moe else 1))

    # Detect Attention type (Hybrid Linear+Full vs MLA vs GQA vs MHA)
    n_heads = int(cfg.get("num_attention_heads", 32))
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    layer_types = cfg.get("layer_types") or []
    if isinstance(layer_types, list) and any("linear_attention" in str(lt) for lt in layer_types):
        attn_type = "Hybrid (Linear + Full GQA)" if n_kv < n_heads else "Hybrid (Linear + Full)"
    elif cfg.get("kv_lora_rank") or cfg.get("q_lora_rank") or any("kv_a_proj" in k for k in keys):
        attn_type = "MLA"
    elif n_kv < n_heads:
        attn_type = "GQA"
    else:
        attn_type = "MHA"

    # Detect Native MTP (Multi-Token Prediction) modules (scalar key OR nested `mtp` dict)
    mtp_dict = cfg.get("mtp") if isinstance(cfg.get("mtp"), dict) else {}
    mtp_layers = int(
        cfg.get("num_nextn_predict_layers")
        or cfg.get("mtp_num_hidden_layers")
        or cfg.get("mtp_layers")
        or mtp_dict.get("num_hidden_layers")
        or 0
    )
    has_mtp = mtp_layers > 0 or bool(mtp_dict) or any("mtp" in k.lower() for k in keys)
    if has_mtp and mtp_layers == 0:
        mtp_layers = 1

    # Detect Source Precision & Pre-Quantized FP8 / MXFP4 / NVFP4 / AWQ / GPTQ
    qcfg = raw_config.get("quantization_config") or cfg.get("quantization_config") or {}
    prequant_method = str(qcfg.get("quant_method")).lower() if isinstance(qcfg, dict) and qcfg.get("quant_method") else None
    has_fp8_scales = any("weight_scale_inv" in k or "scale_inv" in k for k in keys)
    has_mxfp4_blocks = any(k.endswith("_blocks") for k in keys) and any(k.endswith("_scales") for k in keys)
    is_fp8 = prequant_method == "fp8" or has_fp8_scales
    is_mxfp4 = prequant_method in ("mxfp4", "nvfp4", "fp4") or has_mxfp4_blocks
    if is_fp8 and not prequant_method:
        prequant_method = "fp8"
    elif is_mxfp4 and not prequant_method:
        prequant_method = "mxfp4"

    src_dtype = str(
        cfg.get("torch_dtype")
        or cfg.get("dtype")
        or raw_config.get("torch_dtype")
        or raw_config.get("dtype")
        or (prequant_method if is_mxfp4 else ("float8_e4m3fn" if is_fp8 else "bfloat16"))
    )
    if is_fp8:
        warnings.append(
            "Source checkpoint uses native FP8 block-wise weights (weight_scale_inv). "
            "On-the-fly FP8 dequantization will be enabled automatically during streaming compression."
        )
    elif is_mxfp4:
        warnings.append(
            f"Source checkpoint uses native Microscaling 4-bit ({prequant_method.upper()}) weights. "
            "On-the-fly OCP MXFP4/NVFP4 dequantization will be enabled automatically during streaming compression."
        )
    elif prequant_method in ("awq", "gptq", "bitsandbytes"):
        warnings.append(
            f"Source checkpoint appears already quantized ({prequant_method.upper()}). "
            "For highest fidelity, prefer the upstream full-precision BF16/FP16 repository."
        )

    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 32)
    hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or 4096)
    inter_size = int(cfg.get("intermediate_size") or cfg.get("moe_intermediate_size") or hidden_size * 4)
    vocab_size = int(cfg.get("vocab_size") or 128000)
    max_pos = int(cfg.get("max_position_embeddings") or cfg.get("n_positions") or 32768)

    # Compute parameter count & disk size
    if total_size_bytes > 0:
        bytes_per_param = 0.53 if is_mxfp4 else (1.0 if is_fp8 else (2.0 if "16" in src_dtype else 4.0))
        est_params_b = max(0.05, (total_size_bytes / bytes_per_param) / 1e9)
        disk_gb = total_size_bytes / (1024**3)
    else:
        est_params_b = _infer_params_from_name(repo_or_path) or _estimate_params_from_config(cfg, is_moe, num_experts)
        bpp = 1.05 if is_fp8 else 2.0
        disk_gb = (est_params_b * 1e9 * bpp) / (1024**3)

    requires_remote_code = bool(raw_config.get("auto_map")) or (model_type not in MATURE_GGUF_MODEL_TYPES)
    if requires_remote_code:
        warnings.append(
            f"Architecture '{model_type}' ({arch_class}) may require `trust_remote_code: true` (opt-in explicitly in recipe)."
        )

    gguf_compat = "supported" if model_type in MATURE_GGUF_MODEL_TYPES else "verify_preflight"
    if gguf_compat != "supported":
        warnings.append(
            f"GGUF pre-flight check will verify llama.cpp support for '{model_type}' at runtime; "
            "Full Safetensors and GPU formats (FP8/HQQ/AWQ) remain 100% supported regardless."
        )

    protected = [
        "embed_tokens",
        "lm_head",
        "layernorm",
        "norm",
        f"{layer_prefix}.0.",
        f"{layer_prefix}.{max(0, num_layers - 1)}.",
    ]
    if is_moe:
        protected.extend(["mlp.gate.weight", "block_sparse_moe.gate.weight", "shared_expert"])
    if has_mtp:
        protected.append("mtp")

    return ArchitectureProfile(
        repo_or_path=repo_or_path,
        source_kind=source_kind,
        model_type=model_type,
        architecture_class=arch_class,
        is_moe=is_moe,
        num_experts=num_experts,
        num_active_experts=num_active,
        attention_type=attn_type,
        has_native_mtp=has_mtp,
        mtp_num_layers=mtp_layers,
        layer_prefix=layer_prefix,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        vocab_size=vocab_size,
        max_position_embeddings=max_pos,
        source_dtype=src_dtype,
        is_prequantized_fp8=is_fp8,
        prequant_method=prequant_method,
        estimated_params_b=est_params_b,
        source_disk_gb=disk_gb,
        num_shards=max(1, len(shards)),
        is_multimodal_vlm=is_vlm,
        requires_trust_remote_code=requires_remote_code,
        gguf_compatibility=gguf_compat,
        protected_tensor_patterns=protected,
        warnings=warnings,
    )


def inspect_model_architecture(
    raw_input: str,
    *,
    revision: str = "main",
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> tuple[ResolvedModelSource, ArchitectureProfile]:
    """Resolve model input and dynamically inspect its architecture from local disk or HF Hub."""
    resolved = resolve_model_input(raw_input, allow_network_search=allow_network)
    rev = revision if resolved.revision == "main" else resolved.revision

    raw_config: dict[str, Any] = {}
    weight_index: Optional[dict[str, Any]] = None

    if resolved.source_kind == "local":
        p = Path(resolved.repo_or_path)
        cfg_file = p / "config.json"
        if cfg_file.exists():
            raw_config = json.loads(cfg_file.read_text(encoding="utf-8"))
        idx_file = p / "model.safetensors.index.json"
        if idx_file.exists():
            weight_index = json.loads(idx_file.read_text(encoding="utf-8"))
    elif allow_network:
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        base_url = f"https://huggingface.co/{resolved.repo_or_path}/resolve/{rev}"
        try:
            r_cfg = httpx.get(f"{base_url}/config.json", headers=headers, timeout=8.0, follow_redirects=True)
            if r_cfg.status_code == 200:
                raw_config = r_cfg.json()
        except Exception:
            pass
        try:
            r_idx = httpx.get(
                f"{base_url}/model.safetensors.index.json", headers=headers, timeout=8.0, follow_redirects=True
            )
            if r_idx.status_code == 200:
                weight_index = r_idx.json()
        except Exception:
            pass

    profile = analyze_config_and_index(
        resolved.repo_or_path, resolved.source_kind, raw_config, weight_index=weight_index
    )
    return resolved, profile
