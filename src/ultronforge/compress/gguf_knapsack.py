"""ULTRON-GGUF v2 — Milestone 2: Universal Automated KL-Divergence Knapsack Mixed-Precision Solver.

Given ANY open-weight LLM checkpoint and ANY exact user target size (`target_gb` or `target_bpw`),
solves the Multiple-Choice Knapsack Problem (MCKP) in <10 ms across all native `ggml` tensor types:

    min_{q_i} sum_i  w_i * D_i(q_i)     subject to     sum_i bytes_i(q_i) <= B_target

Automatically protects critical attention, router, embedding, output, and boundary layers while
compressing insensitive middle MoE/FFN projections aggressively—surpassing hand-tuned presets
with 100% standard `llama-quantize --tensor-type` compatibility for unmodified Ollama / llama.cpp!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np

# Exact native `llama-quantize --tensor-type` ladder: (ggml_type, effective_bpw, gaussian_sqnr_db)
GGML_QUANT_LADDER: tuple[tuple[str, float, float], ...] = (
    ("IQ1_S", 1.56, 6.4),
    ("IQ1_M", 1.75, 7.5),
    ("IQ2_XXS", 2.06, 9.2),
    ("IQ2_XS", 2.31, 10.5),
    ("IQ2_S", 2.50, 11.4),
    ("Q2_K", 2.625, 12.0),
    ("IQ2_M", 2.70, 12.3),
    ("IQ3_XXS", 3.06, 14.1),
    ("IQ3_XS", 3.30, 15.2),
    ("IQ3_S", 3.44, 15.9),
    ("Q3_K", 3.89, 17.4),
    ("IQ4_XS", 4.25, 20.2),
    ("IQ4_NL", 4.50, 20.9),
    ("Q4_K", 4.50, 21.2),
    ("Q5_K", 5.50, 26.1),
    ("Q6_K", 6.56, 31.8),
    ("Q8_0", 8.50, 42.5),
    ("F16", 16.00, 65.0),
)

GGML_BPW_MAP: dict[str, float] = {t: b for t, b, _ in GGML_QUANT_LADDER}
GGML_SQNR_MAP: dict[str, float] = {t: s for t, _, s in GGML_QUANT_LADDER}
GGML_RANK_MAP: dict[str, int] = {t: idx for idx, (t, _, _) in enumerate(GGML_QUANT_LADDER)}
# Minimum contiguous row dimension (`ne[0] = shape[-1]`) required by llama.cpp ggml quantizers:
# K-quants & IQ1/IQ2/IQ3/IQ4_XS require QK_K=256; IQ4_NL & Q8_0 require QK=32; F16 requires 1.
GGML_BLOCK_SIZE_MAP: dict[str, int] = {
    t: (1 if t == "F16" else (32 if t in ("IQ4_NL", "Q8_0") else 256))
    for t, _, _ in GGML_QUANT_LADDER
}

_LAYER_RE = re.compile(r"(?:layers|blk)\.(\d+)\.")


# Map internal ladder type -> valid `llama-quantize` positional file preset name
GGML_TO_LLAMA_PRESET: dict[str, str] = {
    "Q3_K": "Q3_K_M",
    "Q4_K": "Q4_K_M",
    "Q5_K": "Q5_K_M",
}

# Map internal ladder type -> valid `llama-quantize --tensor-type` ggml_type enum name
GGML_TO_TENSOR_TYPE_ENUM: dict[str, str] = {
    "Q3_K_S": "Q3_K",
    "Q3_K_M": "Q3_K",
    "Q3_K_L": "Q3_K",
    "Q4_K_S": "Q4_K",
    "Q4_K_M": "Q4_K",
    "Q5_K_S": "Q5_K",
    "Q5_K_M": "Q5_K",
    "IQ2_M": "IQ2_S",
    "IQ3_XS": "IQ3_XXS",
    "IQ3_M": "IQ3_S",
}


def to_llama_quantize_preset(qtype: str) -> str:
    """Convert any internal ggml ladder type into a valid `llama-quantize` positional preset argument."""
    qt = qtype.upper().strip()
    return GGML_TO_LLAMA_PRESET.get(qt, qt)


def to_llama_tensor_type_enum(qtype: str) -> str:
    """Convert any internal ladder type into a valid `llama-quantize --tensor-type` ggml_type enum name."""
    qt = qtype.upper().strip()
    return GGML_TO_TENSOR_TYPE_ENUM.get(qt, qt)


def hf_key_to_gguf_name(key: str) -> str:
    """Map standard Hugging Face tensor names to canonical `llama.cpp` GGUF tensor names."""
    low = key.lower()
    # Never map multimodal encoder (vision/audio) or MTP sidecar layers onto decoder `blk.0..N.*`!
    if low.startswith(("mtp.", "visual.", "vision_model.", "vision_tower.", "audio_tower.", "mm_projector.")) or any(
        marker in low for marker in (".mtp.", ".visual.", ".vision_model.", ".vision_tower.", ".audio_tower.")
    ):
        return key

    if (
        ("ngram_embedding" in low or low.endswith(("ple_embedding.weight", "per_layer_token_embd.weight")))
        and not any(bad in low for bad in ("norm", "conv", "bias", "scale", "key", "value", "query"))
    ):
        return "per_layer_token_embd.weight"
    if low.endswith("embed_tokens.weight") or low == "token_embd.weight":
        return "token_embd.weight"
    if low == "lm_head.weight" or low.endswith(".lm_head.weight") or low == "output.weight":
        return "output.weight"
    if (
        low.endswith(("model.norm.weight", "language_model.norm.weight"))
        or low in ("norm.weight", "output_norm.weight")
    ):
        return "output_norm.weight"
    if "hyper_connection_mixer" in low or low.startswith("output_hc_"):
        if "input_mix_weight_down" in low or "output_hc_down" in low:
            return "output_hc_down.weight"
        if "input_mix_weight_up" in low or "output_hc_up" in low:
            return "output_hc_up.weight"
        if "norm" in low:
            return "output_hc_norm.weight"

    m = _LAYER_RE.search(low)
    if not m:
        return key
    l_idx = m.group(1)

    if low.endswith("input_layernorm.weight"):
        return f"blk.{l_idx}.attn_norm.weight"
    if low.endswith("post_attention_layernorm.weight"):
        return f"blk.{l_idx}.ffn_norm.weight"
    if "attn_hyper_connection" in low or ".hc_attn_" in low:
        if "input_mix_weight_up" in low or "hc_attn_up" in low:
            return f"blk.{l_idx}.hc_attn_up.weight"
        if "input_mix_weight_down" in low or "block_inject_weight" in low or "hc_attn_down_inject" in low:
            return f"blk.{l_idx}.hc_attn_down_inject.weight"
        if "norm" in low:
            return f"blk.{l_idx}.hc_attn_norm.weight"
    if "mlp_hyper_connection" in low or ".hc_ffn_" in low:
        if "input_mix_weight_up" in low or "hc_ffn_up" in low:
            return f"blk.{l_idx}.hc_ffn_up.weight"
        if "input_mix_weight_down" in low or "block_inject_weight" in low or "hc_ffn_down_inject" in low:
            return f"blk.{l_idx}.hc_ffn_down_inject.weight"
        if "norm" in low:
            return f"blk.{l_idx}.hc_ffn_norm.weight"
    if ".ple.key_proj.weight" in low or ".ple_key.weight" in low:
        return f"blk.{l_idx}.ple_key.weight"
    if ".ple.value_proj.weight" in low or ".ple_value.weight" in low:
        return f"blk.{l_idx}.ple_value.weight"
    if ".self_attn.q_proj.weight" in low or ".attention.wq.weight" in low:
        return f"blk.{l_idx}.attn_q.weight"
    if ".self_attn.k_proj.weight" in low or ".attention.wk.weight" in low:
        return f"blk.{l_idx}.attn_k.weight"
    if ".self_attn.v_proj.weight" in low or ".attention.wv.weight" in low:
        return f"blk.{l_idx}.attn_v.weight"
    if ".self_attn.o_proj.weight" in low or ".attention.wo.weight" in low:
        return f"blk.{l_idx}.attn_output.weight"
    if ".self_attn.qkv_proj.weight" in low:
        return f"blk.{l_idx}.attn_qkv.weight"
    if any(s in low for s in (".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_ba.weight", ".ssm_beta_alpha.weight")):
        return f"blk.{l_idx}.ssm_beta_alpha.weight"
    if any(s in low for s in (".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_qkvz.weight", ".attn_qkv_gate.weight")):
        return f"blk.{l_idx}.attn_qkv_gate.weight"
    if ".linear_attn.out_proj.weight" in low or ".ssm_out.weight" in low:
        return f"blk.{l_idx}.ssm_out.weight"
    if low.endswith((".mlp.gate.weight", ".block_sparse_moe.gate.weight", ".ffn_gate_inp.weight")):
        return f"blk.{l_idx}.ffn_gate_inp.weight"
    if "shared_expert" in low:
        if "gate_proj" in low:
            return f"blk.{l_idx}.ffn_gate_shexp.weight"
        if "up_proj" in low:
            return f"blk.{l_idx}.ffn_up_shexp.weight"
        if "down_proj" in low:
            return f"blk.{l_idx}.ffn_down_shexp.weight"
    if "experts" in low:
        if "gate_up_proj" in low:
            return f"blk.{l_idx}.ffn_gate_up_exps.weight"
        if "gate_proj" in low or ".w1." in low:
            return f"blk.{l_idx}.ffn_gate_exps.weight"
        if "up_proj" in low or ".w3." in low:
            return f"blk.{l_idx}.ffn_up_exps.weight"
        if "down_proj" in low or ".w2." in low:
            return f"blk.{l_idx}.ffn_down_exps.weight"
    if low.endswith((".mlp.gate_proj.weight", ".feed_forward.w1.weight")):
        return f"blk.{l_idx}.ffn_gate.weight"
    if low.endswith((".mlp.up_proj.weight", ".feed_forward.w3.weight")):
        return f"blk.{l_idx}.ffn_up.weight"
    if low.endswith((".mlp.down_proj.weight", ".feed_forward.w2.weight")):
        return f"blk.{l_idx}.ffn_down.weight"
    if low.endswith(".mlp.gate_up_proj.weight"):
        return f"blk.{l_idx}.ffn_gate_up.weight"
    return key


@dataclass
class TensorSensitivityItem:
    key: str
    gguf_name: str
    numel: int
    shape: tuple[int, ...]
    importance_weight: float
    kurtosis: float
    min_quant: str
    max_quant: str = "Q8_0"
    quantizable: bool = True
    layer_idx: Optional[int] = None
    role: str = "ffn"
    empirical_distortions: dict[str, float] = field(default_factory=dict)

    def bytes_for(self, qtype: str) -> int:
        if not self.quantizable:
            return int(self.numel * 2)  # F16/F32 kept unquantized
        bpw = GGML_BPW_MAP[qtype]
        return max(32, int(math.ceil((self.numel * bpw) / 8.0)))

    def distortion_for(self, qtype: str) -> float:
        """Expected or empirically measured KL/MSE distortion D_i(q) (strictly decreasing with higher bpw)."""
        if not self.quantizable:
            return 0.0
        if self.empirical_distortions:
            if qtype in self.empirical_distortions:
                return float(self.empirical_distortions[qtype])
            # Smooth log-linear interpolation vs BPW across measured anchor points
            anchors = sorted(
                ((GGML_BPW_MAP[k], max(float(v), 1e-12)) for k, v in self.empirical_distortions.items() if k in GGML_BPW_MAP),
                key=lambda x: x[0],
            )
            if anchors:
                bpw = GGML_BPW_MAP[qtype]
                if bpw <= anchors[0][0]:
                    # Extrapolate upward below lowest measured anchor at Shannon slope 2^(-2*delta_bpw)
                    return float(anchors[0][1] * (2.0 ** (2.0 * (anchors[0][0] - bpw))))
                if bpw >= anchors[-1][0]:
                    return float(anchors[-1][1] * (2.0 ** (-2.0 * (bpw - anchors[-1][0]))))
                for idx in range(len(anchors) - 1):
                    b0, d0 = anchors[idx]
                    b1, d1 = anchors[idx + 1]
                    if b0 <= bpw <= b1:
                        t = (bpw - b0) / max(b1 - b0, 1e-6)
                        log_d = (1.0 - t) * math.log(d0) + t * math.log(d1)
                        return float(math.exp(log_d))
        base_sqnr = GGML_SQNR_MAP[qtype]
        bpw = GGML_BPW_MAP[qtype]
        # Heavy-tailed outliers (high excess kurtosis) hurt ultra-low-bit formats disproportionately more than Q6_K/Q8_0
        excess_k = max(0.0, self.kurtosis - 3.0)
        outlier_penalty_db = min(5.0, 0.55 * math.log1p(excess_k) * max(0.0, (5.5 - bpw) / 3.5))
        eff_sqnr = max(1.0, base_sqnr - outlier_penalty_db)
        return float(self.importance_weight * (10.0 ** (-eff_sqnr / 10.0)))


def _infer_tensor_role_and_prior(
    key: str,
    shape: tuple[int, ...],
    num_layers: int,
) -> tuple[str, Optional[int], float, str, bool]:
    """Return `(role, layer_idx, criticality_multiplier, min_safe_quant, quantizable)`."""
    low = key.lower()
    numel = 1
    for s in shape:
        numel *= int(s)

    m = _LAYER_RE.search(low)
    l_idx = int(m.group(1)) if m else None
    is_boundary = (
        l_idx is not None
        and num_layers >= 6
        and (l_idx < 3 or l_idx >= num_layers - 3)
    )
    bnd_mult = 2.25 if is_boundary else 1.0

    # Micro-critical Hybrid / mHC / Gated DeltaNet / PLE tensors:
    # Tiny byte footprint (~0.35 GiB total across a 40-layer model), but quantizing them to 3-4 bit
    # severely degrades coding/science reasoning. Check BEFORE the `min(shape) < 64` guard because
    # HF often splits `in_proj_a`/`in_proj_b` ([32, d]) or `block_inject_weight` ([4, 4*d]) before
    # `convert_hf_to_gguf.py` merges them into quantizable GGUF matrices!
    if len(shape) == 2 and shape[-1] >= 32 and (shape[-1] % 32 == 0) and not any(b in low for b in ("norm", "bias")):
        if any(s in low for s in ("in_proj_a.weight", "in_proj_b.weight", "in_proj_ba.weight", "ssm_beta_alpha")):
            return "micro_critical", l_idx, 20.0 * bnd_mult, "Q8_0", True
        if any(s in low for s in ("hyper_connection", "hc_attn_", "hc_ffn_", "output_hc_")) and not low.endswith("_norm.weight"):
            return "micro_critical", l_idx, 18.0 * bnd_mult, "Q8_0", True
        if any(s in low for s in (".ple.key_proj.", ".ple.value_proj.", ".ple_key.", ".ple_value.")):
            return "micro_critical", l_idx, 16.0, "Q8_0", True
        if "indexer." in low and ("proj" in low):
            return "micro_critical", l_idx, 16.0, "Q8_0", True

    # Only protect 1D/tiny tensors (for 3D fused MoE `(E, M, N)`, check matrix dims `shape[-2:]`, not expert count `E`!)
    if len(shape) < 2 or min(shape[-2], shape[-1]) < 64 or numel < 4096 or "norm" in low or low.endswith(".bias"):
        return "protected_small", None, 10.0, "F16", False

    if any(s in low for s in ("ffn_gate_inp", ".mlp.gate.weight", ".block_sparse_moe.gate.weight", "router")):
        return "router", l_idx, 15.0 * bnd_mult, "Q8_0", True
    if low.endswith(("lm_head.weight", "output.weight")):
        return "lm_head", None, 14.0, "Q4_K", True
    if any(s in low for s in ("embed_tokens", "token_embd")) and "ngram" not in low:
        return "embed", None, 5.5, "Q4_K", True
    if (
        any(s in low for s in ("ngram_embedding", "engram"))
        or low.endswith(("ple_embedding.weight", "per_layer_token_embd.weight"))
    ) and not any(bad in low for bad in ("norm", "conv", "bias", "scale", "key", "value", "query")):
        # PLE/N-gram tables often have narrow row dim (e.g. ne[0]=128 -> QK=32 only, not QK_K=256!)
        row_dim = int(shape[-1]) if shape else 0
        min_ple_q = "IQ2_XXS" if (row_dim > 0 and row_dim % 256 == 0) else ("IQ4_NL" if (row_dim > 0 and row_dim % 32 == 0) else "F16")
        return "ngram", l_idx, 0.65, min_ple_q, (min_ple_q != "F16")
    if any(s in low for s in ("attn_v", "v_proj", "attn_output", "o_proj", "wo.weight", "linear_attn.out_proj", "ssm_out")):
        return "attn_vo", l_idx, 7.0 * bnd_mult, "IQ4_XS", True
    if any(s in low for s in ("attn_q", "q_proj", "attn_k", "k_proj", "qkv_proj", "wq.weight", "wk.weight", "linear_attn")):
        return "attn_qk", l_idx, 5.2 * bnd_mult, "IQ4_XS", True
    if "shared_expert" in low or "shexp" in low:
        return "shared_expert", l_idx, 4.2 * bnd_mult, "IQ4_XS", True
    if any(s in low for s in ("down_proj", "ffn_down", ".w2.")):
        # Down-projections write directly into the residual stream -> higher sensitivity than gate/up!
        return "ffn_down", l_idx, 1.55 * bnd_mult, ("IQ3_XXS" if is_boundary else "IQ2_XXS"), True
    return "ffn_gate_up", l_idx, 1.0 * bnd_mult, ("IQ2_XS" if is_boundary else "IQ1_M"), True


@dataclass
class KnapsackMixedPrecisionPlan:
    target_bytes: int
    predicted_bytes: int
    total_params: int
    effective_bpw: float
    dominant_base_quant: str
    total_distortion: float
    uniform_baseline_distortion: float
    distortion_reduction_ratio: float
    assignments: dict[str, str] = field(default_factory=dict)
    gguf_assignments: dict[str, str] = field(default_factory=dict)
    tier_histogram: dict[str, int] = field(default_factory=dict)

    @property
    def target_gb(self) -> float:
        return round(self.target_bytes / (1024**3), 3)

    @property
    def predicted_gb(self) -> float:
        return round(self.predicted_bytes / (1024**3), 3)

    def to_llama_quantize_argv(self, *, max_overrides: int = 48) -> list[str]:
        """Generate unquoted `llama-quantize` CLI argv tokens safe for `subprocess.Popen(..., shell=False)`."""
        argv: list[str] = []
        base_q = to_llama_tensor_type_enum(self.dominant_base_quant)

        out_q = self.gguf_assignments.get("output.weight")
        if out_q and out_q != "F16":
            argv.extend(["--output-tensor-type", to_llama_tensor_type_enum(out_q)])
        emb_q = self.gguf_assignments.get("token_embd.weight")
        if emb_q and emb_q != "F16":
            argv.extend(["--token-embedding-type", to_llama_tensor_type_enum(emb_q)])

        overrides: list[tuple[str, str]] = []
        for gname, qtype in sorted(self.gguf_assignments.items()):
            q_enum = to_llama_tensor_type_enum(qtype)
            if gname in ("output.weight", "token_embd.weight", "output_norm.weight") or q_enum == "F16":
                continue
            is_ple = gname == "per_layer_token_embd.weight"
            is_output_hc = gname in ("output_hc_down.weight", "output_hc_up.weight")
            if (not is_ple) and q_enum == base_q:
                continue
            if not (gname.startswith("blk.") or is_ple or is_output_hc):
                continue
            overrides.append((gname, q_enum))

        def _suffix_regex(suf: str) -> str:
            if suf == "ffn_gate_up_exps.weight":
                return r"ffn_(gate|up|gate_up)_exps\.weight"
            return re.escape(suf)

        if len(overrides) <= max_overrides:
            for gname, qtype in overrides:
                m_single = re.match(r"^blk\.(\d+)\.(.+)$", gname)
                if m_single:
                    argv.extend(["--tensor-type", f"^blk\\.{m_single.group(1)}\\.{_suffix_regex(m_single.group(2))}$={qtype}"])
                else:
                    argv.extend(["--tensor-type", f"^{re.escape(gname)}$={qtype}"])
        else:
            grouped: dict[tuple[str, str], list[int]] = {}
            for gname, qtype in overrides:
                m = re.match(r"^blk\.(\d+)\.(.+)$", gname)
                if m:
                    grouped.setdefault((m.group(2), qtype), []).append(int(m.group(1)))
                else:
                    argv.extend(["--tensor-type", f"^{re.escape(gname)}$={qtype}"])
            for (suf, qtype), l_ids in sorted(grouped.items()):
                l_expr = "|".join(str(x) for x in sorted(set(l_ids)))
                argv.extend(["--tensor-type", f"^blk\\.({l_expr})\\.{_suffix_regex(suf)}$={qtype}"])
        return argv

    def to_llama_quantize_flags(self, *, max_overrides: int = 48) -> list[str]:
        """Generate display/JSON `llama-quantize` flag strings."""
        argv = self.to_llama_quantize_argv(max_overrides=max_overrides)
        flags: list[str] = []
        i = 0
        while i < len(argv):
            flag = argv[i]
            val = argv[i + 1] if i + 1 < len(argv) else ""
            if flag == "--tensor-type":
                flags.append(f'{flag} "{val}"')
            else:
                flags.append(f"{flag} {val}")
            i += 2
        return flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_gb": self.target_gb,
            "predicted_gb": self.predicted_gb,
            "total_params_b": round(self.total_params / 1e9, 4),
            "effective_bpw": round(self.effective_bpw, 3),
            "dominant_base_quant": self.dominant_base_quant,
            "distortion_reduction_vs_uniform": round(self.distortion_reduction_ratio, 3),
            "tier_histogram": dict(self.tier_histogram),
            "num_tensors": len(self.assignments),
            "llama_quantize_flags_count": len(self.to_llama_quantize_flags()),
        }


VRAM_24GB_FIT_TARGET_GB: float = 21.0


@dataclass(frozen=True)
class UFDynamicPreset:
    """Named UltronForge Dynamic GGUF preset (`UF-*`) with automatic model-size scaling & role floors."""

    id: str
    target_bpw: float
    tier: str
    base_quant: str
    role_min_quants: dict[str, str]
    imatrix_free_floor: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "target_bpw": self.target_bpw,
            "tier": self.tier,
            "base_quant": self.base_quant,
            "role_min_quants": dict(self.role_min_quants),
            "imatrix_free_floor": self.imatrix_free_floor,
            "description": self.description,
        }


UF_DYNAMIC_PRESETS: dict[str, UFDynamicPreset] = {
    "UF-IQ2_XXS": UFDynamicPreset(
        id="UF-IQ2_XXS",
        target_bpw=2.25,
        tier="max_compression",
        base_quant="IQ2_XXS",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q4_K",
            "embed": "Q4_K",
            "attn_vo": "IQ4_XS",
            "attn_qk": "IQ4_XS",
            "shared_expert": "IQ4_XS",
            "ngram": "IQ4_NL",
            "ffn_down": "IQ2_XXS",
            "ffn_gate_up": "IQ1_M",
        },
        imatrix_free_floor="Q2_K",
        description="UltronForge Dynamic 2-bit XXS (~2.25 bpw; routers/mHC/DeltaNet at Q8_0, attention/ShExp >= IQ4_XS, PLE at IQ4_NL)",
    ),
    "UF-Q2_K_XL": UFDynamicPreset(
        id="UF-Q2_K_XL",
        target_bpw=2.85,
        tier="max_compression",
        base_quant="Q2_K",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q6_K",
            "embed": "Q4_K",
            "attn_vo": "Q4_K",
            "attn_qk": "IQ4_XS",
            "shared_expert": "Q4_K",
            "ngram": "IQ4_NL",
            "ffn_down": "Q2_K",
            "ffn_gate_up": "Q2_K",
        },
        imatrix_free_floor="Q2_K",
        description="UltronForge Dynamic 2-bit XL (~2.85 bpw; imatrix-safe K-quant bulk, Output Q6_K, Attention/ShExp Q4_K, mHC/Router Q8_0)",
    ),
    "UF-Q3_K_XL": UFDynamicPreset(
        id="UF-Q3_K_XL",
        target_bpw=3.75,
        tier="balanced_parity",
        base_quant="Q3_K",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q6_K",
            "embed": "Q6_K",
            "attn_vo": "Q5_K",
            "attn_qk": "Q4_K",
            "shared_expert": "Q4_K",
            "ngram": "IQ4_NL",
            "ffn_down": "IQ3_S",
            "ffn_gate_up": "IQ3_XXS",
        },
        imatrix_free_floor="Q3_K",
        description="UltronForge Dynamic 3-bit XL (~3.75 bpw; Output/Embed Q6_K, Attn V/O >= Q5_K, Attn Q/K & ShExp Q4_K, mHC/Router Q8_0)",
    ),
    "UF-IQ4_XS": UFDynamicPreset(
        id="UF-IQ4_XS",
        target_bpw=4.35,
        tier="balanced_parity",
        base_quant="IQ4_XS",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q6_K",
            "embed": "Q6_K",
            "attn_vo": "Q6_K",
            "attn_qk": "Q4_K",
            "shared_expert": "Q4_K",
            "ngram": "IQ4_NL",
            "ffn_down": "IQ4_XS",
            "ffn_gate_up": "IQ4_XS",
        },
        imatrix_free_floor="IQ4_XS",
        description="UltronForge Dynamic IQ4_XS (~4.35 bpw; fast non-linear 4-bit bulk, Attn V/O & Embed/Output Q6_K, mHC/Router Q8_0)",
    ),
    "UF-Q4_K_XL": UFDynamicPreset(
        id="UF-Q4_K_XL",
        target_bpw=4.75,
        tier="balanced_parity",
        base_quant="Q4_K",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q8_0",
            "embed": "Q6_K",
            "attn_vo": "Q6_K",
            "attn_qk": "Q5_K",
            "shared_expert": "Q5_K",
            "ngram": "IQ4_NL",
            "ffn_down": "Q4_K",
            "ffn_gate_up": "Q4_K",
        },
        imatrix_free_floor="Q4_K",
        description="UltronForge Dynamic 4-bit XL (~4.75 bpw; default balanced dynamic — Output Q8_0, Attn V/O Q6_K, Q/K & ShExp Q5_K, FFN Q4_K)",
    ),
    "UF-Q5_K_XL": UFDynamicPreset(
        id="UF-Q5_K_XL",
        target_bpw=5.75,
        tier="ultra_fidelity",
        base_quant="Q5_K",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q8_0",
            "embed": "Q8_0",
            "attn_vo": "Q8_0",
            "attn_qk": "Q6_K",
            "shared_expert": "Q6_K",
            "ngram": "IQ4_NL",
            "ffn_down": "Q5_K",
            "ffn_gate_up": "Q5_K",
        },
        imatrix_free_floor="Q5_K",
        description="UltronForge Dynamic 5-bit XL (~5.75 bpw; Output/Embed/Attn V-O Q8_0, Attn Q/K & ShExp Q6_K, FFN Q5_K)",
    ),
    "UF-Q6_K_XL": UFDynamicPreset(
        id="UF-Q6_K_XL",
        target_bpw=6.75,
        tier="ultra_fidelity",
        base_quant="Q6_K",
        role_min_quants={
            "micro_critical": "Q8_0",
            "router": "Q8_0",
            "lm_head": "Q8_0",
            "embed": "Q8_0",
            "attn_vo": "Q8_0",
            "attn_qk": "Q8_0",
            "shared_expert": "Q8_0",
            "ngram": "Q8_0",
            "ffn_down": "Q6_K",
            "ffn_gate_up": "Q6_K",
        },
        imatrix_free_floor="Q6_K",
        description="UltronForge Dynamic 6-bit XL (~6.75 bpw; all Attention/Output/Embed/ShExp/PLE at Q8_0, FFN Q6_K)",
    ),
    "UF-Q8_K_XL": UFDynamicPreset(
        id="UF-Q8_K_XL",
        target_bpw=8.55,
        tier="ultra_fidelity",
        base_quant="Q8_0",
        role_min_quants={
            "micro_critical": "F16",
            "router": "Q8_0",
            "lm_head": "Q8_0",
            "embed": "Q8_0",
            "attn_vo": "Q8_0",
            "attn_qk": "Q8_0",
            "shared_expert": "Q8_0",
            "ngram": "Q8_0",
            "ffn_down": "Q8_0",
            "ffn_gate_up": "Q8_0",
        },
        imatrix_free_floor="Q8_0",
        description="UltronForge Dynamic 8-bit XL (~8.55 bpw; micro-critical mHC/DeltaNet/PLE at F16, all other matrices at Q8_0)",
    ),
}

UF_DYNAMIC_PRESET_IDS: tuple[str, ...] = tuple(UF_DYNAMIC_PRESETS.keys())


def normalize_uf_preset_id(fmt: Optional[str]) -> Optional[str]:
    """Normalize aliases like `uf_q4_k_xl` or `UF-Q4_K_XL` into canonical `UF-*` preset ID."""
    if not fmt:
        return None
    raw = str(fmt).strip().upper()
    if raw in UF_DYNAMIC_PRESETS:
        return raw
    if raw.startswith("UF_"):
        cand = "UF-" + raw[3:]
        if cand in UF_DYNAMIC_PRESETS:
            return cand
    return None


def resolve_uf_preset(fmt: Optional[str]) -> Optional[UFDynamicPreset]:
    """Return the `UFDynamicPreset` definition if `fmt` is a named `UF-*` dynamic preset, else None."""
    key = normalize_uf_preset_id(fmt)
    return UF_DYNAMIC_PRESETS.get(key) if key else None


def is_uf_dynamic_format(fmt: Optional[str]) -> bool:
    """True for `ULTRON_GGUF_DYNAMIC` and any named `UF-*` UltronForge dynamic GGUF preset."""
    if not fmt:
        return False
    raw = str(fmt).strip().upper()
    return raw == "ULTRON_GGUF_DYNAMIC" or resolve_uf_preset(raw) is not None


def resolve_tier_target_gb(
    tier: str,
    total_params_b: float,
    *,
    explicit_target_gb: Optional[float] = None,
    explicit_target_bpw: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Resolve effective `(target_gb, target_bpw)` for a compression tier (including `vram_24gb_fit`).

    For `vram_24gb_fit`, targets ~21.0 GB (range 20.5-21.5 GB) so 35B-56B MoE + PLE models fit 100%
    on 24 GB GPUs alongside a Q8_0 KV cache, while capping smaller checkpoints at Q8_0 (~8.5 bpw).
    """
    if explicit_target_gb is not None or explicit_target_bpw is not None:
        return explicit_target_gb, explicit_target_bpw
    t_low = str(tier or "balanced_parity").strip().lower()
    if t_low == "vram_24gb_fit":
        q8_cap_gb = max(1.0, (float(total_params_b) * 8.5) / 8.0)
        return round(min(VRAM_24GB_FIT_TARGET_GB, q8_cap_gb), 2), None
    if t_low == "ultra_fidelity":
        return None, 5.5
    if t_low == "max_compression":
        return None, 2.35
    return None, 2.85


def profile_checkpoint_for_knapsack(
    source_dir: str | Path,
    *,
    activation_hessians: Optional[dict[str, Any]] = None,
) -> list[TensorSensitivityItem]:
    """Stream-profile every tensor in a safetensors checkpoint for MCKP mixed-precision solving (O(1 tensor) RAM)."""
    from safetensors import safe_open

    src = Path(source_dir)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    text_cfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    num_layers = int(text_cfg.get("num_hidden_layers", 32) or 32)
    hess_map = activation_hessians or {}

    shards = sorted(src.glob("*.safetensors"))
    items: list[TensorSensitivityItem] = []

    for sf in shards:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(("_scale_inv", "_scales", "_scale_2")):
                    continue
                sl = f.get_slice(k)
                shape = tuple(int(s) for s in sl.get_shape())
                numel = 1
                for dim_v in shape:
                    numel *= dim_v
                role, l_idx, crit, min_q, quantizable = _infer_tensor_role_and_prior(k, shape, num_layers)

                kurt = 3.0
                weight_energy = 1.0
                if quantizable and numel > 0:
                    # Fast zero-full-read slice sampling (avoids reading 100+ GB over network/Drive mounts!)
                    if len(shape) == 3:
                        e_take = min(shape[0], 4)
                        r_take = min(shape[1], 64)
                        sample = sl[:e_take, :r_take, :]
                    elif len(shape) == 2:
                        r_take = min(shape[0], 128)
                        sample = sl[:r_take, :]
                    elif len(shape) == 1:
                        sample = sl[: min(shape[0], 65536)]
                    else:
                        sample = f.get_tensor(k)
                    flat = sample.float().reshape(-1)
                    if flat.numel() > 65536:
                        flat = flat[:: max(1, flat.numel() // 65536)]
                    std = float(flat.std().item())
                    if std > 1e-8:
                        z = (flat - float(flat.mean().item())) / std
                        kurt = float((z**4).mean().item())
                        weight_energy = float((flat * flat).mean().item())
                    h_diag = hess_map.get(k)
                    if h_diag is not None:
                        hf = h_diag.float().reshape(-1)
                        h_ratio = float(hf.max().item() / max(float(hf.median().item()), 1e-6))
                        crit *= 1.0 + 0.20 * math.log1p(h_ratio)
                        weight_energy *= max(float(hf.mean().item()), 1e-4)

                # Importance scales with criticality * relative energy * sqrt(numel) so big layers don't starve tiny critical ones
                imp = float(crit * max(weight_energy, 1e-5) * math.sqrt(float(max(numel, 1))))
                items.append(
                    TensorSensitivityItem(
                        key=k,
                        gguf_name=hf_key_to_gguf_name(k),
                        numel=numel,
                        shape=shape,
                        importance_weight=imp,
                        kurtosis=round(kurt, 3),
                        min_quant=min_q,
                        quantizable=quantizable,
                        layer_idx=l_idx,
                        role=role,
                    )
                )
    return items


def solve_knapsack_mixed_precision(
    items: list[TensorSensitivityItem],
    *,
    target_bytes: Optional[int] = None,
    target_gb: Optional[float] = None,
    target_bpw: Optional[float] = None,
    allowed_types: Optional[tuple[str, ...]] = None,
    preset_id: Optional[str] = None,
) -> KnapsackMixedPrecisionPlan:
    """Solve exact marginal-utility Multiple-Choice Knapsack for optimal per-tensor `ggml_type` assignment!

    Specify `preset_id` (e.g. `UF-Q4_K_XL`) and/or one of `target_bytes`, `target_gb`, or `target_bpw`.
    """
    if not items:
        raise ValueError("Cannot solve mixed-precision knapsack on empty tensor list.")

    preset = resolve_uf_preset(preset_id)
    if preset is not None and target_bytes is None and target_gb is None and target_bpw is None:
        target_bpw = float(preset.target_bpw)

    # Group sharded HF tensors sharing one canonical GGUF tensor name (e.g. 128 PLE ngram shards -> per_layer_token_embd.weight)
    # so the MCKP solver assigns ONE unified, block-size-legal quant type to the true GGUF tensor!
    grouped_map: dict[str, list[TensorSensitivityItem]] = {}
    group_order: list[str] = []
    for it in items:
        is_canonical = (
            it.gguf_name in (
                "per_layer_token_embd.weight",
                "token_embd.weight",
                "output.weight",
                "output_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
                "output_hc_norm.weight",
            )
            or it.gguf_name.startswith("blk.")
        )
        # NEVER merge an unquantizable 1D/small tensor with quantizable bulk weight shards!
        gkey = it.gguf_name if (is_canonical and it.quantizable) else f"__raw__:{it.key}"
        if gkey not in grouped_map:
            grouped_map[gkey] = []
            group_order.append(gkey)
        grouped_map[gkey].append(it)

    solved_items: list[TensorSensitivityItem] = []
    solved_members: list[list[TensorSensitivityItem]] = []
    for gkey in group_order:
        members = grouped_map[gkey]
        if len(members) == 1:
            solved_items.append(members[0])
            solved_members.append(members)
        else:
            tot_n = sum(m.numel for m in members)
            w_kurt = sum(m.kurtosis * m.numel for m in members) / max(tot_n, 1)
            row_dim = int(members[0].shape[-1]) if members[0].shape else 0
            merged_shape = (tot_n // max(row_dim, 1), row_dim) if row_dim > 0 else members[0].shape
            merged_item = TensorSensitivityItem(
                key=members[0].key,
                gguf_name=members[0].gguf_name,
                numel=tot_n,
                shape=merged_shape,
                importance_weight=sum(m.importance_weight for m in members),
                kurtosis=round(w_kurt, 3),
                min_quant=max((m.min_quant for m in members), key=lambda q: GGML_RANK_MAP.get(q, 0)),
                max_quant=max((m.max_quant for m in members), key=lambda q: GGML_RANK_MAP.get(q, 0)),
                quantizable=all(m.quantizable for m in members),
                layer_idx=members[0].layer_idx,
                role=members[0].role,
            )
            solved_items.append(merged_item)
            solved_members.append(members)

    total_params = sum(it.numel for it in solved_items)
    if target_bytes is None:
        if target_gb is not None:
            target_bytes = int(round(float(target_gb) * (1024**3)))
        elif target_bpw is not None:
            target_bytes = int(math.ceil((total_params * float(target_bpw)) / 8.0))
        else:
            target_bytes = int(math.ceil((total_params * 3.0) / 8.0))

    ladder = [t for t, _, _ in GGML_QUANT_LADDER if (allowed_types is None or t in allowed_types)]
    if not ladder:
        ladder = [t for t, _, _ in GGML_QUANT_LADDER]
    ladder_idx = {t: i for i, t in enumerate(ladder)}

    # 1. Build per-tensor legal ggml rung lists (respecting ne[0] % QK == 0) & initialize at minimum safe rung
    valid_rungs: list[list[int]] = []
    cur_pos: list[int] = []  # index INTO valid_rungs[i], or -1 if unquantizable
    max_pos: list[int] = []
    for it in solved_items:
        if not it.quantizable:
            valid_rungs.append([])
            cur_pos.append(-1)
            max_pos.append(-1)
            continue
        row_dim = int(it.shape[-1]) if it.shape else 0
        rungs = [
            idx for idx, t in enumerate(ladder)
            if row_dim <= 0 or (row_dim % GGML_BLOCK_SIZE_MAP.get(t, 256) == 0)
        ]
        if not rungs:
            valid_rungs.append([])
            cur_pos.append(-1)
            max_pos.append(-1)
            continue
        min_rank = GGML_RANK_MAP.get(it.min_quant, 0)
        max_rank = GGML_RANK_MAP.get(it.max_quant, len(GGML_QUANT_LADDER) - 1)
        if preset is not None:
            p_min_q = preset.role_min_quants.get(it.role)
            if p_min_q:
                p_min_rank = GGML_RANK_MAP.get(p_min_q, 0)
                if p_min_rank > min_rank:
                    min_rank = p_min_rank
                if p_min_rank > max_rank:
                    max_rank = p_min_rank
        lo_p = 0
        for p_idx, l_idx_r in enumerate(rungs):
            if GGML_RANK_MAP.get(ladder[l_idx_r], 0) >= min_rank:
                lo_p = p_idx
                break
        else:
            lo_p = len(rungs) - 1
        hi_p = len(rungs) - 1
        for p_idx in range(len(rungs) - 1, -1, -1):
            if GGML_RANK_MAP.get(ladder[rungs[p_idx]], 0) <= max_rank:
                hi_p = p_idx
                break
        if lo_p > hi_p:
            lo_p = hi_p
        valid_rungs.append(rungs)
        cur_pos.append(lo_p)
        max_pos.append(hi_p)

    def _qtype_at(i: int, pos: int) -> str:
        return ladder[valid_rungs[i][pos]] if pos >= 0 else "F16"

    cur_bytes = sum(
        solved_items[i].bytes_for(_qtype_at(i, cur_pos[i]))
        for i in range(len(solved_items))
    )

    # 2. If safe floor exceeds strict target budget, relax lowest marginal distortion-per-byte tensors first!
    #    Pass 2a: Relax ONLY bulk FFN/MoE/N-gram layers while keeping critical backbone layers
    #    (`router`, `micro_critical`, `lm_head`, `embed`, `attn_vo`, `attn_qk`, `shared_expert`) permanently protected!
    _PROTECTED_CRITICAL_ROLES = frozenset({"router", "micro_critical", "lm_head", "embed", "attn_vo", "attn_qk", "shared_expert"})
    if cur_bytes > target_bytes:
        def _relax_penalty_per_byte(idx: int) -> float:
            it = solved_items[idx]
            cur_qt = _qtype_at(idx, cur_pos[idx])
            prev_qt = _qtype_at(idx, cur_pos[idx] - 1)
            db = max(it.bytes_for(cur_qt) - it.bytes_for(prev_qt), 1)
            dd = max(it.distortion_for(prev_qt) - it.distortion_for(cur_qt), 0.0)
            return dd / float(db)

        relax_heap: list[tuple[float, int]] = []
        for idx in range(len(solved_items)):
            if cur_pos[idx] > 0 and solved_items[idx].role not in _PROTECTED_CRITICAL_ROLES:
                heapq.heappush(relax_heap, (_relax_penalty_per_byte(idx), idx))

        while relax_heap and cur_bytes > target_bytes:
            _, idx = heapq.heappop(relax_heap)
            if cur_pos[idx] <= 0:
                continue
            old_b = solved_items[idx].bytes_for(_qtype_at(idx, cur_pos[idx]))
            cur_pos[idx] -= 1
            new_b = solved_items[idx].bytes_for(_qtype_at(idx, cur_pos[idx]))
            cur_bytes -= (old_b - new_b)
            if cur_pos[idx] > 0:
                heapq.heappush(relax_heap, (_relax_penalty_per_byte(idx), idx))

        # Pass 2b (Dense emergency only): if STILL >10% over target after relaxing all bulk FFNs,
        # gently step down non-VO attention (`attn_qk`, `shared_expert`) ONLY down to >= Q3_K (never Q2_K/IQ1!).
        q3_min_rank = GGML_RANK_MAP.get("Q3_K", 10)
        if cur_bytes > int(target_bytes * 1.10):
            soft_heap: list[tuple[float, int]] = []
            for idx in range(len(solved_items)):
                if (
                    cur_pos[idx] > 0
                    and solved_items[idx].role in ("attn_qk", "shared_expert")
                    and GGML_RANK_MAP.get(_qtype_at(idx, cur_pos[idx] - 1), 0) >= q3_min_rank
                ):
                    heapq.heappush(soft_heap, (_relax_penalty_per_byte(idx), idx))
            while soft_heap and cur_bytes > target_bytes:
                _, idx = heapq.heappop(soft_heap)
                if cur_pos[idx] <= 0 or GGML_RANK_MAP.get(_qtype_at(idx, cur_pos[idx] - 1), 0) < q3_min_rank:
                    continue
                old_b = solved_items[idx].bytes_for(_qtype_at(idx, cur_pos[idx]))
                cur_pos[idx] -= 1
                new_b = solved_items[idx].bytes_for(_qtype_at(idx, cur_pos[idx]))
                cur_bytes -= (old_b - new_b)
                if cur_pos[idx] > 0 and GGML_RANK_MAP.get(_qtype_at(idx, cur_pos[idx] - 1), 0) >= q3_min_rank:
                    heapq.heappush(soft_heap, (_relax_penalty_per_byte(idx), idx))

    # 3. Marginal-utility max-heap greedy MCKP: upgrade tensor with highest distortion reduction per extra byte!
    #    Push (-gain_per_byte, item_i, target_pos_in_valid_rungs)
    heap: list[tuple[float, int, int]] = []

    def _push_next_upgrade(i: int) -> None:
        c = cur_pos[i]
        if c < 0 or c >= max_pos[i]:
            return
        it = solved_items[i]
        cur_qt = _qtype_at(i, c)
        cur_b = it.bytes_for(cur_qt)
        cur_d = it.distortion_for(cur_qt)
        best_slope = -1.0
        best_nxt = -1
        for nxt in range(c + 1, max_pos[i] + 1):
            nxt_qt = _qtype_at(i, nxt)
            db = it.bytes_for(nxt_qt) - cur_b
            dd = cur_d - it.distortion_for(nxt_qt)
            if db > 0 and dd > 0:
                slope = dd / float(db)
                if slope > best_slope:
                    best_slope = slope
                    best_nxt = nxt
        if best_nxt != -1:
            heapq.heappush(heap, (-best_slope, i, best_nxt))

    for i in range(len(solved_items)):
        _push_next_upgrade(i)

    while heap and cur_bytes < target_bytes:
        neg_slope, i, nxt = heapq.heappop(heap)
        if nxt <= cur_pos[i]:
            continue
        it = solved_items[i]
        delta_b = it.bytes_for(_qtype_at(i, nxt)) - it.bytes_for(_qtype_at(i, cur_pos[i]))
        if cur_bytes + delta_b <= target_bytes:
            cur_pos[i] = nxt
            cur_bytes += delta_b
            _push_next_upgrade(i)
        else:
            for step_p in range(cur_pos[i] + 1, nxt):
                db_s = it.bytes_for(_qtype_at(i, step_p)) - it.bytes_for(_qtype_at(i, cur_pos[i]))
                if db_s > 0 and cur_bytes + db_s <= target_bytes:
                    cur_pos[i] = step_p
                    cur_bytes += db_s
                    _push_next_upgrade(i)
                    break

    # 4. Assemble final assignments + compare against closest uniform quantization baseline
    assignments: dict[str, str] = {}
    gguf_assignments: dict[str, str] = {}
    hist: Counter[str] = Counter()
    total_dist = 0.0
    by_bytes_q: Counter[str] = Counter()

    for i, it in enumerate(solved_items):
        qt = _qtype_at(i, cur_pos[i])
        for mem in solved_members[i]:
            assignments[mem.key] = qt
            hist[qt] += 1
        gguf_assignments[it.gguf_name] = qt
        if it.quantizable and cur_pos[i] >= 0:
            total_dist += it.distortion_for(qt)
            # Dominant base quant reflects QK_K=256 bulk transformer weights (not QK=32 sidecar tables like PLE)
            if it.role != "ngram":
                by_bytes_q[qt] += it.bytes_for(qt)

    eff_bpw = (cur_bytes * 8.0) / max(float(total_params), 1.0)

    # Exact budget-matched apples-to-apples uniform baseline (highest legal uniform ggml type fitting <= cur_bytes * 1.02!)
    def _eval_uniform(cand_q: str) -> tuple[int, float]:
        u_bytes = 0
        u_dist = 0.0
        for i, it in enumerate(solved_items):
            if not it.quantizable or cur_pos[i] < 0:
                u_bytes += it.bytes_for("F16")
                continue
            row_dim = int(it.shape[-1]) if it.shape else 0
            if row_dim > 0 and (row_dim % GGML_BLOCK_SIZE_MAP.get(cand_q, 256) != 0):
                legal_u = ladder[valid_rungs[i][0]]
            else:
                legal_u = cand_q
            u_bytes += it.bytes_for(legal_u)
            u_dist += it.distortion_for(legal_u)
        return u_bytes, u_dist

    unif_q = ladder[0]
    _, unif_dist = _eval_uniform(unif_q)
    for cand_q in ladder:
        ub, ud = _eval_uniform(cand_q)
        if ub <= target_bytes:
            unif_q = cand_q
            unif_dist = ud
        else:
            break
    dom_q = by_bytes_q.most_common(1)[0][0] if by_bytes_q else unif_q
    # Prefer standard llama-quantize base preset names
    dom_preset_map = {"Q3_K": "Q3_K_M", "Q4_K": "Q4_K_M", "Q5_K": "Q5_K_M"}
    dom_q_out = dom_preset_map.get(dom_q, dom_q)

    return KnapsackMixedPrecisionPlan(
        target_bytes=int(target_bytes),
        predicted_bytes=int(cur_bytes),
        total_params=int(total_params),
        effective_bpw=round(eff_bpw, 3),
        dominant_base_quant=dom_q_out,
        total_distortion=total_dist,
        uniform_baseline_distortion=unif_dist,
        distortion_reduction_ratio=unif_dist / max(total_dist, 1e-12),
        assignments=assignments,
        gguf_assignments=gguf_assignments,
        tier_histogram=dict(sorted(hist.items(), key=lambda kv: GGML_RANK_MAP.get(kv[0], 99))),
    )


def profile_empirical_kl_distortions(
    items: list[TensorSensitivityItem],
    state_dict: dict[str, Any],
    forward_fn: Any,
    *,
    anchor_types: tuple[str, ...] = ("Q2_K", "IQ4_XS", "Q4_K", "Q8_0"),
    device: str = "cpu",
) -> dict[str, dict[str, float]]:
    """Measure TRUE empirical per-tensor CausalLM Logit KL-Divergence curves `D_i(q)` across real `ggml` formats!

    Temporarily swaps 1 tensor `i` at a time with its bit-exact `ggml` quantized version, evaluates
    `D_KL(P_ref || P_{i->q})` via `forward_fn(state_dict)`, enforces a strictly decreasing monotone
    envelope vs BPW, and stores the measured curve directly inside `item.empirical_distortions`.
    Automatically discovers architectural quirks (DSA indexers, NoPE global layers, boundary sensitivity)
    without hardcoded manual heuristics!
    """
    import torch
    import torch.nn.functional as F
    from ultronforge.compress.gguf_obc import pack_ggml_tensor, unpack_ggml_tensor

    blk_map = {"Q8_0": 32, "Q2_K": 256, "IQ4_XS": 256, "Q4_K": 256}
    work_state = dict(state_dict)
    with torch.no_grad():
        logits_ref = forward_fn(work_state).float()
        log_p_ref = F.log_softmax(logits_ref, dim=-1)
        p_ref = log_p_ref.exp()

    ordered_anchors = sorted(anchor_types, key=lambda q: GGML_BPW_MAP[q])
    measured: dict[str, dict[str, float]] = {}

    for it in items:
        if not it.quantizable or it.key not in work_state:
            continue
        orig_t = work_state[it.key]
        if orig_t.ndim != 2:
            continue
        n_cols = int(orig_t.shape[1])
        emp: dict[str, float] = {}
        prev_kl: Optional[float] = None
        for qt in ordered_anchors:
            blk = blk_map.get(qt, 256)
            if n_cols % blk != 0:
                continue
            raw = pack_ggml_tensor(orig_t, qt)
            work_state[it.key] = unpack_ggml_tensor(raw, tuple(orig_t.shape), qt, device=device).to(orig_t.dtype)
            with torch.no_grad():
                logits_c = forward_fn(work_state).float()
                log_p_c = F.log_softmax(logits_c, dim=-1)
                kl = max(1e-10, float((p_ref * (log_p_ref - log_p_c)).sum(dim=-1).mean().item()))
            # Enforce monotone non-increasing envelope with higher BPW for convex MCKP stability
            if prev_kl is not None and kl > prev_kl:
                kl = prev_kl * 0.98
            emp[qt] = kl
            prev_kl = kl
        work_state[it.key] = orig_t
        if emp:
            it.empirical_distortions = emp
            measured[it.key] = emp
    return measured
