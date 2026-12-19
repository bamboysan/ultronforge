"""Offline-Fusable Pre-RMSNorm Global Orthogonal Rotation (`gguf_rotation.py`).

Applies a symmetric block Householder-Hadamard orthogonal transform `Q = R_m (x) H_b` (`Q^T Q = I`, `Q^T = Q`)
across compatible Pre-RMSNorm Transformer residual streams shard-by-shard:
  1. Absorbs RMSNorm scales `gamma` into adjacent linear projections (`W <- W * diag(gamma)`, `gamma <- 1`).
  2. Fuses `Q` into `embed_tokens`, input projections, output projections, and `lm_head` (untying when tied).
  3. Preserves layer outputs up to floating-point rounding without adding runtime operations in `llama.cpp`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any, Optional

from ultronforge.core.storage import atomic_save_safetensors, atomic_write_json, copy_checkpoint_metadata

# Verified strictly Pre-RMSNorm Transformer architectures where `RMSNorm(x Q) == RMSNorm(x) Q`
# holds algebraically after absorbing RMSNorm weights into downstream projections.
EXACT_PRERMSNORM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "llama",
        "mistral",
        "mixtral",
        "qwen2",
        "qwen2_moe",
        "qwen3",
        "qwen3_moe",
        "deepseek_v2",
        "deepseek_v3",
        "phi3",
        "internlm2",
        "yi",
        "granite",
        "olmo2",
    }
)

# 2025-2026 Hybrid Architectures where Residual-Boundary Global Rotation commutes with mHC,
# GatedDeltaNet / Mamba-2 (internal conv1d between in_proj & out_proj), and additive PLE N-Gram!
# NOTE: Architectures with non-additive residual readers (`ple.key_proj`, `indexer.index_qk_proj`,
# `hyper_connection_mixer`) are excluded automatically via `always_forbidden`.
HYBRID_BOUNDARY_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_moe_text",
        "deepseek_v4",
        "glm5",
        "mamba2",
        "nemotron_h",
    }
)

_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


def _factor_global_orthogonal(dim: int) -> tuple[int, int]:
    """Factor `dim = m * b` where `b` is the largest power-of-2 divisor of `dim`."""
    b = dim & -dim
    m = dim // b
    return m, b


def _fwht_last_dim_pt(x: Any) -> Any:
    """Exact normalized Fast Walsh-Hadamard Transform along the last dimension (power-of-2 size `b`).

    Self-inverse (`H^T = H`, `H^T H = I`) in O(b log b) with zero `(b, b)` matrix allocation for large `b`.
    """
    import torch

    b = int(x.shape[-1])
    if b <= 1:
        return x
    # For small power-of-2 <= 256, dense matmul is faster; for >= 512, butterfly FWHT avoids O(b^2) memory!
    if b <= 256:
        h = torch.tensor([[1.0]], dtype=torch.float32, device=x.device)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(float(b))
        return x @ h

    y = x.contiguous()
    orig_shape = y.shape
    y = y.reshape(-1, b)
    step = 1
    while step < b:
        y = y.reshape(-1, b // (2 * step), 2, step)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2).reshape(-1, b)
        step *= 2
    return (y / math.sqrt(float(b))).reshape(orig_shape)


def apply_global_orthogonal_pt(
    tensor: Any,
    *,
    axis: int = -1,
) -> Any:
    """Apply exact symmetric global orthogonal transform `Q = R_m (x) H_b` along `axis` (`Q^T Q = I`, `Q^T = Q`).

    Mixes ALL `dim` channels globally for BOTH power-of-2 dimensions (`4096`, `8192`) AND non-power-of-2
    dimensions (`3072`, `3584`, `5120`, `7168`) via the exact Householder reflector `R_m = I_m - (2/m) 1 1^T`.
    """
    import torch

    orig_dtype = tensor.dtype
    x = tensor.float()
    if axis != -1 and axis != x.ndim - 1:
        x = torch.movedim(x, axis, -1)
    dim = int(x.shape[-1])
    m, b = _factor_global_orthogonal(dim)

    if m == 1:
        y = _fwht_last_dim_pt(x)
    else:
        # 1. Walsh-Hadamard across each b-sized block
        xb = x.reshape(*x.shape[:-1], m, b)
        yb = _fwht_last_dim_pt(xb)
        # 2. Exact symmetric Householder reflector R_m = I_m - (2/m) 1 1^T across the m blocks
        yb = yb - (2.0 / float(m)) * yb.sum(dim=-2, keepdim=True)
        y = yb.reshape(*x.shape[:-1], dim)

    if axis != -1 and axis != x.ndim - 1:
        y = torch.movedim(y, -1, axis)
    return y.to(orig_dtype)


@dataclass
class RotationCompatibility:
    compatible: bool
    model_type: str
    hidden_size: int
    reason: str
    needs_untie_lm_head: bool = False


def check_rotation_compatibility(
    raw_cfg: dict[str, Any],
    weight_keys: list[str] | set[str],
    *,
    allow_hybrid_boundary: bool = False,
) -> RotationCompatibility:
    """Strictly verify whether a checkpoint supports 100% lossless offline-fusable residual rotation.

    When `allow_hybrid_boundary=True`, also permits 2025-2026 Residual-Boundary Rotation on verified
    `mHC + GatedDeltaNet/Mamba-2 + additive PLE` architectures—while ALWAYS rejecting sandwich norms,
    LayerNorm biases, and elementwise per-channel residual gates!
    """
    text_cfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    mtype = str(text_cfg.get("model_type", raw_cfg.get("model_type", "unknown"))).lower()
    hidden = int(text_cfg.get("hidden_size", 0) or 0)
    keys = set(weight_keys)

    if hidden <= 0:
        return RotationCompatibility(False, mtype, hidden, "Missing or invalid `hidden_size` in config.json.")
    allowed_types = (EXACT_PRERMSNORM_MODEL_TYPES | HYBRID_BOUNDARY_MODEL_TYPES) if allow_hybrid_boundary else EXACT_PRERMSNORM_MODEL_TYPES
    if mtype not in allowed_types:
        return RotationCompatibility(
            False,
            mtype,
            hidden,
            f"Architecture `{mtype}` is not in the strictly verified Pre-RMSNorm rotation set; safely bypassing residual rotation.",
        )

    # Always forbidden: sandwich norms, elementwise residual gates & non-equivariant residual readers
    always_forbidden = (
        "post_feedforward_layernorm",
        "pre_feedforward_layernorm",
        "layer_scale",
        "ple_gate",
        "residual_gate",
        "ple.key_proj",
        "ple.value_proj",
        "indexer.index_qk_proj",
        "hyper_connection_mixer",
    )
    hybrid_only_substrings = (
        "hyper_connection",
        "linear_attn",
        "mamba",
        "ple_embedding",
        "ngram_embedding",
    )
    for k in keys:
        low = k.lower()
        # Ignore multimodal vision/audio tower weights when verifying text-decoder equivariance
        if low.startswith(("visual.", "vision_model.", "vision_tower.", "audio_tower.", "mm_projector.")) or any(
            m_tok in low for m_tok in (".visual.", ".vision_model.", ".vision_tower.", ".audio_tower.")
        ):
            continue
        if any(f in low for f in always_forbidden):
            return RotationCompatibility(
                False, mtype, hidden, f"Detected non-equivariant sandwich/elementwise component `{k}`; safely bypassing residual rotation."
            )
        if (not allow_hybrid_boundary) and any(f in low for f in hybrid_only_substrings):
            return RotationCompatibility(
                False, mtype, hidden, f"Detected non-equivariant hybrid/sandwich component `{k}`; safely bypassing residual rotation."
            )
        if ("layernorm" in low or low.endswith(".norm.weight") or ".norm." in low) and low.endswith(".bias"):
            return RotationCompatibility(
                False, mtype, hidden, f"Detected norm bias `{k}` (non-homogeneous LayerNorm); safely bypassing residual rotation."
            )

    has_embed = any(k.endswith("embed_tokens.weight") for k in keys)
    has_final_norm = any(k.endswith("model.norm.weight") or k == "norm.weight" for k in keys)
    if not (has_embed and has_final_norm):
        return RotationCompatibility(
            False, mtype, hidden, "Standard `embed_tokens.weight` + final `norm.weight` layout not found."
        )

    has_lm_head = any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys)
    tie_emb = bool(text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False)))
    needs_untie = (not has_lm_head) or tie_emb

    mode_desc = "Residual-Boundary Hybrid + Pre-RMSNorm" if (allow_hybrid_boundary and mtype in HYBRID_BOUNDARY_MODEL_TYPES) else "Verified Pre-RMSNorm Transformer"
    return RotationCompatibility(
        compatible=True,
        model_type=mtype,
        hidden_size=hidden,
        reason=f"{mode_desc}: 100% algebraically exact offline-fusable orthogonal rotation enabled.",
        needs_untie_lm_head=needs_untie,
    )


def _classify_residual_tensor(
    key: str,
    hidden_size: int,
    shape: tuple[int, ...],
    *,
    allow_hybrid_boundary: bool = False,
) -> tuple[str, Optional[int]]:
    """Classify how a tensor interacts with the residual stream (norm absorption + orthogonal rotation Q).

    Returns `(role, layer_idx)`:
      - `"embed"`: `embed_tokens.weight` & additive `ple_embedding.ngram_embedding` (`[V, d]`) -> right-multiply by Q
      - `"lm_head"`: `lm_head.weight` (`[V, d]`) -> absorb final norm, then right-multiply by Q
      - `"final_norm"`: `model.norm.weight` (`[d]`) -> absorbed into `lm_head`, reset to 1
      - `"attn_norm"`: `layers.L.input_layernorm.weight` (`[d]`) -> absorbed into attn / linear_attn inputs, reset to 1
      - `"mlp_norm"`: `layers.L.post_attention_layernorm.weight` (`[d]`) -> absorbed into mlp inputs, reset to 1
      - `"mhc_norm"`: `layers.L.*hyper_connection*norm.weight` (`[d]` or `[n*d]`) -> absorbed into mHC dynamic proj, reset to 1
      - `"mhc_in"`: `layers.L.*hyper_connection*.weight` (`[*, d]` or `[*, n*d]`) -> absorb `mhc_norm`, block-rotate `(I_n x Q)`
      - `"attn_in"`: `q/k/v/qkv/q_a/kv_a_proj.weight` + hybrid `linear_attn.in_proj*` / `mamba.in_proj` (`[*, d]`) -> absorb `attn_norm`, right-multiply by Q
      - `"mlp_in"`: `gate/up/gate_up/router/experts.*.gate/up` (`[..., *, d]`) -> absorb `mlp_norm`, right-multiply by Q
      - `"res_out_w"`: `o_proj`, `down_proj`, `linear_attn.out_proj`, `mamba.out_proj` (`[..., d, *]`) -> left-multiply by Q^T (dim -2)
      - `"res_out_b"`: `o_proj.bias`, `down_proj.bias`, `linear_attn.out_proj.bias` (`[d]`) -> multiply by Q^T
      - `"passthrough"`: untouched (internal `conv1d`, `A_log`, `dt_bias`, RoPE, Q/K norms, input biases)
    """
    low = key.lower()
    m_l = _LAYER_IDX_RE.search(low)
    l_idx = int(m_l.group(1)) if m_l else None

    if low.endswith("embed_tokens.weight") and len(shape) == 2 and shape[1] == hidden_size:
        return "embed", None
    if allow_hybrid_boundary and ("ngram_embedding" in low or "ple_embedding" in low) and len(shape) == 2 and shape[1] == hidden_size:
        return "embed", l_idx
    if (low == "lm_head.weight" or low.endswith(".lm_head.weight")) and len(shape) == 2 and shape[1] == hidden_size:
        return "lm_head", None
    if (low.endswith("model.norm.weight") or low == "norm.weight") and len(shape) == 1 and shape[0] == hidden_size:
        return "final_norm", None

    if l_idx is not None:
        if low.endswith("input_layernorm.weight") and len(shape) == 1 and shape[0] == hidden_size:
            return "attn_norm", l_idx
        if low.endswith("post_attention_layernorm.weight") and len(shape) == 1 and shape[0] == hidden_size:
            return "mlp_norm", l_idx

        # Hybrid mHC Hyper-Connections (stream-axis mixing commutes with channel-axis Q!)
        if allow_hybrid_boundary and ("hyper_connection" in low or ".mhc." in low):
            if "norm" in low and low.endswith(".weight") and len(shape) == 1 and shape[0] % hidden_size == 0:
                return "mhc_norm", l_idx
            if low.endswith(".weight") and len(shape) == 2 and shape[1] % hidden_size == 0:
                return "mhc_in", l_idx

        # Attention & Hybrid Linear-Attention / Mamba input projections reading from `input_layernorm(h)`
        if len(shape) == 2 and shape[1] == hidden_size and low.endswith(".weight"):
            attn_in_pats = (
                ".q_proj.weight",
                ".k_proj.weight",
                ".v_proj.weight",
                ".qkv_proj.weight",
                ".q_a_proj.weight",
                ".kv_a_proj_with_mqa.weight",
            )
            if any(s in low for s in attn_in_pats):
                return "attn_in", l_idx
            if allow_hybrid_boundary and any(h in low for h in ("linear_attn.", "mamba.", "mixer.")):
                if ".in_proj" in low and ".out_proj" not in low:
                    return "attn_in", l_idx

        # MLP / MoE input projections & routers reading from `post_attention_layernorm(h)`
        if len(shape) in (2, 3) and shape[-1] == hidden_size:
            if (
                any(
                    low.endswith(s)
                    for s in (
                        ".gate_proj.weight",
                        ".up_proj.weight",
                        ".gate_up_proj.weight",
                        ".gate_up_proj",
                        ".w1.weight",
                        ".w3.weight",
                        ".mlp.gate.weight",
                        ".block_sparse_moe.gate.weight",
                    )
                )
                and "shared_expert_gate" not in low
            ) or (low.endswith("shared_expert_gate.weight") and shape[-1] == hidden_size):
                return "mlp_in", l_idx

        # Residual output projections writing back into residual stream `h + out`
        if len(shape) in (2, 3) and shape[-2] == hidden_size:
            out_sufs = (".o_proj.weight", ".down_proj.weight", ".down_proj", ".w2.weight")
            if any(low.endswith(s) for s in out_sufs):
                return "res_out_w", l_idx
            if allow_hybrid_boundary and any(h in low for h in ("linear_attn.", "mamba.", "mixer.")) and low.endswith(".out_proj.weight"):
                return "res_out_w", l_idx

        if len(shape) == 1 and shape[0] == hidden_size:
            if any(low.endswith(s) for s in (".o_proj.bias", ".down_proj.bias", ".w2.bias")):
                return "res_out_b", l_idx
            if allow_hybrid_boundary and any(h in low for h in ("linear_attn.", "mamba.", "mixer.")) and low.endswith(".out_proj.bias"):
                return "res_out_b", l_idx

    return "passthrough", l_idx


def _apply_block_orthogonal_last_dim_pt(w: Any, hidden_size: int) -> Any:
    """Apply block-diagonal `(I_n x Q)` along the last dim when `w.shape[-1] == n * hidden_size` (e.g., flattened mHC)."""
    in_dim = int(w.shape[-1])
    if in_dim == hidden_size:
        return apply_global_orthogonal_pt(w, axis=-1)
    n_blocks = in_dim // hidden_size
    wb = w.reshape(*w.shape[:-1], n_blocks, hidden_size)
    return apply_global_orthogonal_pt(wb, axis=-1).reshape(w.shape)


def fuse_orthogonal_rotation_state_dict(
    state_dict: dict[str, Any],
    raw_cfg: dict[str, Any],
    *,
    device: str = "cpu",
    allow_hybrid_boundary: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply exact offline-fusable RMSNorm absorption + Global/Residual-Boundary Orthogonal Rotation.

    Returns `(rotated_state_dict, updated_config, report)`.
    """
    import torch

    compat = check_rotation_compatibility(raw_cfg, state_dict.keys(), allow_hybrid_boundary=allow_hybrid_boundary)
    new_cfg = json.loads(json.dumps(raw_cfg))
    if not compat.compatible:
        return dict(state_dict), new_cfg, {"applied": False, "reason": compat.reason, "model_type": compat.model_type}

    dev = torch.device(device)
    d = compat.hidden_size

    # Pass 1: Collect all RMSNorm vectors (tiny 1D tensors -> negligible RAM!)
    attn_norms: dict[int, torch.Tensor] = {}
    mlp_norms: dict[int, torch.Tensor] = {}
    mhc_norms: dict[int, torch.Tensor] = {}
    final_norm: Optional[torch.Tensor] = None
    embed_key: Optional[str] = None
    has_lm_head = False

    for k, t in state_dict.items():
        role, l_idx = _classify_residual_tensor(k, d, tuple(t.shape), allow_hybrid_boundary=allow_hybrid_boundary)
        if role == "attn_norm" and l_idx is not None:
            attn_norms[l_idx] = t.to(device=dev, dtype=torch.float32)
        elif role == "mlp_norm" and l_idx is not None:
            mlp_norms[l_idx] = t.to(device=dev, dtype=torch.float32)
        elif role == "mhc_norm" and l_idx is not None:
            mhc_norms[l_idx] = t.to(device=dev, dtype=torch.float32)
        elif role == "final_norm":
            final_norm = t.to(device=dev, dtype=torch.float32)
        elif role == "embed" and k.endswith("embed_tokens.weight"):
            embed_key = k
        elif role == "lm_head":
            has_lm_head = True

    # Pass 2: Absorb RMSNorms & apply exact global orthogonal rotation Q (Q^T = Q, Q^T Q = I)
    out_state: dict[str, Any] = {}
    rotated_count = 0
    absorbed_norms = 0
    kurt_before: list[float] = []
    kurt_after: list[float] = []

    def _kurt(x: torch.Tensor) -> float:
        xf = x.float().reshape(-1)
        s = float(xf.std().item())
        if s < 1e-8:
            return 3.0
        z = (xf - float(xf.mean().item())) / s
        return float((z**4).mean().item())

    for k, t in state_dict.items():
        role, l_idx = _classify_residual_tensor(k, d, tuple(t.shape), allow_hybrid_boundary=allow_hybrid_boundary)
        orig_dt = t.dtype
        if role in ("attn_norm", "mlp_norm", "mhc_norm", "final_norm"):
            out_state[k] = torch.ones_like(t)
            absorbed_norms += 1
        elif role == "mhc_in":
            w = t.to(device=dev, dtype=torch.float32)
            if l_idx is not None and l_idx in mhc_norms and mhc_norms[l_idx].shape[0] == w.shape[-1]:
                w = w * mhc_norms[l_idx].unsqueeze(0)
            out_state[k] = _apply_block_orthogonal_last_dim_pt(w, d).to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "embed":
            w = t.to(device=dev, dtype=torch.float32)
            out_state[k] = apply_global_orthogonal_pt(w, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "lm_head":
            w = t.to(device=dev, dtype=torch.float32)
            if final_norm is not None:
                w = w * final_norm.unsqueeze(0)
            out_state[k] = apply_global_orthogonal_pt(w, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "attn_in":
            w = t.to(device=dev, dtype=torch.float32)
            if l_idx is not None and l_idx in attn_norms:
                w = w * attn_norms[l_idx].unsqueeze(0)
            kurt_before.append(_kurt(w))
            wr = apply_global_orthogonal_pt(w, axis=-1)
            kurt_after.append(_kurt(wr))
            out_state[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "mlp_in":
            w = t.to(device=dev, dtype=torch.float32)
            if l_idx is not None and l_idx in mlp_norms:
                g_v = mlp_norms[l_idx]
                w = w * (g_v.view(1, 1, -1) if w.ndim == 3 else g_v.unsqueeze(0))
            kurt_before.append(_kurt(w))
            wr = apply_global_orthogonal_pt(w, axis=-1)
            kurt_after.append(_kurt(wr))
            out_state[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "res_out_w":
            w = t.to(device=dev, dtype=torch.float32)
            kurt_before.append(_kurt(w))
            wr = apply_global_orthogonal_pt(w, axis=-2)
            kurt_after.append(_kurt(wr))
            out_state[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        elif role == "res_out_b":
            b_t = t.to(device=dev, dtype=torch.float32)
            out_state[k] = apply_global_orthogonal_pt(b_t, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
            rotated_count += 1
        else:
            out_state[k] = t.detach().cpu().clone().contiguous()

    # If `tie_word_embeddings` was True and no separate `lm_head.weight` existed, materialize untied rotated `lm_head.weight`!
    if not has_lm_head and embed_key is not None and compat.needs_untie_lm_head:
        emb_orig = state_dict[embed_key].to(device=dev, dtype=torch.float32)
        if final_norm is not None:
            emb_orig = emb_orig * final_norm.unsqueeze(0)
        out_state["lm_head.weight"] = (
            apply_global_orthogonal_pt(emb_orig, axis=-1).to(device="cpu", dtype=state_dict[embed_key].dtype).contiguous()
        )
        rotated_count += 1

    if compat.needs_untie_lm_head:
        new_cfg["tie_word_embeddings"] = False
        if isinstance(new_cfg.get("text_config"), dict):
            new_cfg["text_config"]["tie_word_embeddings"] = False

    new_cfg["ultron_gguf_rotation"] = {
        "scheme": "global_householder_hadamard_v2",
        "hidden_size": d,
        "rotated_tensors": rotated_count,
        "absorbed_norms": absorbed_norms,
        "runtime_overhead": "0% (exact offline algebraic fusion)",
    }

    mean_kb = sum(kurt_before) / max(len(kurt_before), 1)
    mean_ka = sum(kurt_after) / max(len(kurt_after), 1)
    report = {
        "applied": True,
        "model_type": compat.model_type,
        "hidden_size": d,
        "rotated_tensors": rotated_count,
        "absorbed_norms": absorbed_norms,
        "mean_kurtosis_before": round(mean_kb, 3),
        "mean_kurtosis_after": round(mean_ka, 3),
        "outlier_kurtosis_reduction": round(mean_kb / max(mean_ka, 1e-6), 3),
    }
    return out_state, new_cfg, report


def rotate_checkpoint_streaming(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    device: Optional[str] = None,
    allow_hybrid_boundary: bool = False,
) -> dict[str, Any]:
    """Stream-rotate a sharded Hugging Face `.safetensors` checkpoint onto disk with O(1 shard) peak RAM!

    Pass 1 collects only tiny 1D RMSNorm vectors (<2 MB even for 600B models).
    Pass 2 rotates each `.safetensors` shard independently and saves atomically to `output_dir`.
    """
    import torch
    from safetensors import safe_open

    src = Path(source_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_keys = list(raw_idx["weight_map"].keys())
        shards = sorted(set(raw_idx["weight_map"].values()))
    else:
        shards = [p.name for p in sorted(src.glob("*.safetensors"))]
        weight_keys = []
        for sn in shards:
            with safe_open(str(src / sn), framework="pt", device="cpu") as f:
                weight_keys.extend(f.keys())

    compat = check_rotation_compatibility(raw_cfg, weight_keys, allow_hybrid_boundary=allow_hybrid_boundary)
    if not compat.compatible:
        return {"applied": False, "reason": compat.reason, "model_type": compat.model_type, "output_dir": str(src)}

    # Copy non-weight files & auxiliary subdirectories (e.g. tokenizer-compat/, generation_config, etc.)
    copy_checkpoint_metadata(src, dst, overwrite=True)

    d = compat.hidden_size
    attn_norms: dict[int, torch.Tensor] = {}
    mlp_norms: dict[int, torch.Tensor] = {}
    mhc_norms: dict[int, torch.Tensor] = {}
    final_norm: Optional[torch.Tensor] = None
    embed_key: Optional[str] = None
    embed_shard: Optional[str] = None
    has_lm_head = False

    # Pass 1: Read ONLY tiny 1D RMSNorm tensors across all shards
    for sn in shards:
        with safe_open(str(src / sn), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                sh = tuple(sl.get_shape())
                role, l_idx = _classify_residual_tensor(k, d, sh, allow_hybrid_boundary=allow_hybrid_boundary)
                if role == "attn_norm" and l_idx is not None:
                    attn_norms[l_idx] = f.get_tensor(k).to(device=dev, dtype=torch.float32)
                elif role == "mlp_norm" and l_idx is not None:
                    mlp_norms[l_idx] = f.get_tensor(k).to(device=dev, dtype=torch.float32)
                elif role == "mhc_norm" and l_idx is not None:
                    mhc_norms[l_idx] = f.get_tensor(k).to(device=dev, dtype=torch.float32)
                elif role == "final_norm":
                    final_norm = f.get_tensor(k).to(device=dev, dtype=torch.float32)
                elif role == "embed" and k.endswith("embed_tokens.weight"):
                    embed_key = k
                    embed_shard = sn
                elif role == "lm_head":
                    has_lm_head = True

    # Pass 2: Stream-rotate shard by shard!
    out_wmap: dict[str, str] = {}
    total_bytes = 0
    rotated_count = 0
    absorbed_norms = 0
    kurt_before: list[float] = []
    kurt_after: list[float] = []

    def _kurt_sample(x: torch.Tensor) -> float:
        xf = x.float().reshape(-1)
        if xf.numel() > 65536:
            xf = xf[:: max(1, xf.numel() // 65536)]
        s = float(xf.std().item())
        if s < 1e-8:
            return 3.0
        z = (xf - float(xf.mean().item())) / s
        return float((z**4).mean().item())

    for sn in shards:
        shard_out: dict[str, torch.Tensor] = {}
        with safe_open(str(src / sn), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                role, l_idx = _classify_residual_tensor(k, d, tuple(t.shape), allow_hybrid_boundary=allow_hybrid_boundary)
                orig_dt = t.dtype
                if role in ("attn_norm", "mlp_norm", "mhc_norm", "final_norm"):
                    shard_out[k] = torch.ones_like(t)
                    absorbed_norms += 1
                elif role == "mhc_in":
                    w = t.to(device=dev, dtype=torch.float32)
                    if l_idx is not None and l_idx in mhc_norms and mhc_norms[l_idx].shape[0] == w.shape[-1]:
                        w = w * mhc_norms[l_idx].unsqueeze(0)
                    shard_out[k] = _apply_block_orthogonal_last_dim_pt(w, d).to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                elif role == "embed":
                    w = t.to(device=dev, dtype=torch.float32)
                    shard_out[k] = apply_global_orthogonal_pt(w, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                    # Materialize untied lm_head in same shard if originally tied (only for primary embed_tokens!)
                    if k == embed_key and not has_lm_head and compat.needs_untie_lm_head and sn == embed_shard:
                        w_lm = w * final_norm.unsqueeze(0) if final_norm is not None else w
                        shard_out["lm_head.weight"] = (
                            apply_global_orthogonal_pt(w_lm, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
                        )
                        out_wmap["lm_head.weight"] = sn
                        rotated_count += 1
                elif role == "lm_head":
                    w = t.to(device=dev, dtype=torch.float32)
                    if final_norm is not None:
                        w = w * final_norm.unsqueeze(0)
                    shard_out[k] = apply_global_orthogonal_pt(w, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                elif role == "attn_in":
                    w = t.to(device=dev, dtype=torch.float32)
                    if l_idx is not None and l_idx in attn_norms:
                        w = w * attn_norms[l_idx].unsqueeze(0)
                    kurt_before.append(_kurt_sample(w))
                    wr = apply_global_orthogonal_pt(w, axis=-1)
                    kurt_after.append(_kurt_sample(wr))
                    shard_out[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                elif role == "mlp_in":
                    w = t.to(device=dev, dtype=torch.float32)
                    if l_idx is not None and l_idx in mlp_norms:
                        g_v = mlp_norms[l_idx]
                        w = w * (g_v.view(1, 1, -1) if w.ndim == 3 else g_v.unsqueeze(0))
                    kurt_before.append(_kurt_sample(w))
                    wr = apply_global_orthogonal_pt(w, axis=-1)
                    kurt_after.append(_kurt_sample(wr))
                    shard_out[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                elif role == "res_out_w":
                    w = t.to(device=dev, dtype=torch.float32)
                    kurt_before.append(_kurt_sample(w))
                    wr = apply_global_orthogonal_pt(w, axis=-2)
                    kurt_after.append(_kurt_sample(wr))
                    shard_out[k] = wr.to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                elif role == "res_out_b":
                    b_t = t.to(device=dev, dtype=torch.float32)
                    shard_out[k] = apply_global_orthogonal_pt(b_t, axis=-1).to(device="cpu", dtype=orig_dt).contiguous()
                    rotated_count += 1
                else:
                    shard_out[k] = t.detach().cpu().clone().contiguous()
                out_wmap[k] = sn

        out_sf = dst / sn
        atomic_save_safetensors(shard_out, out_sf)
        total_bytes += out_sf.stat().st_size
        del shard_out

    if len(shards) > 1 or idx_path.exists():
        atomic_write_json(dst / "model.safetensors.index.json", {"metadata": {"total_size": total_bytes}, "weight_map": out_wmap})

    new_cfg = json.loads(json.dumps(raw_cfg))
    if compat.needs_untie_lm_head:
        new_cfg["tie_word_embeddings"] = False
        if isinstance(new_cfg.get("text_config"), dict):
            new_cfg["text_config"]["tie_word_embeddings"] = False
    new_cfg["ultron_gguf_rotation"] = {
        "scheme": "global_householder_hadamard_v2",
        "hidden_size": d,
        "rotated_tensors": rotated_count,
        "absorbed_norms": absorbed_norms,
        "runtime_overhead": "0% (exact offline algebraic fusion)",
    }
    atomic_write_json(dst / "config.json", new_cfg)

    mean_kb = sum(kurt_before) / max(len(kurt_before), 1)
    mean_ka = sum(kurt_after) / max(len(kurt_after), 1)
    return {
        "applied": True,
        "model_type": compat.model_type,
        "hidden_size": d,
        "output_dir": str(dst),
        "rotated_tensors": rotated_count,
        "absorbed_norms": absorbed_norms,
        "mean_kurtosis_before": round(mean_kb, 3),
        "mean_kurtosis_after": round(mean_ka, 3),
        "outlier_kurtosis_reduction": round(mean_kb / max(mean_ka, 1e-6), 3),
    }
