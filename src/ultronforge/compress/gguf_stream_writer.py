"""HYPERION-GGUF Fase 4 — Direct-to-GGUF v3 Zero-Intermediate Streaming Compiler.

Eliminates the massive intermediate BF16/Q8_0 `.gguf` disk bottleneck (`convert_hf_to_gguf.py`
doubling disk usage to 140 GB–1.3 TB!) by compiling Hugging Face `safetensors` checkpoints
DIRECTLY into a 100% spec-compliant GGUF v3 binary file layer-by-layer:

  - **Pass A (0 GB Weight RAM)**: Inspects safetensors headers + `config.json` + `tokenizer.json`,
    solves KL-Knapsack mixed precision over native direct-GGML formats (`Q2_K`, `IQ4_XS`, `Q4_K`,
    `Q6_K`, `Q8_0`, `F16`, `F32`), precomputes exact 32-byte aligned offsets, and emits the full
    GGUF v3 header + tensor directory once.
  - **Pass B (`O(1 layer)` Peak RAM, Crash-Safe Per-Layer Resume)**: Streams one Transformer layer
    at a time, runs Coupled BRECQ + Sub-Block Cholesky OBC + Exact DCD + Scale Self-Distillation,
    writes binary `ggml` payloads directly to their exact final offsets inside the `.gguf` file,
    and commits each completed layer to `direct_gguf_resume.json`.
  - **Pass C (Optional Fase 4 `HYPERION-JSD-CG` Polish)**: Applies On-Policy Zero-DC Coupled Gain
    + FP32 `RMSNorm` JSD Distillation directly in-place on the compiled `.gguf` file (0 extra bytes!).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Optional

from ultronforge.compress.gguf_brecq import (
    quantize_coupled_attention_ggml,
    quantize_coupled_swiglu_ggml,
)
from ultronforge.compress.gguf_knapsack import (
    hf_key_to_gguf_name,
    profile_checkpoint_for_knapsack,
    solve_knapsack_mixed_precision,
)
from ultronforge.compress.gguf_obc import (
    GGML_ID_TO_NAME,
    GGML_NAME_TO_ID,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    ggml_tensor_byte_size,
    inspect_gguf_tensors,
    pack_ggml_tensor,
    quantize_obc_ggml,
)
from ultronforge.core.storage import atomic_write_json, verify_gguf_file

# GGUF v3 Metadata Value Type IDs (from llama.cpp/ggml/include/gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

DIRECT_GGML_TYPES: tuple[str, ...] = ("Q2_K", "IQ4_NL", "IQ4_XS", "Q4_K", "Q6_K", "Q8_0")
_BLOCK_DIVISOR: dict[int, int] = {
    GGML_TYPE_F32: 1,
    GGML_TYPE_F16: 1,
    GGML_TYPE_Q8_0: 32,
    GGML_TYPE_Q6_K: 256,
    GGML_TYPE_Q4_K: 256,
    GGML_TYPE_IQ4_NL: 32,
    GGML_TYPE_IQ4_XS: 256,
    GGML_TYPE_Q2_K: 256,
}

_HF_MODEL_TYPE_TO_GGUF_ARCH: dict[str, str] = {
    "llama": "llama",
    "mistral": "llama",
    "mixtral": "llama",
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_next": "qwen3next",
    "qwen4_moe": "qwen3moe",
    "qwen4_moe_text": "qwen3moe",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "phi3": "phi3",
    "glm4": "chatglm",
    "glm4_moe": "glm4moe",
}


@dataclass(frozen=True)
class GGUFValue:
    """Explicitly typed GGUF v3 metadata value (supports all scalars, strings & typed arrays)."""

    vtype: int
    value: Any
    elem_type: Optional[int] = None


def _enc_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_gguf_scalar(vtype: int, val: Any) -> bytes:
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(val))
    if vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", int(val))
    if vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(val))
    if vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", int(val))
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if bool(val) else 0)
    if vtype == GGUF_TYPE_STRING:
        return _enc_gguf_str(str(val))
    if vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(val))
    if vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", int(val))
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported GGUF scalar type id={vtype}")


def _write_gguf_kv(f: Any, key: str, raw_val: Any) -> None:
    f.write(_enc_gguf_str(key))
    if isinstance(raw_val, GGUFValue):
        f.write(struct.pack("<I", raw_val.vtype))
        if raw_val.vtype == GGUF_TYPE_ARRAY:
            if raw_val.elem_type is None:
                raise ValueError(f"GGUF ARRAY value for '{key}' must specify elem_type")
            seq = list(raw_val.value)
            f.write(struct.pack("<IQ", int(raw_val.elem_type), len(seq)))
            for item in seq:
                f.write(_encode_gguf_scalar(raw_val.elem_type, item))
        else:
            f.write(_encode_gguf_scalar(raw_val.vtype, raw_val.value))
        return

    if isinstance(raw_val, bool):
        f.write(struct.pack("<IB", GGUF_TYPE_BOOL, 1 if raw_val else 0))
    elif isinstance(raw_val, int):
        if raw_val < 0:
            f.write(struct.pack("<Ii", GGUF_TYPE_INT32, raw_val))
        else:
            f.write(struct.pack("<II", GGUF_TYPE_UINT32, raw_val))
    elif isinstance(raw_val, float):
        f.write(struct.pack("<If", GGUF_TYPE_FLOAT32, raw_val))
    elif isinstance(raw_val, (list, tuple)):
        if not raw_val or isinstance(raw_val[0], str):
            et = GGUF_TYPE_STRING
        elif isinstance(raw_val[0], float):
            et = GGUF_TYPE_FLOAT32
        else:
            et = GGUF_TYPE_INT32
        f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, et, len(raw_val)))
        for item in raw_val:
            f.write(_encode_gguf_scalar(et, item))
    else:
        f.write(struct.pack("<I", GGUF_TYPE_STRING))
        f.write(_enc_gguf_str(str(raw_val)))


def build_gguf_metadata_from_hf(
    source_dir: str | Path,
    *,
    model_name: Optional[str] = None,
    file_type: int = 15,  # LLAMA_FTYPE_MOSTLY_Q4_K_M default
    alignment: int = 32,
) -> dict[str, Any]:
    """Build spec-compliant GGUF v3 metadata dictionary directly from HF `config.json` & `tokenizer.json`."""
    src = Path(source_dir)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    tcfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg

    mtype = str(tcfg.get("model_type") or raw_cfg.get("model_type") or "llama").lower()
    arch = _HF_MODEL_TYPE_TO_GGUF_ARCH.get(mtype, "llama")
    name = model_name or src.name

    hidden = int(tcfg.get("hidden_size", 256) or 256)
    inter = int(tcfg.get("intermediate_size", hidden * 2) or hidden * 2)
    n_layers = int(tcfg.get("num_hidden_layers", 1) or 1)
    n_heads = int(tcfg.get("num_attention_heads", 4) or 4)
    n_kv = int(tcfg.get("num_key_value_heads", n_heads) or n_heads)
    ctx_len = int(tcfg.get("max_position_embeddings", 4096) or 4096)
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-6) or 1e-6)
    rope_theta = float(tcfg.get("rope_theta", 10000.0) or 10000.0)
    vocab_sz = int(tcfg.get("vocab_size", 0) or 0)
    head_dim = int(tcfg.get("head_dim", hidden // max(n_heads, 1)) or (hidden // max(n_heads, 1)))

    meta: dict[str, Any] = {
        "general.architecture": arch,
        "general.name": str(name),
        "general.alignment": GGUFValue(GGUF_TYPE_UINT32, int(alignment)),
        "general.file_type": GGUFValue(GGUF_TYPE_UINT32, int(file_type)),
        "general.quantization_version": GGUFValue(GGUF_TYPE_UINT32, 2),
        f"{arch}.context_length": GGUFValue(GGUF_TYPE_UINT32, ctx_len),
        f"{arch}.embedding_length": GGUFValue(GGUF_TYPE_UINT32, hidden),
        f"{arch}.block_count": GGUFValue(GGUF_TYPE_UINT32, n_layers),
        f"{arch}.feed_forward_length": GGUFValue(GGUF_TYPE_UINT32, inter),
        f"{arch}.attention.head_count": GGUFValue(GGUF_TYPE_UINT32, n_heads),
        f"{arch}.attention.head_count_kv": GGUFValue(GGUF_TYPE_UINT32, n_kv),
        f"{arch}.attention.layer_norm_rms_epsilon": GGUFValue(GGUF_TYPE_FLOAT32, rms_eps),
        f"{arch}.rope.freq_base": GGUFValue(GGUF_TYPE_FLOAT32, rope_theta),
        f"{arch}.rope.dimension_count": GGUFValue(GGUF_TYPE_UINT32, head_dim),
    }
    if vocab_sz > 0:
        meta[f"{arch}.vocab_size"] = GGUFValue(GGUF_TYPE_UINT32, vocab_sz)

    n_exp = int(tcfg.get("num_local_experts") or tcfg.get("num_experts") or tcfg.get("n_routed_experts") or 0)
    n_act = int(tcfg.get("num_experts_per_tok") or tcfg.get("num_selected_experts") or 0)
    if n_exp > 0:
        meta[f"{arch}.expert_count"] = GGUFValue(GGUF_TYPE_UINT32, n_exp)
    if n_act > 0:
        meta[f"{arch}.expert_used_count"] = GGUFValue(GGUF_TYPE_UINT32, n_act)

    # Extract tokenizer metadata if `tokenizer.json` / `tokenizer_config.json` are present
    tok_json_p = src / "tokenizer.json"
    if tok_json_p.exists():
        try:
            tj = json.loads(tok_json_p.read_text(encoding="utf-8"))
            model_obj = tj.get("model", {}) if isinstance(tj, dict) else {}
            vocab_map = model_obj.get("vocab")
            if isinstance(vocab_map, dict) and vocab_map:
                max_id = max(int(v) for v in vocab_map.values())
                tok_list = [""] * (max_id + 1)
                for tok_s, tid in vocab_map.items():
                    tok_list[int(tid)] = str(tok_s)
                meta["tokenizer.ggml.model"] = "gpt2" if str(model_obj.get("type", "")).lower() == "bpe" else "llama"
                meta["tokenizer.ggml.tokens"] = GGUFValue(GGUF_TYPE_ARRAY, tok_list, elem_type=GGUF_TYPE_STRING)
                merges = model_obj.get("merges")
                if isinstance(merges, list) and merges:
                    m_strs = [m if isinstance(m, str) else " ".join(m) for m in merges]
                    meta["tokenizer.ggml.merges"] = GGUFValue(GGUF_TYPE_ARRAY, m_strs, elem_type=GGUF_TYPE_STRING)
        except Exception:
            pass

    tok_cfg_p = src / "tokenizer_config.json"
    if tok_cfg_p.exists():
        try:
            tc = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
            if isinstance(tc.get("chat_template"), str):
                meta["tokenizer.chat_template"] = tc["chat_template"]
        except Exception:
            pass
    for k_cfg, k_gguf in (
        ("bos_token_id", "tokenizer.ggml.bos_token_id"),
        ("eos_token_id", "tokenizer.ggml.eos_token_id"),
        ("pad_token_id", "tokenizer.ggml.padding_token_id"),
    ):
        v = tcfg.get(k_cfg, raw_cfg.get(k_cfg))
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, int) and v >= 0:
            meta[k_gguf] = GGUFValue(GGUF_TYPE_UINT32, int(v))

    return meta


@dataclass(frozen=True)
class PlannedGGUFTensor:
    hf_key: str
    gguf_name: str
    pytorch_shape: tuple[int, ...]
    gguf_dims: tuple[int, ...]  # reversed order (ne[0] = cols/innermost) per GGUF spec
    ggml_type: int
    nbytes: int
    rel_offset: int
    abs_offset: int = 0


class DirectGGUFStreamingWriter:
    """Zero-Intermediate GGUF v3 Streaming Writer (`O(1)` weight RAM, deterministic aligned offsets!).

    Writes the complete GGUF v3 header + tensor directory first with precomputed 32-byte aligned
    offsets, then streams individual quantized tensor payloads directly to their final offsets on disk.
    """

    def __init__(
        self,
        output_path: str | Path,
        metadata: dict[str, Any],
        tensor_specs: list[tuple[str, str, tuple[int, ...], int]],
        *,
        alignment: int = 32,
        resume: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.alignment = int(alignment)
        self.metadata = dict(metadata)
        self.metadata["general.alignment"] = GGUFValue(GGUF_TYPE_UINT32, self.alignment)
        self.plans: dict[str, PlannedGGUFTensor] = {}
        self.data_start: int = 0

        rel_off = 0
        ordered: list[PlannedGGUFTensor] = []
        for hf_key, gname, pt_shape, gtype in tensor_specs:
            g_dims = tuple(int(d) for d in reversed(pt_shape))
            nb = ggml_tensor_byte_size(g_dims, gtype)
            ordered.append(
                PlannedGGUFTensor(
                    hf_key=hf_key,
                    gguf_name=gname,
                    pytorch_shape=tuple(int(d) for d in pt_shape),
                    gguf_dims=g_dims,
                    ggml_type=int(gtype),
                    nbytes=nb,
                    rel_offset=rel_off,
                )
            )
            pad = (-nb) % self.alignment
            rel_off += nb + pad
        self.total_payload_bytes = rel_off

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        can_resume = resume and self.output_path.exists() and self.output_path.stat().st_size > 32
        if can_resume:
            try:
                ds, ex = inspect_gguf_tensors(self.output_path)
                if len(ex) == len(ordered) and all(
                    p.gguf_name in ex and ex[p.gguf_name].ggml_type == p.ggml_type and ex[p.gguf_name].rel_offset == p.rel_offset
                    for p in ordered
                ):
                    self.data_start = ds
                    for p in ordered:
                        self.plans[p.gguf_name] = PlannedGGUFTensor(
                            hf_key=p.hf_key,
                            gguf_name=p.gguf_name,
                            pytorch_shape=p.pytorch_shape,
                            gguf_dims=p.gguf_dims,
                            ggml_type=p.ggml_type,
                            nbytes=p.nbytes,
                            rel_offset=p.rel_offset,
                            abs_offset=ds + p.rel_offset,
                        )
                    return
            except Exception:
                pass

        # Write full GGUF v3 header + tensor directory and pre-size file to exact final byte length!
        with self.output_path.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(ordered), len(self.metadata)))
            for k, v in self.metadata.items():
                _write_gguf_kv(f, k, v)
            for p in ordered:
                f.write(_enc_gguf_str(p.gguf_name))
                f.write(struct.pack("<I", len(p.gguf_dims)))
                f.write(struct.pack(f"<{len(p.gguf_dims)}Q", *p.gguf_dims))
                f.write(struct.pack("<IQ", p.ggml_type, p.rel_offset))
            pos = f.tell()
            hdr_pad = (-pos) % self.alignment
            if hdr_pad:
                f.write(b"\x00" * hdr_pad)
            self.data_start = f.tell()
            final_size = self.data_start + self.total_payload_bytes
            if final_size > self.data_start:
                f.seek(final_size - 1)
                f.write(b"\x00")
            f.flush()

        for p in ordered:
            self.plans[p.gguf_name] = PlannedGGUFTensor(
                hf_key=p.hf_key,
                gguf_name=p.gguf_name,
                pytorch_shape=p.pytorch_shape,
                gguf_dims=p.gguf_dims,
                ggml_type=p.ggml_type,
                nbytes=p.nbytes,
                rel_offset=p.rel_offset,
                abs_offset=self.data_start + p.rel_offset,
            )

    def write_tensor(self, gguf_name: str, raw_bytes: bytes) -> int:
        """Write exact quantized tensor bytes directly to its precomputed aligned offset on disk."""
        plan = self.plans[gguf_name]
        if len(raw_bytes) != plan.nbytes:
            raise ValueError(
                f"Byte length mismatch for '{gguf_name}': got {len(raw_bytes)}B, expected {plan.nbytes}B "
                f"(type={GGML_ID_TO_NAME.get(plan.ggml_type, plan.ggml_type)}, dims={plan.gguf_dims})"
            )
        pad = (-plan.nbytes) % self.alignment
        with self.output_path.open("r+b") as f:
            f.seek(plan.abs_offset)
            f.write(raw_bytes)
            if pad:
                f.write(b"\x00" * pad)
            f.flush()
        return plan.nbytes


def _choose_compatible_ggml_type(
    hf_key: str,
    shape: tuple[int, ...],
    desired_qtype: str,
) -> int:
    """Resolve the exact compatible direct-GGML type ID for any tensor shape & role."""
    low = hf_key.lower()
    if len(shape) == 1 or "norm" in low or low.endswith(".bias") or "conv1d" in low or "a_log" in low:
        return GGML_TYPE_F32
    cols = int(shape[-1])
    numel = math.prod(int(d) for d in shape)
    # Protect router gates and tiny matrices cleanly
    if "gate.weight" in low and "mlp.gate_proj" not in low:
        return GGML_TYPE_F32 if cols % 32 != 0 else GGML_TYPE_Q8_0

    qt = desired_qtype.upper()
    if qt == "Q4_K_M":
        qt = "Q4_K"
    if qt in GGML_NAME_TO_ID and GGML_NAME_TO_ID[qt] in _BLOCK_DIVISOR:
        gid = GGML_NAME_TO_ID[qt]
        div = _BLOCK_DIVISOR[gid]
        if cols % div == 0 and numel % div == 0:
            return gid
    # Graceful fallback for non-256-divisible shapes
    if cols % 32 == 0 and numel % 32 == 0:
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F16


def compile_checkpoint_direct_gguf_v3(
    source_dir: str | Path,
    output_gguf: str | Path,
    *,
    default_qtype: str = "Q4_K",
    target_size_gb: Optional[float] = None,
    target_bpw: Optional[float] = None,
    knapsack_assignments: Optional[dict[str, str]] = None,
    calib_tokens: Optional[Any] = None,
    num_calib_seqs: int = 6,
    seq_len: int = 24,
    dcd_sweeps: int = 2,
    distill_steps: int = 35,
    enable_on_policy_jsd: bool = False,
    jsd_steps: int = 40,
    resume_state_path: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Compile a Hugging Face `safetensors` checkpoint DIRECTLY to a native GGUF v3 file (ZERO intermediate GGUF!).

    Streams `O(1 layer)` at a time with crash-safe per-layer resume, Coupled BRECQ (`Q/K/V -> O`,
    `Gate + Up -> Down`) + Sub-Block Cholesky OBC + Exact DCD + Scale Self-Distillation, and
    optional Fase 4 `HYPERION-JSD-CG` in-place continuous distillation!
    """
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    src = Path(source_dir)
    out_p = Path(output_gguf)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    tcfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    num_layers = int(tcfg.get("num_hidden_layers", 0) or 0)
    nh_q = int(tcfg.get("num_attention_heads", 4) or 4)
    nh_kv = int(tcfg.get("num_key_value_heads", nh_q) or nh_q)

    # Index safetensors headers ONLY (0 GB weight RAM!)
    idx_p = src / "model.safetensors.index.json"
    if idx_p.exists():
        wmap: dict[str, str] = dict(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"])
    else:
        wmap = {}
        for sf in sorted(src.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf.name

    shapes_by_hf: dict[str, tuple[int, ...]] = {}
    shards_seen: dict[str, list[str]] = {}
    for hk, sfn in wmap.items():
        shards_seen.setdefault(sfn, []).append(hk)
    for sfn, keys in shards_seen.items():
        with safe_open(str(src / sfn), framework="pt", device="cpu") as f:
            for hk in keys:
                shapes_by_hf[hk] = tuple(int(s) for s in f.get_slice(hk).get_shape())

    if num_layers <= 0:
        for hk in wmap:
            if ".layers." in hk:
                try:
                    num_layers = max(num_layers, int(hk.split(".layers.")[1].split(".")[0]) + 1)
                except ValueError:
                    pass

    # Resolve mixed-precision KL-Knapsack assignments if requested
    assignments: dict[str, str] = dict(knapsack_assignments or {})
    ks_plan_dict: Optional[dict[str, Any]] = None
    if not assignments and (target_size_gb is not None or target_bpw is not None):
        ks_items = profile_checkpoint_for_knapsack(src)
        ks_plan = solve_knapsack_mixed_precision(
            ks_items,
            target_gb=target_size_gb,
            target_bpw=target_bpw,
            allowed_types=DIRECT_GGML_TYPES,
        )
        assignments = dict(ks_plan.assignments)
        ks_plan_dict = ks_plan.to_dict()

    # Build deterministic tensor layout plan
    tensor_specs: list[tuple[str, str, tuple[int, ...], int]] = []
    hf_to_gguf: dict[str, str] = {}
    gguf_to_hf: dict[str, str] = {}
    tier_hist: dict[str, int] = {}
    total_elems = 0
    for hk in sorted(wmap.keys()):
        gname = hf_key_to_gguf_name(hk)
        pt_shape = shapes_by_hf[hk]
        total_elems += math.prod(pt_shape)
        desired = assignments.get(hk)
        if desired is None:
            if gname in ("token_embd.weight", "output.weight"):
                desired = "Q6_K" if default_qtype.upper() not in ("Q8_0", "F16", "F32") else default_qtype.upper()
            else:
                desired = default_qtype.upper()
        gid = _choose_compatible_ggml_type(hk, pt_shape, desired)
        t_label = GGML_ID_TO_NAME.get(gid, str(gid))
        tier_hist[t_label] = tier_hist.get(t_label, 0) + 1
        tensor_specs.append((hk, gname, pt_shape, gid))
        hf_to_gguf[hk] = gname
        gguf_to_hf[gname] = hk

    # Crash-safe resume ledger
    resume_p = Path(resume_state_path) if resume_state_path is not None else out_p.with_suffix(".direct_resume.json")
    resume_state: dict[str, Any] = {"completed_tensors": [], "completed_layers": []}
    is_resuming = False
    if resume_p.exists() and out_p.exists():
        try:
            loaded = json.loads(resume_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("output_gguf") == str(out_p):
                resume_state = loaded
                is_resuming = True
        except Exception:
            pass
    done_tensors: set[str] = set(resume_state.get("completed_tensors", []))
    done_layers: set[int] = set(int(x) for x in resume_state.get("completed_layers", []))

    meta = build_gguf_metadata_from_hf(src, model_name=out_p.stem)
    writer = DirectGGUFStreamingWriter(out_p, meta, tensor_specs, resume=is_resuming)

    def _save_resume() -> None:
        atomic_write_json(
            resume_p,
            {
                "output_gguf": str(out_p),
                "completed_tensors": sorted(done_tensors),
                "completed_layers": sorted(done_layers),
            },
        )

    def _load_hf(hk: str) -> torch.Tensor:
        with safe_open(str(src / wmap[hk]), framework="pt", device="cpu") as f:
            return f.get_tensor(hk).to(device=dev, dtype=torch.float32)

    def _rmsnorm(x_t: torch.Tensor, g_t: Optional[torch.Tensor]) -> torch.Tensor:
        xn = x_t * torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return xn * g_t if g_t is not None else xn

    def _quant_and_write_single(gname: str, w_t: torch.Tensor, calib_x: Optional[torch.Tensor] = None) -> int:
        plan = writer.plans[gname]
        qt_name = GGML_ID_TO_NAME[plan.ggml_type]
        flips = 0
        if calib_x is not None and qt_name in DIRECT_GGML_TYPES and w_t.ndim == 2:
            raw_b, _, m_rep = quantize_obc_ggml(
                w_t, qt_name, calib_x=calib_x, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev)
            )
            flips = int(m_rep.get("dcd_flips", 0))
        else:
            raw_b = pack_ggml_tensor(w_t, qt_name)
        writer.write_tensor(gname, raw_b)
        done_tensors.add(gname)
        return flips

    # Build calibration activation stream from `token_embd.weight` (`O(1)` memory)
    emb_hk = gguf_to_hf.get("token_embd.weight")
    h_cur: Optional[torch.Tensor] = None
    bsz, slen, hidden_sz = 0, 0, 0
    mask: Optional[torch.Tensor] = None
    if emb_hk is not None:
        emb_w = _load_hf(emb_hk)
        vocab_sz, hidden_sz = int(emb_w.shape[0]), int(emb_w.shape[1])
        if "token_embd.weight" not in done_tensors:
            _quant_and_write_single("token_embd.weight", emb_w)
            _save_resume()
        if calib_tokens is not None:
            toks = calib_tokens.to(device=dev, dtype=torch.long)
        else:
            gen = torch.Generator().manual_seed(42)
            ranks = torch.arange(1, vocab_sz + 1, dtype=torch.float32)
            probs = ranks.pow(-1.05) / ranks.pow(-1.05).sum()
            toks = torch.multinomial(probs, num_calib_seqs * seq_len, replacement=True, generator=gen).reshape(num_calib_seqs, seq_len).to(dev)
        h_cur = F.embedding(toks, emb_w)
        bsz, slen, _ = h_cur.shape
        mask = torch.triu(torch.full((slen, slen), float("-inf"), device=dev), diagonal=1) if slen > 1 else None
        del emb_w

    total_dcd_flips = 0
    layers_compiled_now = 0
    layers_resumed = 0

    # Stream layer-by-layer (`O(1 layer)` peak RAM!)
    for li in range(num_layers):
        layer_prefix = f"blk.{li}."
        layer_gnames = [gn for gn in writer.plans if gn.startswith(layer_prefix)]
        layer_already_done = (li in done_layers) and all(gn in done_tensors for gn in layer_gnames)

        # Always advance `h_cur` through the layer so downstream layers receive true activations!
        an_gn = f"blk.{li}.attn_norm.weight"
        fn_gn = f"blk.{li}.ffn_norm.weight"
        gq, gk, gv, go = (
            f"blk.{li}.attn_q.weight",
            f"blk.{li}.attn_k.weight",
            f"blk.{li}.attn_v.weight",
            f"blk.{li}.attn_output.weight",
        )
        gg, gu, gd = f"blk.{li}.ffn_gate.weight", f"blk.{li}.ffn_up.weight", f"blk.{li}.ffn_down.weight"

        an_w = _load_hf(gguf_to_hf[an_gn]) if an_gn in gguf_to_hf else None
        h_an = _rmsnorm(h_cur, an_w) if h_cur is not None else None
        if an_w is not None and an_gn not in done_tensors:
            _quant_and_write_single(an_gn, an_w)

        has_attn = all(g in gguf_to_hf for g in (gq, gk, gv, go))
        if has_attn and h_cur is not None and h_an is not None:
            wq, wk, wv, wo = (
                _load_hf(gguf_to_hf[gq]),
                _load_hf(gguf_to_hf[gk]),
                _load_hf(gguf_to_hf[gv]),
                _load_hf(gguf_to_hf[go]),
            )
            head_dim = int(wq.shape[0]) // max(nh_q, 1)
            rep = max(1, nh_q // max(nh_kv, 1))
            q = F.linear(h_an, wq).view(bsz, slen, nh_q, head_dim).transpose(1, 2)
            k = F.linear(h_an, wk).view(bsz, slen, nh_kv, head_dim).transpose(1, 2)
            v = F.linear(h_an, wv).view(bsz, slen, nh_kv, head_dim).transpose(1, 2)
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            sc = (q @ k.transpose(-2, -1)) / math.sqrt(float(head_dim))
            if mask is not None:
                sc = sc + mask
            a_ctx = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, slen, nh_q * head_dim)
            y_attn = F.linear(a_ctx, wo)

            if not layer_already_done:
                qts = [GGML_ID_TO_NAME[writer.plans[g].ggml_type] for g in (gq, gk, gv, go)]
                if all(qt in DIRECT_GGML_TYPES for qt in qts):
                    raw_a, _, a_rep = quantize_coupled_attention_ggml(
                        wq, wk, wv, wo, h_an,
                        num_heads=nh_q, num_kv_heads=nh_kv,
                        qt_q=qts[0], qt_k=qts[1], qt_v=qts[2], qt_o=qts[3],
                        dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev),
                    )
                    for gn, key_s in ((gq, "q"), (gk, "k"), (gv, "v"), (go, "o")):
                        writer.write_tensor(gn, raw_a[key_s])
                        done_tensors.add(gn)
                    total_dcd_flips += int(a_rep.get("dcd_flips", 0))
                else:
                    h_an_2d = h_an.reshape(-1, hidden_sz)
                    for gn, wt in ((gq, wq), (gk, wk), (gv, wv)):
                        if gn not in done_tensors:
                            total_dcd_flips += _quant_and_write_single(gn, wt, h_an_2d)
                    if go not in done_tensors:
                        total_dcd_flips += _quant_and_write_single(go, wo, a_ctx.reshape(-1, wo.shape[1]))

            h_cur = h_cur + y_attn
            del wq, wk, wv, wo, a_ctx, y_attn

        fn_w = _load_hf(gguf_to_hf[fn_gn]) if fn_gn in gguf_to_hf else None
        h_fn = _rmsnorm(h_cur, fn_w) if h_cur is not None else None
        if fn_w is not None and fn_gn not in done_tensors:
            _quant_and_write_single(fn_gn, fn_w)

        has_mlp = all(g in gguf_to_hf for g in (gg, gu, gd))
        if has_mlp and h_cur is not None and h_fn is not None:
            wg, wu, wd = _load_hf(gguf_to_hf[gg]), _load_hf(gguf_to_hf[gu]), _load_hf(gguf_to_hf[gd])
            h_fn_2d = h_fn.reshape(-1, hidden_sz)
            h_mid = F.silu(F.linear(h_fn_2d, wg)) * F.linear(h_fn_2d, wu)
            y_mlp = F.linear(h_mid, wd).view(bsz, slen, hidden_sz)

            if not layer_already_done:
                qts_m = [GGML_ID_TO_NAME[writer.plans[g].ggml_type] for g in (gg, gu, gd)]
                if all(qt in DIRECT_GGML_TYPES for qt in qts_m):
                    raw_m, _, m_rep = quantize_coupled_swiglu_ggml(
                        wg, wu, wd, h_fn_2d,
                        qt_gate=qts_m[0], qt_up=qts_m[1], qt_down=qts_m[2],
                        dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev),
                    )
                    for gn, key_s in ((gg, "gate"), (gu, "up"), (gd, "down")):
                        writer.write_tensor(gn, raw_m[key_s])
                        done_tensors.add(gn)
                    total_dcd_flips += int(m_rep.get("dcd_flips", 0))
                else:
                    for gn, wt, xin in ((gg, wg, h_fn_2d), (gu, wu, h_fn_2d), (gd, wd, h_mid)):
                        if gn not in done_tensors:
                            total_dcd_flips += _quant_and_write_single(gn, wt, xin)

            h_cur = h_cur + y_mlp
            del wg, wu, wd, h_mid, y_mlp

        # Write any remaining tensors in this layer (biases, routers, MoE experts, conv1d, QK-norms, etc.)
        for gn in layer_gnames:
            if gn not in done_tensors:
                wt = _load_hf(gguf_to_hf[gn])
                _quant_and_write_single(gn, wt)
                del wt

        if layer_already_done:
            layers_resumed += 1
        else:
            done_layers.add(li)
            layers_compiled_now += 1
            _save_resume()

    # Write final non-layer tensors (`output_norm.weight`, `output.weight`, any extras)
    for gn in sorted(writer.plans.keys()):
        if gn not in done_tensors:
            wt = _load_hf(gguf_to_hf[gn])
            _quant_and_write_single(gn, wt)
            del wt
    _save_resume()

    if not verify_gguf_file(out_p, min_bytes=64):
        raise IOError(f"Direct-compiled GGUF v3 failed structural integrity verification: {out_p}")

    # Optional Pass C: Fase 4 `HYPERION-JSD-CG` On-Policy Continuous In-Place Distillation (0 extra bytes!)
    jsd_report: Optional[dict[str, Any]] = None
    if enable_on_policy_jsd:
        from ultronforge.compress.gguf_jsd import distill_gguf_file_inplace

        jsd_report = distill_gguf_file_inplace(
            out_p,
            src,
            steps=jsd_steps,
            device=str(dev),
        )

    final_bytes = out_p.stat().st_size
    eff_bpw = (writer.total_payload_bytes * 8.0) / max(float(total_elems), 1.0)
    # Clean up resume ledger once fully verified
    if resume_p.exists():
        try:
            resume_p.unlink()
        except OSError:
            pass

    return {
        "gguf_path": str(out_p),
        "zero_intermediate": True,
        "num_tensors": len(writer.plans),
        "num_layers": num_layers,
        "layers_compiled_now": layers_compiled_now,
        "layers_resumed": layers_resumed,
        "size_bytes": int(final_bytes),
        "size_gb": round(final_bytes / (1024**3), 6),
        "effective_bpw": round(eff_bpw, 3),
        "tier_histogram": tier_hist,
        "total_dcd_flips": int(total_dcd_flips),
        "knapsack_plan": ks_plan_dict,
        "jsd_distillation": jsd_report,
    }
