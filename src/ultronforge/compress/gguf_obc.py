"""ULTRON-GGUF v2 — Milestone 3: Direct-GGML Hessian OBC Quantizer, Zero-Overhead Scale Self-Distillation & GGUF v3 Patcher.

Implements bit-exact GPU PyTorch encoders/decoders matching `llama.cpp` (`ggml-quants.c`) binary block formats:
  - `GGML_TYPE_Q8_0`  (id=8,  QK=32,  34 bytes/block -> 8.50 bpw)
  - `GGML_TYPE_Q2_K`  (id=10, QK=256, 84 bytes/block -> 2.625 bpw)
  - `GGML_TYPE_Q4_K`  (id=12, QK=256, 144 bytes/block -> 4.50 bpw)
  - `GGML_TYPE_IQ4_XS`(id=23, QK=256, 136 bytes/block -> 4.25 bpw)

On top of these 100% Ollama/llama.cpp-compatible binary blocks, runs:
  1. Cholesky Inverse-Hessian Block Error Compensation (`OBC / GPTQ` directly into native `ggml` blocks)
  2. Zero-Overhead Superblock Scale Self-Distillation (optimizing ONLY FP16 super-block `d`/`dmin` against BF16 teacher outputs)
  3. GGUF v3 Binary Parser & In-Place Tensor Patcher (zero extra intermediate disk!)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Optional

import numpy as np

# Exact `ggml_type` enum IDs from llama.cpp/ggml/include/ggml.h
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30

GGML_NAME_TO_ID: dict[str, int] = {
    "F32": GGML_TYPE_F32,
    "F16": GGML_TYPE_F16,
    "BF16": GGML_TYPE_BF16,
    "Q8_0": GGML_TYPE_Q8_0,
    "Q2_K": GGML_TYPE_Q2_K,
    "Q3_K": GGML_TYPE_Q3_K,
    "Q4_K": GGML_TYPE_Q4_K,
    "Q4_K_M": GGML_TYPE_Q4_K,
    "Q5_K": GGML_TYPE_Q5_K,
    "Q6_K": GGML_TYPE_Q6_K,
    "IQ2_XXS": GGML_TYPE_IQ2_XXS,
    "IQ2_XS": GGML_TYPE_IQ2_XS,
    "IQ3_XXS": GGML_TYPE_IQ3_XXS,
    "IQ1_S": GGML_TYPE_IQ1_S,
    "IQ4_NL": GGML_TYPE_IQ4_NL,
    "IQ3_S": GGML_TYPE_IQ3_S,
    "IQ2_S": GGML_TYPE_IQ2_S,
    "IQ4_XS": GGML_TYPE_IQ4_XS,
}

# Verified `llama.cpp` block geometry & raw IEEE-754 FP16 super-block scale header offsets:
# ggml_type -> (block_elements_QK, block_bytes, fp16_scale_byte_offsets)
# Every listed type is strictly 1-homogeneous in its FP16 scale header(s): scaling all listed FP16
# headers by scalar `g` multiplies the entire dequantized tensor by exact `g` with ZERO DC bias!
GGML_SCALE_HEADER_SPECS: dict[int, tuple[int, int, tuple[int, ...]]] = {
    GGML_TYPE_Q8_0: (32, 34, (0,)),
    GGML_TYPE_Q2_K: (256, 84, (80, 82)),
    GGML_TYPE_Q3_K: (256, 110, (108,)),
    GGML_TYPE_Q4_K: (256, 144, (0, 2)),
    GGML_TYPE_Q5_K: (256, 176, (0, 2)),
    GGML_TYPE_Q6_K: (256, 210, (208,)),
    GGML_TYPE_IQ2_XXS: (256, 66, (0,)),
    GGML_TYPE_IQ2_XS: (256, 74, (0,)),
    GGML_TYPE_IQ3_XXS: (256, 98, (0,)),
    GGML_TYPE_IQ1_S: (256, 50, (0,)),
    GGML_TYPE_IQ4_NL: (32, 18, (0,)),
    GGML_TYPE_IQ3_S: (256, 110, (0,)),
    GGML_TYPE_IQ2_S: (256, 82, (0,)),
    GGML_TYPE_IQ4_XS: (256, 136, (0,)),
}

GGML_ID_TO_NAME: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q2_K: "Q2_K",
    GGML_TYPE_Q3_K: "Q3_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_IQ2_XXS: "IQ2_XXS",
    GGML_TYPE_IQ2_XS: "IQ2_XS",
    GGML_TYPE_IQ3_XXS: "IQ3_XXS",
    GGML_TYPE_IQ1_S: "IQ1_S",
    GGML_TYPE_IQ4_NL: "IQ4_NL",
    GGML_TYPE_IQ3_S: "IQ3_S",
    GGML_TYPE_IQ2_S: "IQ2_S",
    GGML_TYPE_IQ4_XS: "IQ4_XS",
}


def ggml_tensor_byte_size(dims: tuple[int, ...], ggml_type: int) -> int:
    """Exact deterministic binary payload size in bytes for any supported `ggml_type` & tensor dims."""
    numel = 1
    for d in dims:
        numel *= int(d)
    if ggml_type == GGML_TYPE_F32:
        return numel * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return numel * 2
    if ggml_type in GGML_SCALE_HEADER_SPECS:
        qk, bpb, _ = GGML_SCALE_HEADER_SPECS[ggml_type]
        if numel % qk != 0:
            raise ValueError(f"Tensor numel={numel} not divisible by block size {qk} for ggml_type={ggml_type}")
        return (numel // qk) * bpb
    raise ValueError(f"Unsupported ggml_type={ggml_type} for deterministic byte size calculation")


def scale_ggml_superblock_headers_inplace(raw_bytes: bytes, ggml_type: int, gain: float) -> bytes:
    """Universal Zero-DC-Bias 1-homogeneous binary scale patcher across ALL native `ggml` types!

    Multiplies ONLY the existing FP16 super-block scale header(s) (`d`, and `dmin` when present)
    by scalar `gain` without touching a single discrete nibble or lattice index (0 extra bytes,
    0% runtime overhead in unmodified Ollama / `llama.cpp`!). Also handles `F32`/`F16` tensors.
    """
    g = float(gain)
    if abs(g - 1.0) <= 1e-7:
        return raw_bytes
    if ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
        arr *= np.float32(g)
        return arr.tobytes()
    if ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32) * g
        return arr.astype(np.float16).tobytes()
    if ggml_type not in GGML_SCALE_HEADER_SPECS:
        raise ValueError(f"Universal scale header patcher does not support ggml_type={ggml_type}")
    _, bpb, offsets = GGML_SCALE_HEADER_SPECS[ggml_type]
    if len(raw_bytes) % bpb != 0:
        raise ValueError(f"Byte length {len(raw_bytes)} not divisible by block size {bpb} for ggml_type={ggml_type}")
    n_sb = len(raw_bytes) // bpb
    buf = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_sb, bpb).copy()
    for off in offsets:
        vals = buf[:, off : off + 2].copy().view(np.float16).astype(np.float32)
        vals *= g
        buf[:, off : off + 2] = vals.astype(np.float16).view(np.uint8).reshape(n_sb, 2)
    return buf.tobytes()

# Exact non-linear IQ4_NL / IQ4_XS 16-entry lookup table from llama.cpp/ggml/src/ggml-quants.c
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Bit-Exact Native `ggml` Block Encoders & Decoders (100% llama.cpp Compatible!)
# ---------------------------------------------------------------------------

def pack_q8_0_blocks(w: Any) -> bytes:
    """Pack 2D/1D float tensor (last dim divisible by 32) into exact `GGML_TYPE_Q8_0` binary bytes (34B / 32 weights)."""
    import torch

    arr = w.detach().float().cpu().reshape(-1, 32)
    n_blk = arr.shape[0]
    amax = arr.abs().amax(dim=1).clamp(min=1e-12)
    d_fp16 = (amax / 127.0).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)
    qs = torch.clamp(torch.round(arr / d_f32.unsqueeze(1)), -127, 127).to(torch.int8)

    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_blk, 2)
    q_bytes = qs.numpy().view(np.uint8).reshape(n_blk, 32)
    return np.concatenate([d_bytes, q_bytes], axis=1).tobytes()


def unpack_q8_0_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_Q8_0` dequantizer matching `llama.cpp`."""
    import torch

    n_blk = len(raw) // 34
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blk, 1)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)  # (n_blk, 32)
    return torch.from_numpy((d * qs).reshape(shape)).to(device)


def pack_q4_k_blocks(w: Any) -> bytes:
    """Pack tensor (numel divisible by 256) into exact `GGML_TYPE_Q4_K` binary bytes (144B / 256 weights)."""
    import torch

    arr = w.detach().float().cpu().reshape(-1, 8, 32)  # (n_sb, 8 sub-blocks, 32)
    n_sb = arr.shape[0]

    # Per-sub-block min/max (asymmetric [0, 15] matching ggml make_qkx2_quants!)
    smin = arr.amin(dim=2).clamp(max=0.0)  # non-positive; stored as positive magnitude `mins = -smin`
    smax = arr.amax(dim=2)
    mins = (-smin).clamp(min=0.0)
    scales = ((smax - smin) / 15.0).clamp(min=0.0)

    # Super-block FP16 d & dmin
    d_fp16 = (scales.amax(dim=1) / 63.0).clamp(min=1e-12).to(torch.float16)
    dmin_fp16 = (mins.amax(dim=1) / 63.0).clamp(min=1e-12).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)
    dmin_f32 = dmin_fp16.float().clamp(min=1e-12)

    sc_q = torch.clamp(torch.round(scales / d_f32.unsqueeze(1)), 0, 63).to(torch.uint8)  # (n_sb, 8)
    m_q = torch.clamp(torch.round(mins / dmin_f32.unsqueeze(1)), 0, 63).to(torch.uint8)  # (n_sb, 8)

    eff_sc = (d_f32.unsqueeze(1) * sc_q.float()).clamp(min=1e-12)  # (n_sb, 8)
    eff_m = dmin_f32.unsqueeze(1) * m_q.float()  # (n_sb, 8)

    q4 = torch.clamp(torch.round((arr + eff_m.unsqueeze(2)) / eff_sc.unsqueeze(2)), 0, 15).to(torch.uint8)  # (n_sb, 8, 32)

    # Pack 8x 6-bit scales & 8x 6-bit mins into 12 bytes matching `get_scale_min_k4` in llama.cpp!
    sc_np = sc_q.numpy()
    m_np = m_q.numpy()
    scales_12 = np.zeros((n_sb, 12), dtype=np.uint8)
    for j in range(4):
        scales_12[:, j] = sc_np[:, j] & 63
        scales_12[:, j + 4] = m_np[:, j] & 63
    for j in range(4, 8):
        scales_12[:, j + 4] = (sc_np[:, j] & 0x0F) | ((m_np[:, j] & 0x0F) << 4)
        scales_12[:, j - 4] |= ((sc_np[:, j] >> 4) & 0x03) << 6
        scales_12[:, j] |= ((m_np[:, j] >> 4) & 0x03) << 6

    # Pack 4 chunks of (low nibble = sub-block 2c, high nibble = sub-block 2c+1) into 128 bytes
    q4_np = q4.numpy().reshape(n_sb, 4, 2, 32)
    qs_128 = (q4_np[:, :, 0, :] | (q4_np[:, :, 1, :] << 4)).reshape(n_sb, 128)

    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    dmin_bytes = dmin_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    return np.concatenate([d_bytes, dmin_bytes, scales_12, qs_128], axis=1).tobytes()


def unpack_q4_k_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_Q4_K` dequantizer matching `dequantize_row_q4_K` in `llama.cpp`."""
    import torch

    n_sb = len(raw) // 144
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, 144)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)
    dmin = buf[:, 2:4].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)
    sc12 = buf[:, 4:16]
    qs = buf[:, 16:144].reshape(n_sb, 4, 32)

    sc = np.zeros((n_sb, 8), dtype=np.float32)
    mn = np.zeros((n_sb, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = sc12[:, j] & 63
        mn[:, j] = sc12[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (sc12[:, j + 4] & 0x0F) | ((sc12[:, j - 4] >> 6) << 4)
        mn[:, j] = (sc12[:, j + 4] >> 4) | ((sc12[:, j] >> 6) << 4)

    out = np.empty((n_sb, 8, 32), dtype=np.float32)
    for c in range(4):
        q_lo = (qs[:, c, :] & 0x0F).astype(np.float32)
        q_hi = (qs[:, c, :] >> 4).astype(np.float32)
        out[:, 2 * c, :] = (d * sc[:, 2 * c : 2 * c + 1]) * q_lo - (dmin * mn[:, 2 * c : 2 * c + 1])
        out[:, 2 * c + 1, :] = (d * sc[:, 2 * c + 1 : 2 * c + 2]) * q_hi - (dmin * mn[:, 2 * c + 1 : 2 * c + 2])
    return torch.from_numpy(out.reshape(shape)).to(device)


def pack_iq4_nl_blocks(w: Any) -> bytes:
    """Pack tensor (numel divisible by 32) into exact `GGML_TYPE_IQ4_NL` binary bytes (18B / 32 weights).

    Exact `llama.cpp` `block_iq4_nl` layout (`QK4_NL = 32`):
      - bytes [0..2): IEEE-754 FP16 scale `d`
      - bytes [2..18): 16 nibble-packed bytes where low nibble = element `j` (`0..15`)
        and high nibble = element `j + 16` (`16..31`), indexing `KVALUES_IQ4NL`.
    """
    import torch

    arr = w.detach().float().cpu().reshape(-1, 32)
    n_blk = arr.shape[0]
    kv = torch.from_numpy(KVALUES_IQ4NL)  # (16,)

    amax = arr.abs().amax(dim=1).clamp(min=1e-12)
    d_fp16 = (amax / 120.0).clamp(min=1e-12).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)

    normed = arr / d_f32.unsqueeze(1)  # (n_blk, 32)
    idx = (normed.unsqueeze(-1) - kv.view(1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)  # (n_blk, 32)
    idx_np = idx.numpy()
    qs_16 = (idx_np[:, 0:16] & 0x0F) | ((idx_np[:, 16:32] & 0x0F) << 4)
    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_blk, 2)
    return np.concatenate([d_bytes, qs_16], axis=1).tobytes()


def unpack_iq4_nl_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_IQ4_NL` dequantizer matching `dequantize_row_iq4_nl` in `llama.cpp`."""
    import torch

    n_blk = len(raw) // 18
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 18)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # (n_blk, 1)
    qs = buf[:, 2:18]
    out = np.empty((n_blk, 32), dtype=np.float32)
    out[:, 0:16] = d * KVALUES_IQ4NL[qs & 0x0F]
    out[:, 16:32] = d * KVALUES_IQ4NL[qs >> 4]
    return torch.from_numpy(out.reshape(shape)).to(device)


def pack_iq4_xs_blocks(w: Any) -> bytes:
    """Pack tensor (numel divisible by 256) into exact `GGML_TYPE_IQ4_XS` binary bytes (136B / 256 weights)."""
    import torch

    arr = w.detach().float().cpu().reshape(-1, 8, 32)
    n_sb = arr.shape[0]
    kv = torch.from_numpy(KVALUES_IQ4NL)  # (16,)

    # Per-sub-block optimal scale for KVALUES_IQ4NL (range ~[-127, 113])
    sub_amax = arr.abs().amax(dim=2).clamp(min=1e-12)
    sub_scales = sub_amax / 120.0  # signed scale in [-32..31] * d
    d_fp16 = (sub_scales.amax(dim=1) / 31.0).clamp(min=1e-12).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)

    ls_signed = torch.clamp(torch.round(sub_scales / d_f32.unsqueeze(1)), -32, 31).to(torch.int32)
    # Avoid zero sub-scale when sub-block has non-zero energy
    ls_signed = torch.where((ls_signed == 0) & (sub_amax > 1e-8), torch.ones_like(ls_signed), ls_signed)
    ls_u6 = (ls_signed + 32).clamp(0, 63).to(torch.uint8)  # [0..63]
    dl = (d_f32.unsqueeze(1) * (ls_u6.float() - 32.0)).clamp(min=1e-12)

    normed = arr / dl.unsqueeze(2)  # (n_sb, 8, 32)
    # Nearest neighbor in 16-entry non-linear IQ4_NL table
    idx = (normed.unsqueeze(-1) - kv.view(1, 1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)  # (n_sb, 8, 32)

    # Pack scales_h (uint16 = 2B) & scales_l (uint8[4] = 4B) matching `dequantize_row_iq4_xs`!
    ls_np = ls_u6.numpy()
    scales_h = np.zeros((n_sb,), dtype=np.uint16)
    scales_l = np.zeros((n_sb, 4), dtype=np.uint8)
    for ib in range(8):
        scales_h |= ((ls_np[:, ib].astype(np.uint16) >> 4) & 0x03) << (2 * ib)
        if ib % 2 == 0:
            scales_l[:, ib // 2] |= ls_np[:, ib] & 0x0F
        else:
            scales_l[:, ib // 2] |= (ls_np[:, ib] & 0x0F) << 4

    # Pack 8 sub-blocks of 32 weights into 16 bytes each (low nibble = [0..15], high nibble = [16..31])
    idx_np = idx.numpy().reshape(n_sb, 8, 2, 16)
    qs_128 = (idx_np[:, :, 0, :] | (idx_np[:, :, 1, :] << 4)).reshape(n_sb, 128)

    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    sh_bytes = scales_h.view(np.uint8).reshape(n_sb, 2)
    return np.concatenate([d_bytes, sh_bytes, scales_l, qs_128], axis=1).tobytes()


def unpack_iq4_xs_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_IQ4_XS` dequantizer matching `dequantize_row_iq4_xs` in `llama.cpp`."""
    import torch

    n_sb = len(raw) // 136
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, 136)
    d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)
    sh = buf[:, 2:4].copy().view(np.uint16).reshape(n_sb)
    sl = buf[:, 4:8]
    qs = buf[:, 8:136].reshape(n_sb, 8, 16)

    out = np.empty((n_sb, 8, 32), dtype=np.float32)
    for ib in range(8):
        lo4 = (sl[:, ib // 2] & 0x0F) if (ib % 2 == 0) else (sl[:, ib // 2] >> 4)
        hi2 = ((sh >> (2 * ib)) & 0x03).astype(np.uint8)
        ls = (lo4 | (hi2 << 4)).astype(np.int32) - 32
        dl = d * ls[:, None].astype(np.float32)
        out[:, ib, 0:16] = dl * KVALUES_IQ4NL[qs[:, ib, :] & 0x0F]
        out[:, ib, 16:32] = dl * KVALUES_IQ4NL[qs[:, ib, :] >> 4]
    return torch.from_numpy(out.reshape(shape)).to(device)


def pack_q2_k_blocks(w: Any) -> bytes:
    """Pack tensor (numel divisible by 256) into exact `GGML_TYPE_Q2_K` binary bytes (84B / 256 weights)."""
    import torch

    arr = w.detach().float().cpu().reshape(-1, 16, 16)  # (n_sb, 16 sub-blocks of 16)
    n_sb = arr.shape[0]
    smin = arr.amin(dim=2).clamp(max=0.0)
    smax = arr.amax(dim=2)
    mins = (-smin).clamp(min=0.0)
    scales = ((smax - smin) / 3.0).clamp(min=0.0)

    d_fp16 = (scales.amax(dim=1) / 15.0).clamp(min=1e-12).to(torch.float16)
    dmin_fp16 = (mins.amax(dim=1) / 15.0).clamp(min=1e-12).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)
    dmin_f32 = dmin_fp16.float().clamp(min=1e-12)

    sc_q = torch.clamp(torch.round(scales / d_f32.unsqueeze(1)), 0, 15).to(torch.uint8)  # (n_sb, 16)
    m_q = torch.clamp(torch.round(mins / dmin_f32.unsqueeze(1)), 0, 15).to(torch.uint8)  # (n_sb, 16)

    eff_sc = (d_f32.unsqueeze(1) * sc_q.float()).clamp(min=1e-12)
    eff_m = dmin_f32.unsqueeze(1) * m_q.float()
    q2 = torch.clamp(torch.round((arr + eff_m.unsqueeze(2)) / eff_sc.unsqueeze(2)), 0, 3).to(torch.uint8)  # (n_sb, 16, 16)

    scales_16 = (sc_q.numpy() & 0x0F) | ((m_q.numpy() & 0x0F) << 4)  # (n_sb, 16)

    # Pack 2 chunks of 128 weights into 32 bytes each matching `dequantize_row_q2_K`!
    q2_np = q2.numpy().reshape(n_sb, 2, 8, 16)
    qs_64 = np.zeros((n_sb, 2, 32), dtype=np.uint8)
    for shift_i in range(4):
        qs_64[:, :, 0:16] |= q2_np[:, :, 2 * shift_i, :] << (2 * shift_i)
        qs_64[:, :, 16:32] |= q2_np[:, :, 2 * shift_i + 1, :] << (2 * shift_i)

    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    dmin_bytes = dmin_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    return np.concatenate([scales_16, qs_64.reshape(n_sb, 64), d_bytes, dmin_bytes], axis=1).tobytes()


def unpack_q2_k_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_Q2_K` dequantizer matching `dequantize_row_q2_K` in `llama.cpp`."""
    import torch

    n_sb = len(raw) // 84
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, 84)
    sc16 = buf[:, 0:16]
    qs = buf[:, 16:80].reshape(n_sb, 2, 32)
    d = buf[:, 80:82].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)
    dmin = buf[:, 82:84].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)

    sc = (sc16 & 0x0F).astype(np.float32)
    mn = (sc16 >> 4).astype(np.float32)

    out = np.empty((n_sb, 2, 8, 16), dtype=np.float32)
    for c in range(2):
        for shift_i in range(4):
            ib0 = c * 8 + 2 * shift_i
            ib1 = ib0 + 1
            q0 = ((qs[:, c, 0:16] >> (2 * shift_i)) & 0x03).astype(np.float32)
            q1 = ((qs[:, c, 16:32] >> (2 * shift_i)) & 0x03).astype(np.float32)
            out[:, c, 2 * shift_i, :] = (d * sc[:, ib0 : ib0 + 1]) * q0 - (dmin * mn[:, ib0 : ib0 + 1])
            out[:, c, 2 * shift_i + 1, :] = (d * sc[:, ib1 : ib1 + 1]) * q1 - (dmin * mn[:, ib1 : ib1 + 1])
    return torch.from_numpy(out.reshape(shape)).to(device)


def pack_f32_blocks(w: Any) -> bytes:
    """Pack float tensor directly into exact little-endian `GGML_TYPE_F32` bytes."""
    return np.ascontiguousarray(w.detach().float().cpu().numpy(), dtype="<f4").tobytes()


def unpack_f32_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Unpack `GGML_TYPE_F32` bytes into a PyTorch tensor."""
    import torch

    arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
    return torch.from_numpy(arr).to(device)


def pack_f16_blocks(w: Any) -> bytes:
    """Pack float tensor directly into exact little-endian `GGML_TYPE_F16` bytes."""
    return np.ascontiguousarray(w.detach().float().cpu().numpy(), dtype="<f2").tobytes()


def unpack_f16_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Unpack `GGML_TYPE_F16` bytes into a PyTorch float32 tensor."""
    import torch

    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    return torch.from_numpy(arr).to(device)


def pack_q6_k_blocks(w: Any) -> bytes:
    """Pack tensor (numel divisible by 256) into exact `GGML_TYPE_Q6_K` binary bytes (210B / 256 weights = 6.5625 bpw)."""
    import torch

    arr = w.detach().float().cpu().reshape(-1, 16, 16)  # (n_sb, 16 sub-blocks of 16)
    n_sb = arr.shape[0]
    sub_amax = arr.abs().amax(dim=2).clamp(min=1e-12)
    sub_sc = sub_amax / 31.5  # signed 6-bit range [-32, 31]

    d_fp16 = (sub_sc.amax(dim=1) / 127.0).clamp(min=1e-12).to(torch.float16)
    d_f32 = d_fp16.float().clamp(min=1e-12)

    sc_i8 = torch.clamp(torch.round(sub_sc / d_f32.unsqueeze(1)), -127, 127).to(torch.int32)
    sc_i8 = torch.where((sc_i8 == 0) & (sub_amax > 1e-8), torch.ones_like(sc_i8), sc_i8).to(torch.int8)

    eff_sc = (d_f32.unsqueeze(1) * sc_i8.float()).clamp(min=1e-12)
    q6 = torch.clamp(torch.round(arr / eff_sc.unsqueeze(2)), -32, 31).to(torch.int32) + 32  # [0..63]
    u6 = q6.numpy().astype(np.uint8).reshape(n_sb, 2, 8, 16)

    ql = np.zeros((n_sb, 2, 64), dtype=np.uint8)
    qh = np.zeros((n_sb, 2, 32), dtype=np.uint8)
    for c in range(2):
        q1 = u6[:, c, 0:2, :].reshape(n_sb, 32)
        q2 = u6[:, c, 2:4, :].reshape(n_sb, 32)
        q3 = u6[:, c, 4:6, :].reshape(n_sb, 32)
        q4 = u6[:, c, 6:8, :].reshape(n_sb, 32)
        ql[:, c, 0:32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
        ql[:, c, 32:64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
        qh[:, c, 0:32] = (
            ((q1 >> 4) & 0x03)
            | (((q2 >> 4) & 0x03) << 2)
            | (((q3 >> 4) & 0x03) << 4)
            | (((q4 >> 4) & 0x03) << 6)
        )

    sc_bytes = sc_i8.numpy().view(np.uint8).reshape(n_sb, 16)
    d_bytes = d_fp16.numpy().view(np.uint8).reshape(n_sb, 2)
    return np.concatenate([ql.reshape(n_sb, 128), qh.reshape(n_sb, 64), sc_bytes, d_bytes], axis=1).tobytes()


def unpack_q6_k_blocks(raw: bytes, shape: tuple[int, ...], *, device: str = "cpu") -> Any:
    """Bit-exact `GGML_TYPE_Q6_K` dequantizer matching `dequantize_row_q6_K` in `llama.cpp`."""
    import torch

    n_sb = len(raw) // 210
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, 210)
    ql = buf[:, 0:128].reshape(n_sb, 2, 64)
    qh = buf[:, 128:192].reshape(n_sb, 2, 32)
    sc = buf[:, 192:208].view(np.int8).astype(np.float32).reshape(n_sb, 2, 8)
    d = buf[:, 208:210].copy().view(np.float16).astype(np.float32)  # (n_sb, 1)

    out = np.empty((n_sb, 2, 128), dtype=np.float32)
    for c in range(2):
        q1 = ((ql[:, c, 0:32] & 0x0F) | (((qh[:, c, 0:32] >> 0) & 0x03) << 4)).astype(np.float32) - 32.0
        q2 = ((ql[:, c, 32:64] & 0x0F) | (((qh[:, c, 0:32] >> 2) & 0x03) << 4)).astype(np.float32) - 32.0
        q3 = ((ql[:, c, 0:32] >> 4) | (((qh[:, c, 0:32] >> 4) & 0x03) << 4)).astype(np.float32) - 32.0
        q4 = ((ql[:, c, 32:64] >> 4) | (((qh[:, c, 0:32] >> 6) & 0x03) << 4)).astype(np.float32) - 32.0

        s0 = np.repeat(sc[:, c, 0:2], 16, axis=1)
        s2 = np.repeat(sc[:, c, 2:4], 16, axis=1)
        s4 = np.repeat(sc[:, c, 4:6], 16, axis=1)
        s6 = np.repeat(sc[:, c, 6:8], 16, axis=1)

        out[:, c, 0:32] = d * s0 * q1
        out[:, c, 32:64] = d * s2 * q2
        out[:, c, 64:96] = d * s4 * q3
        out[:, c, 96:128] = d * s6 * q4
    return torch.from_numpy(out.reshape(shape)).to(device)


_PACKERS = {
    "F32": (pack_f32_blocks, unpack_f32_blocks, 1, 4),
    "F16": (pack_f16_blocks, unpack_f16_blocks, 1, 2),
    "Q8_0": (pack_q8_0_blocks, unpack_q8_0_blocks, 32, 34),
    "Q6_K": (pack_q6_k_blocks, unpack_q6_k_blocks, 256, 210),
    "Q4_K": (pack_q4_k_blocks, unpack_q4_k_blocks, 256, 144),
    "Q4_K_M": (pack_q4_k_blocks, unpack_q4_k_blocks, 256, 144),
    "IQ4_NL": (pack_iq4_nl_blocks, unpack_iq4_nl_blocks, 32, 18),
    "IQ4_XS": (pack_iq4_xs_blocks, unpack_iq4_xs_blocks, 256, 136),
    "Q2_K": (pack_q2_k_blocks, unpack_q2_k_blocks, 256, 84),
}


def pack_ggml_tensor(w: Any, qtype: str) -> bytes:
    qt = qtype.upper()
    if qt not in _PACKERS:
        raise ValueError(f"Direct GGML packer supports {sorted(_PACKERS)}, got '{qtype}'")
    return _PACKERS[qt][0](w)


def unpack_ggml_tensor(raw: bytes, shape: tuple[int, ...], qtype: str, *, device: str = "cpu") -> Any:
    qt = qtype.upper()
    if qt not in _PACKERS:
        raise ValueError(f"Direct GGML unpacker supports {sorted(_PACKERS)}, got '{qtype}'")
    return _PACKERS[qt][1](raw, shape, device=device)


# ---------------------------------------------------------------------------
# 1. Cholesky Inverse-Hessian OBC/GPTQ Quantization Directly Into `ggml` Blocks!
# ---------------------------------------------------------------------------

def _obc_subblock_quant(w_sub: Any, qt: str) -> Any:
    """Fast exact per-sub-block quantizer matching native `ggml` sub-block geometry for Cholesky OBC sweep."""
    import torch

    if qt == "Q8_0":
        amax = w_sub.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        sc = amax / 127.0
        return torch.clamp(torch.round(w_sub / sc), -127, 127) * sc
    if qt == "Q6_K":
        amax = w_sub.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        sc = amax / 31.5
        return torch.clamp(torch.round(w_sub / sc), -32, 31) * sc
    if qt in ("Q4_K", "Q4_K_M"):
        smin = w_sub.amin(dim=1, keepdim=True).clamp(max=0.0)
        smax = w_sub.amax(dim=1, keepdim=True)
        sc = ((smax - smin) / 15.0).clamp(min=1e-12)
        q = torch.clamp(torch.round((w_sub - smin) / sc), 0, 15)
        return q * sc + smin
    if qt == "Q2_K":
        smin = w_sub.amin(dim=1, keepdim=True).clamp(max=0.0)
        smax = w_sub.amax(dim=1, keepdim=True)
        sc = ((smax - smin) / 3.0).clamp(min=1e-12)
        q = torch.clamp(torch.round((w_sub - smin) / sc), 0, 3)
        return q * sc + smin
    # IQ4_XS: exact 16-entry KVALUES_IQ4NL non-linear codebook
    kv = torch.tensor(KVALUES_IQ4NL, device=w_sub.device, dtype=torch.float32)
    amax = w_sub.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sc = amax / 127.0
    normed = (w_sub / sc).unsqueeze(-1)
    idx = (normed - kv.view(1, 1, 16)).abs().argmin(dim=-1)
    return kv[idx] * sc


def dcd_refine_ggml_blocks(
    raw_ggml: bytes,
    w_target: Any,
    hessian: Any,
    *,
    qtype: str,
    sweeps: int = 2,
    device: str = "cpu",
) -> tuple[bytes, Any, int]:
    """Exact Vectorized Row-Parallel Discrete Coordinate Descent (DCD / AdaRound-GGML) inside native `ggml` blocks!

    Performs exact discrete index flips (`q -> q +/- 1`) across all `m` rows simultaneously per column `j`
    using the exact Hessian quadratic change `dL = 2 * delta * (E H)[:, j] + H[j, j] * delta^2`:
      - Strictly monotonically non-increasing on `tr(E H E^T)` (ZERO Straight-Through Estimator bias!)
      - Works bit-exact on BOTH linear grids (`Q2_K`, `Q4_K`, `Q8_0`) AND non-linear `IQ4_XS` (`KVALUES_IQ4NL`)
      - Writes updated nibbles/2-bit codes back into the exact same `ggml` byte buffer (0 extra bytes, 0% overhead!)
    """
    import torch

    qt = qtype.upper()
    dev = torch.device(device)
    w_tgt = w_target.detach().to(device=dev, dtype=torch.float32)
    m, n = int(w_tgt.shape[0]), int(w_tgt.shape[1])
    h_mat = hessian.detach().to(device=dev, dtype=torch.float32)
    if h_mat.ndim == 1:
        h_mat = torch.diag(h_mat.clamp(min=1e-6))
    h_diag = torch.diag(h_mat).clamp(min=1e-12)

    # Extract exact discrete codes & reconstruction parameters directly from native `ggml` bytes
    is_lut = False
    lut_t = None
    if qt in ("Q4_K", "Q4_K_M"):
        n_sb = len(raw_ggml) // 144
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 144).copy()
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = buf[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc12 = buf[:, 4:16]
        qs = buf[:, 16:144].reshape(n_sb, 4, 32)
        sc = np.zeros((n_sb, 8), dtype=np.float32)
        mn = np.zeros((n_sb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = sc12[:, j] & 63
            mn[:, j] = sc12[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (sc12[:, j + 4] & 0x0F) | ((sc12[:, j - 4] >> 6) << 4)
            mn[:, j] = (sc12[:, j + 4] >> 4) | ((sc12[:, j] >> 6) << 4)
        q_arr = np.empty((n_sb, 8, 32), dtype=np.int32)
        st_arr = np.empty((n_sb, 8, 32), dtype=np.float32)
        off_arr = np.empty((n_sb, 8, 32), dtype=np.float32)
        for c in range(4):
            q_arr[:, 2 * c, :] = qs[:, c, :] & 0x0F
            q_arr[:, 2 * c + 1, :] = qs[:, c, :] >> 4
            st_arr[:, 2 * c, :] = d * sc[:, 2 * c : 2 * c + 1]
            st_arr[:, 2 * c + 1, :] = d * sc[:, 2 * c + 1 : 2 * c + 2]
            off_arr[:, 2 * c, :] = -dmin * mn[:, 2 * c : 2 * c + 1]
            off_arr[:, 2 * c + 1, :] = -dmin * mn[:, 2 * c + 1 : 2 * c + 2]
        q_min, q_max = 0, 15
    elif qt == "Q2_K":
        n_sb = len(raw_ggml) // 84
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 84).copy()
        sc16 = buf[:, 0:16]
        qs = buf[:, 16:80].reshape(n_sb, 2, 32)
        d = buf[:, 80:82].copy().view(np.float16).astype(np.float32)
        dmin = buf[:, 82:84].copy().view(np.float16).astype(np.float32)
        sc = (sc16 & 0x0F).astype(np.float32)
        mn = (sc16 >> 4).astype(np.float32)
        q_arr = np.empty((n_sb, 2, 8, 16), dtype=np.int32)
        st_arr = np.empty((n_sb, 2, 8, 16), dtype=np.float32)
        off_arr = np.empty((n_sb, 2, 8, 16), dtype=np.float32)
        for c in range(2):
            for sh in range(4):
                ib0, ib1 = c * 8 + 2 * sh, c * 8 + 2 * sh + 1
                q_arr[:, c, 2 * sh, :] = (qs[:, c, 0:16] >> (2 * sh)) & 0x03
                q_arr[:, c, 2 * sh + 1, :] = (qs[:, c, 16:32] >> (2 * sh)) & 0x03
                st_arr[:, c, 2 * sh, :] = d * sc[:, ib0 : ib0 + 1]
                st_arr[:, c, 2 * sh + 1, :] = d * sc[:, ib1 : ib1 + 1]
                off_arr[:, c, 2 * sh, :] = -dmin * mn[:, ib0 : ib0 + 1]
                off_arr[:, c, 2 * sh + 1, :] = -dmin * mn[:, ib1 : ib1 + 1]
        q_min, q_max = 0, 3
    elif qt == "IQ4_NL":
        is_lut = True
        n_blk = len(raw_ggml) // 18
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_blk, 18).copy()
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)  # (n_blk, 1)
        qs = buf[:, 2:18]
        q_arr = np.empty((n_blk, 32), dtype=np.int32)
        q_arr[:, 0:16] = qs & 0x0F
        q_arr[:, 16:32] = qs >> 4
        st_arr = np.broadcast_to(d, (n_blk, 32)).copy()
        off_arr = None
        lut_t = torch.tensor(KVALUES_IQ4NL, device=dev, dtype=torch.float32)
        q_min, q_max = 0, 15
    elif qt == "IQ4_XS":
        is_lut = True
        n_sb = len(raw_ggml) // 136
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 136).copy()
        d = buf[:, 0:2].copy().view(np.float16).astype(np.float32)
        sh = buf[:, 2:4].copy().view(np.uint16).reshape(n_sb)
        sl = buf[:, 4:8]
        qs = buf[:, 8:136].reshape(n_sb, 8, 16)
        q_arr = np.empty((n_sb, 8, 32), dtype=np.int32)
        st_arr = np.empty((n_sb, 8, 32), dtype=np.float32)
        for ib in range(8):
            lo4 = (sl[:, ib // 2] & 0x0F) if (ib % 2 == 0) else (sl[:, ib // 2] >> 4)
            hi2 = ((sh >> (2 * ib)) & 0x03).astype(np.uint8)
            ls = ((lo4 | (hi2 << 4)).astype(np.int32) - 32)[:, None].astype(np.float32)
            st_arr[:, ib, :] = d * ls
            q_arr[:, ib, 0:16] = qs[:, ib, :] & 0x0F
            q_arr[:, ib, 16:32] = qs[:, ib, :] >> 4
        off_arr = None
        lut_t = torch.tensor(KVALUES_IQ4NL, device=dev, dtype=torch.float32)
        q_min, q_max = 0, 15
    elif qt == "Q6_K":
        n_sb = len(raw_ggml) // 210
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 210).copy()
        ql = buf[:, 0:128].reshape(n_sb, 2, 64)
        qh = buf[:, 128:192].reshape(n_sb, 2, 32)
        sc = buf[:, 192:208].view(np.int8).astype(np.float32).reshape(n_sb, 2, 8)
        d = buf[:, 208:210].copy().view(np.float16).astype(np.float32)
        q_arr = np.empty((n_sb, 2, 128), dtype=np.int32)
        st_arr = np.empty((n_sb, 2, 128), dtype=np.float32)
        for c in range(2):
            q_arr[:, c, 0:32] = ((ql[:, c, 0:32] & 0x0F) | (((qh[:, c, 0:32] >> 0) & 0x03) << 4)).astype(np.int32) - 32
            q_arr[:, c, 32:64] = ((ql[:, c, 32:64] & 0x0F) | (((qh[:, c, 0:32] >> 2) & 0x03) << 4)).astype(np.int32) - 32
            q_arr[:, c, 64:96] = ((ql[:, c, 0:32] >> 4) | (((qh[:, c, 0:32] >> 4) & 0x03) << 4)).astype(np.int32) - 32
            q_arr[:, c, 96:128] = ((ql[:, c, 32:64] >> 4) | (((qh[:, c, 0:32] >> 6) & 0x03) << 4)).astype(np.int32) - 32
            st_arr[:, c, 0:32] = d * np.repeat(sc[:, c, 0:2], 16, axis=1)
            st_arr[:, c, 32:64] = d * np.repeat(sc[:, c, 2:4], 16, axis=1)
            st_arr[:, c, 64:96] = d * np.repeat(sc[:, c, 4:6], 16, axis=1)
            st_arr[:, c, 96:128] = d * np.repeat(sc[:, c, 6:8], 16, axis=1)
        off_arr = np.zeros((n_sb, 2, 128), dtype=np.float32)
        q_min, q_max = -32, 31
    elif qt == "Q8_0":
        n_blk = len(raw_ggml) // 34
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_blk, 34).copy()
        d = buf[:, :2].copy().view(np.float16).astype(np.float32)
        q_arr = buf[:, 2:].view(np.int8).astype(np.int32)
        st_arr = np.broadcast_to(d, (n_blk, 32)).copy()
        off_arr = np.zeros((n_blk, 32), dtype=np.float32)
        q_min, q_max = -127, 127
    else:
        return raw_ggml, unpack_ggml_tensor(raw_ggml, (m, n), qt, device=str(dev)), 0

    q_t = torch.from_numpy(q_arr.reshape(m, n)).to(device=dev, dtype=torch.long)
    st_t = torch.from_numpy(st_arr.reshape(m, n)).to(device=dev, dtype=torch.float32)
    if is_lut:
        assert lut_t is not None
        w_hat = st_t * lut_t[q_t]
    else:
        assert off_arr is not None
        off_t = torch.from_numpy(off_arr.reshape(m, n)).to(device=dev, dtype=torch.float32)
        w_hat = st_t * q_t.float() + off_t

    # Exact Row-Parallel DCD Sweeps with O(1) incremental gradient tracking G = (W_hat - W_tgt) @ H
    g_mat = (w_hat - w_tgt) @ h_mat  # (m, n)
    total_flips = 0
    for _ in range(max(1, sweeps)):
        sweep_flips = 0
        for j in range(n):
            qj = q_t[:, j]
            sj = st_t[:, j]
            gj = g_mat[:, j]
            hjj = h_diag[j]

            qp = torch.clamp(qj + 1, max=q_max)
            qm = torch.clamp(qj - 1, min=q_min)
            if is_lut:
                assert lut_t is not None
                cur_v = lut_t[qj]
                dp = sj * (lut_t[qp] - cur_v)
                dm = sj * (lut_t[qm] - cur_v)
            else:
                dp = sj * (qp - qj).float()
                dm = sj * (qm - qj).float()

            dl_p = 2.0 * dp * gj + hjj * (dp * dp)
            dl_m = 2.0 * dm * gj + hjj * (dm * dm)
            # Invalidate moves that don't actually change q (boundary clamp)
            dl_p = torch.where(qp != qj, dl_p, torch.zeros_like(dl_p))
            dl_m = torch.where(qm != qj, dl_m, torch.zeros_like(dl_m))

            take_p = (dl_p < -1e-10) & (dl_p <= dl_m)
            take_m = (dl_m < -1e-10) & (dl_m < dl_p)
            delta = torch.where(take_p, dp, torch.where(take_m, dm, torch.zeros_like(dp)))
            moved = take_p | take_m
            if moved.any():
                n_mv = int(moved.sum().item())
                sweep_flips += n_mv
                q_t[:, j] = torch.where(take_p, qp, torch.where(take_m, qm, qj))
                idx = torch.nonzero(moved, as_tuple=False).squeeze(1)
                g_mat[idx] += delta[idx].unsqueeze(1) * h_mat[j].unsqueeze(0)
        total_flips += sweep_flips
        if sweep_flips == 0:
            break

    if total_flips == 0:
        return raw_ggml, unpack_ggml_tensor(raw_ggml, (m, n), qt, device=str(dev)), 0

    # Pack ONLY the updated discrete codes back into the exact native `ggml` byte buffer!
    q_np = q_t.detach().cpu().numpy()
    if qt in ("Q4_K", "Q4_K_M"):
        q4 = q_np.astype(np.uint8).reshape(n_sb, 4, 2, 32)
        buf[:, 16:144] = ((q4[:, :, 0, :] & 0x0F) | ((q4[:, :, 1, :] & 0x0F) << 4)).reshape(n_sb, 128)
    elif qt == "Q2_K":
        q2 = q_np.astype(np.uint8).reshape(n_sb, 2, 8, 16)
        qs_64 = np.zeros((n_sb, 2, 32), dtype=np.uint8)
        for sh in range(4):
            qs_64[:, :, 0:16] |= (q2[:, :, 2 * sh, :] & 0x03) << (2 * sh)
            qs_64[:, :, 16:32] |= (q2[:, :, 2 * sh + 1, :] & 0x03) << (2 * sh)
        buf[:, 16:80] = qs_64.reshape(n_sb, 64)
    elif qt == "IQ4_NL":
        q4 = q_np.astype(np.uint8).reshape(n_blk, 32)
        buf[:, 2:18] = (q4[:, 0:16] & 0x0F) | ((q4[:, 16:32] & 0x0F) << 4)
    elif qt == "IQ4_XS":
        q4 = q_np.astype(np.uint8).reshape(n_sb, 8, 2, 16)
        buf[:, 8:136] = ((q4[:, :, 0, :] & 0x0F) | ((q4[:, :, 1, :] & 0x0F) << 4)).reshape(n_sb, 128)
    elif qt == "Q6_K":
        u6 = np.clip(q_np + 32, 0, 63).astype(np.uint8).reshape(n_sb, 2, 128)
        ql_out = np.zeros((n_sb, 2, 64), dtype=np.uint8)
        qh_out = np.zeros((n_sb, 2, 32), dtype=np.uint8)
        for c in range(2):
            q1 = u6[:, c, 0:32]
            q2 = u6[:, c, 32:64]
            q3 = u6[:, c, 64:96]
            q4 = u6[:, c, 96:128]
            ql_out[:, c, 0:32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
            ql_out[:, c, 32:64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
            qh_out[:, c, 0:32] = (
                ((q1 >> 4) & 0x03)
                | (((q2 >> 4) & 0x03) << 2)
                | (((q3 >> 4) & 0x03) << 4)
                | (((q4 >> 4) & 0x03) << 6)
            )
        buf[:, 0:128] = ql_out.reshape(n_sb, 128)
        buf[:, 128:192] = qh_out.reshape(n_sb, 64)
    elif qt == "Q8_0":
        buf[:, 2:] = np.clip(q_np, -127, 127).astype(np.int8).view(np.uint8).reshape(n_blk, 32)

    raw_out = buf.tobytes()
    return raw_out, unpack_ggml_tensor(raw_out, (m, n), qt, device=str(dev)), total_flips


def quantize_obc_ggml(
    weight: Any,
    qtype: str,
    *,
    hessian: Optional[Any] = None,
    calib_x: Optional[Any] = None,
    y_target: Optional[Any] = None,
    damp_ratio: float = 0.01,
    dcd_sweeps: int = 2,
    distill_steps: int = 40,
    distill_lr: float = 0.05,
    device: Optional[str] = None,
) -> tuple[bytes, Any, dict[str, float]]:
    """Quantize a 2D weight `(m, n)` directly into native `ggml` bytes via:
      1. Sub-Block Cholesky Inverse-Hessian OBC (`GPTQ/OBC`, step=32 for Q4_K/IQ4_XS/Q8_0, step=16 for Q2_K)
      2. Exact Vectorized Discrete Coordinate Descent (`dcd_sweeps > 0`, 0 STE bias!)
      3. Scale-Invariant Zero-Overhead Superblock Scale Self-Distillation (`distill_steps > 0`, ONLY FP16 `d`/`dmin`!)

    Optional `y_target` (`(T, m)`) enables Coupled BRECQ Block Reconstruction (absorbing upstream error)!
    """
    import torch

    qt = qtype.upper()
    if qt not in _PACKERS:
        raise ValueError(f"Unsupported OBC GGML type '{qtype}'; choose from {sorted(_PACKERS)}")
    pack_fn, unpack_fn, blk_size, _ = _PACKERS[qt]

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    w_orig = weight.detach().to(device=dev, dtype=torch.float32)
    m, n = int(w_orig.shape[0]), int(w_orig.shape[1])
    if n % blk_size != 0:
        raise ValueError(f"Input dimension n={n} must be divisible by {qt} super-block size {blk_size}")

    # Build damped Hessian H = 2 * X^T X + damp * I
    h_mat: Optional[torch.Tensor] = None
    x_cal: Optional[torch.Tensor] = None
    if calib_x is not None:
        x_cal = calib_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
        h_mat = (2.0 / max(float(x_cal.shape[0]), 1.0)) * (x_cal.T @ x_cal)
    elif hessian is not None:
        ht = hessian.detach().to(device=dev, dtype=torch.float32)
        if ht.ndim == 2 and ht.shape == (n, n):
            h_mat = ht.clone()
        elif ht.ndim == 1 and ht.shape[0] == n:
            h_mat = torch.diag(ht.clamp(min=1e-6))

    y_ref: Optional[torch.Tensor] = None
    if x_cal is not None:
        y_ref = y_target.detach().to(device=dev, dtype=torch.float32).reshape(-1, m) if y_target is not None else (x_cal @ w_orig.T)

    # Measure greedy baseline MSE before OBC/DCD/distillation
    raw_greedy = pack_fn(w_orig)
    w_greedy = unpack_fn(raw_greedy, (m, n), device=str(dev))
    if x_cal is not None and y_ref is not None:
        mse_greedy = float(((y_ref - x_cal @ w_greedy.T) ** 2).mean().item())
    else:
        mse_greedy = float(((w_orig - w_greedy) ** 2).mean().item())

    # Step 1: Sub-Block Cholesky Inverse-Hessian OBC Error Propagation directly into `ggml` sub-blocks!
    w_work = w_orig.clone()
    h_inv_upper: Optional[torch.Tensor] = None
    h_reg: Optional[torch.Tensor] = None
    if h_mat is not None:
        diag_mean = float(torch.diag(h_mat).mean().item())
        damp = max(damp_ratio * diag_mean, 1e-5)
        h_reg = h_mat + damp * torch.eye(n, device=dev, dtype=torch.float32)
        try:
            chol = torch.linalg.cholesky(h_reg)
            h_inv = torch.cholesky_inverse(chol)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
        except Exception:
            h_inv_upper = None

    obc_step = 16 if qt in ("Q2_K", "Q6_K") else 32
    q_cols = torch.empty((m, n), dtype=torch.float32, device=dev)
    for s in range(0, n, obc_step):
        e = s + obc_step
        w_blk = w_work[:, s:e]
        q_blk = _obc_subblock_quant(w_blk, qt)
        q_cols[:, s:e] = q_blk

        if h_inv_upper is not None and e < n:
            err_blk = w_blk - q_blk
            u_bb = h_inv_upper[s:e, s:e]
            u_br = h_inv_upper[s:e, e:]
            try:
                err_scaled = torch.linalg.solve_triangular(u_bb.T, err_blk.T, upper=False).T
                w_work[:, e:] -= err_scaled @ u_br
            except Exception:
                pass

    # Evaluate candidates in exact native `ggml` binary format and keep the best starting point!
    raw_obc_q = pack_fn(q_cols)
    w_obc_q = unpack_fn(raw_obc_q, (m, n), device=str(dev))
    raw_obc_w = pack_fn(w_work)
    w_obc_w = unpack_fn(raw_obc_w, (m, n), device=str(dev))

    def _eval_mse(w_cand: torch.Tensor) -> float:
        if x_cal is not None and y_ref is not None:
            return float(((y_ref - x_cal @ w_cand.T) ** 2).mean().item())
        return float(((w_orig - w_cand) ** 2).mean().item())

    best_raw, best_w, best_mse = raw_greedy, w_greedy, mse_greedy
    for cand_raw, cand_w in ((raw_obc_q, w_obc_q), (raw_obc_w, w_obc_w)):
        cm = _eval_mse(cand_w)
        if cm < best_mse:
            best_raw, best_w, best_mse = cand_raw, cand_w, cm

    # Step 2: Exact Vectorized Discrete Coordinate Descent (DCD) inside native `ggml` discrete grid!
    dcd_flips = 0
    if dcd_sweeps > 0 and h_reg is not None:
        raw_dcd, w_dcd, n_flips = dcd_refine_ggml_blocks(
            best_raw,
            w_orig,
            h_reg,
            qtype=qt,
            sweeps=dcd_sweeps,
            device=str(dev),
        )
        mse_dcd = _eval_mse(w_dcd)
        if mse_dcd <= best_mse:
            best_raw, best_w, best_mse = raw_dcd, w_dcd, mse_dcd
            dcd_flips = n_flips

    # Step 3: Scale-Invariant Zero-Overhead Superblock Scale Self-Distillation (ONLY FP16 `d` / `dmin`!)
    raw_final = best_raw
    w_final = best_w
    if distill_steps > 0 and x_cal is not None:
        raw_dist, w_dist = distill_ggml_scales_zero_overhead(
            best_raw,
            w_orig,
            x_cal,
            qtype=qt,
            y_target=y_ref,
            steps=distill_steps,
            lr=distill_lr,
            device=str(dev),
        )
        mse_dist = _eval_mse(w_dist)
        if mse_dist <= best_mse:
            raw_final, w_final, best_mse = raw_dist, w_dist, mse_dist

    if x_cal is not None and y_ref is not None:
        mse_final = float(((y_ref - x_cal @ w_final.T) ** 2).mean().item())
        sig_p = float((y_ref**2).mean().item())
    else:
        mse_final = float(((w_orig - w_final) ** 2).mean().item())
        sig_p = float((w_orig**2).mean().item())

    # Safety rollback: never return worse than greedy baseline!
    if mse_final > mse_greedy * 1.001:
        raw_final, w_final, mse_final = raw_greedy, w_greedy, mse_greedy

    import math

    sqnr_greedy = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_greedy, 1e-12))
    sqnr_final = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_final, 1e-12))
    metrics = {
        "qtype": qt,
        "mse_greedy": round(mse_greedy, 8),
        "mse_ultron_gguf": round(mse_final, 8),
        "mse_reduction_ratio": round(mse_greedy / max(mse_final, 1e-12), 3),
        "sqnr_greedy_db": round(sqnr_greedy, 2),
        "sqnr_ultron_gguf_db": round(sqnr_final, 2),
        "sqnr_gain_db": round(sqnr_final - sqnr_greedy, 2),
        "dcd_flips": int(dcd_flips),
        "bytes": len(raw_final),
    }
    return raw_final, w_final, metrics


# ---------------------------------------------------------------------------
# 2. Zero-Overhead Superblock Scale Self-Distillation (Optimizes ONLY `d`/`dmin`!)
# ---------------------------------------------------------------------------

def distill_ggml_scales_zero_overhead(
    raw_ggml: bytes,
    w_teacher: Any,
    calib_x: Any,
    *,
    qtype: str,
    y_target: Optional[Any] = None,
    steps: int = 40,
    lr: float = 0.03,
    device: str = "cpu",
) -> tuple[bytes, Any]:
    """Optimize ONLY the continuous FP16 super-block scales (`d`, `dmin`) inside standard `ggml` binary bytes!

    Because discrete nibbles & sub-block indices stay untouched and ONLY the existing FP16 header scales
    change, the output is 100% standard `.gguf` with ZERO extra bytes and ZERO runtime overhead in Ollama!
    """
    import torch

    qt = qtype.upper()
    dev = torch.device(device)
    m, n = int(w_teacher.shape[0]), int(w_teacher.shape[1])
    x = calib_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
    y_ref = (
        y_target.detach().to(device=dev, dtype=torch.float32).reshape(-1, m)
        if y_target is not None
        else (x @ w_teacher.detach().to(device=dev, dtype=torch.float32).T)
    )

    if qt in ("Q4_K", "Q4_K_M"):
        n_sb = len(raw_ggml) // 144
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 144).copy()
        d_init = buf[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        dmin_init = buf[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        sc12 = buf[:, 4:16]
        qs = buf[:, 16:144].reshape(n_sb, 4, 32)

        sc = np.zeros((n_sb, 8), dtype=np.float32)
        mn = np.zeros((n_sb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = sc12[:, j] & 63
            mn[:, j] = sc12[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (sc12[:, j + 4] & 0x0F) | ((sc12[:, j - 4] >> 6) << 4)
            mn[:, j] = (sc12[:, j + 4] >> 4) | ((sc12[:, j] >> 6) << 4)

        pos_term = np.empty((n_sb, 8, 32), dtype=np.float32)
        neg_term = np.empty((n_sb, 8, 32), dtype=np.float32)
        for c in range(4):
            pos_term[:, 2 * c, :] = sc[:, 2 * c : 2 * c + 1] * (qs[:, c, :] & 0x0F).astype(np.float32)
            pos_term[:, 2 * c + 1, :] = sc[:, 2 * c + 1 : 2 * c + 2] * (qs[:, c, :] >> 4).astype(np.float32)
            neg_term[:, 2 * c, :] = mn[:, 2 * c : 2 * c + 1]
            neg_term[:, 2 * c + 1, :] = mn[:, 2 * c + 1 : 2 * c + 2]

        pos_t = torch.from_numpy(pos_term.reshape(n_sb, 256)).to(dev)
        neg_t = torch.from_numpy(neg_term.reshape(n_sb, 256)).to(dev)
        d0 = torch.tensor(d_init, device=dev, dtype=torch.float32)
        dm0 = torch.tensor(dmin_init, device=dev, dtype=torch.float32)
        ad = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        adm = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ad, adm], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w_hat = ((d0 * ad).unsqueeze(1) * pos_t - (dm0 * adm).unsqueeze(1) * neg_t).reshape(m, n)
            loss = ((y_ref - x @ w_hat.T) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ad.clamp_(min=0.0, max=4.0)
                adm.clamp_(min=0.0, max=4.0)

        buf[:, 0:2] = (d0 * ad).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        buf[:, 2:4] = (dm0 * adm).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        raw_out = buf.tobytes()
        return raw_out, unpack_q4_k_blocks(raw_out, (m, n), device=str(dev))

    if qt == "Q2_K":
        n_sb = len(raw_ggml) // 84
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 84).copy()
        sc16 = buf[:, 0:16]
        qs = buf[:, 16:80].reshape(n_sb, 2, 32)
        d_init = buf[:, 80:82].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        dmin_init = buf[:, 82:84].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        sc = (sc16 & 0x0F).astype(np.float32)
        mn = (sc16 >> 4).astype(np.float32)

        pos_term = np.empty((n_sb, 2, 8, 16), dtype=np.float32)
        neg_term = np.empty((n_sb, 2, 8, 16), dtype=np.float32)
        for c in range(2):
            for sh in range(4):
                ib0, ib1 = c * 8 + 2 * sh, c * 8 + 2 * sh + 1
                pos_term[:, c, 2 * sh, :] = sc[:, ib0 : ib0 + 1] * ((qs[:, c, 0:16] >> (2 * sh)) & 0x03).astype(np.float32)
                pos_term[:, c, 2 * sh + 1, :] = sc[:, ib1 : ib1 + 1] * ((qs[:, c, 16:32] >> (2 * sh)) & 0x03).astype(np.float32)
                neg_term[:, c, 2 * sh, :] = mn[:, ib0 : ib0 + 1]
                neg_term[:, c, 2 * sh + 1, :] = mn[:, ib1 : ib1 + 1]

        pos_t = torch.from_numpy(pos_term.reshape(n_sb, 256)).to(dev)
        neg_t = torch.from_numpy(neg_term.reshape(n_sb, 256)).to(dev)
        d0 = torch.tensor(d_init, device=dev, dtype=torch.float32)
        dm0 = torch.tensor(dmin_init, device=dev, dtype=torch.float32)
        ad = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        adm = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ad, adm], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w_hat = ((d0 * ad).unsqueeze(1) * pos_t - (dm0 * adm).unsqueeze(1) * neg_t).reshape(m, n)
            loss = ((y_ref - x @ w_hat.T) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ad.clamp_(min=0.0, max=4.0)
                adm.clamp_(min=0.0, max=4.0)

        buf[:, 80:82] = (d0 * ad).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        buf[:, 82:84] = (dm0 * adm).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        raw_out = buf.tobytes()
        return raw_out, unpack_q2_k_blocks(raw_out, (m, n), device=str(dev))

    if qt == "IQ4_NL":
        n_blk = len(raw_ggml) // 18
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_blk, 18).copy()
        d_init = buf[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blk)
        qs = buf[:, 2:18]
        unit_w = np.empty((n_blk, 32), dtype=np.float32)
        unit_w[:, 0:16] = KVALUES_IQ4NL[qs & 0x0F]
        unit_w[:, 16:32] = KVALUES_IQ4NL[qs >> 4]
        unit_t = torch.from_numpy(unit_w).to(dev)
        d0 = torch.tensor(d_init, device=dev, dtype=torch.float32)
        ad = torch.ones((n_blk,), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ad], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w_hat = ((d0 * ad).unsqueeze(1) * unit_t).reshape(m, n)
            loss = ((y_ref - x @ w_hat.T) ** 2).mean()
            loss.backward()
            opt.step()
        buf[:, 0:2] = (d0 * ad).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_blk, 2)
        raw_out = buf.tobytes()
        return raw_out, unpack_iq4_nl_blocks(raw_out, (m, n), device=str(dev))

    if qt == "IQ4_XS":
        n_sb = len(raw_ggml) // 136
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 136).copy()
        d_init = buf[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        sh = buf[:, 2:4].copy().view(np.uint16).reshape(n_sb)
        sl = buf[:, 4:8]
        qs = buf[:, 8:136].reshape(n_sb, 8, 16)

        unit_w = np.empty((n_sb, 8, 32), dtype=np.float32)
        for ib in range(8):
            lo4 = (sl[:, ib // 2] & 0x0F) if (ib % 2 == 0) else (sl[:, ib // 2] >> 4)
            hi2 = ((sh >> (2 * ib)) & 0x03).astype(np.uint8)
            ls = ((lo4 | (hi2 << 4)).astype(np.int32) - 32)[:, None].astype(np.float32)
            unit_w[:, ib, 0:16] = ls * KVALUES_IQ4NL[qs[:, ib, :] & 0x0F]
            unit_w[:, ib, 16:32] = ls * KVALUES_IQ4NL[qs[:, ib, :] >> 4]

        unit_t = torch.from_numpy(unit_w.reshape(n_sb, 256)).to(dev)
        d0 = torch.tensor(d_init, device=dev, dtype=torch.float32)
        ad = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ad], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w_hat = ((d0 * ad).unsqueeze(1) * unit_t).reshape(m, n)
            loss = ((y_ref - x @ w_hat.T) ** 2).mean()
            loss.backward()
            opt.step()

        buf[:, 0:2] = (d0 * ad).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        raw_out = buf.tobytes()
        return raw_out, unpack_iq4_xs_blocks(raw_out, (m, n), device=str(dev))

    if qt == "Q6_K":
        n_sb = len(raw_ggml) // 210
        buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_sb, 210).copy()
        ql = buf[:, 0:128].reshape(n_sb, 2, 64)
        qh = buf[:, 128:192].reshape(n_sb, 2, 32)
        sc = buf[:, 192:208].view(np.int8).astype(np.float32).reshape(n_sb, 2, 8)
        d_init = buf[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_sb)
        unit_w = np.empty((n_sb, 2, 128), dtype=np.float32)
        for c in range(2):
            q1 = ((ql[:, c, 0:32] & 0x0F) | (((qh[:, c, 0:32] >> 0) & 0x03) << 4)).astype(np.float32) - 32.0
            q2 = ((ql[:, c, 32:64] & 0x0F) | (((qh[:, c, 0:32] >> 2) & 0x03) << 4)).astype(np.float32) - 32.0
            q3 = ((ql[:, c, 0:32] >> 4) | (((qh[:, c, 0:32] >> 4) & 0x03) << 4)).astype(np.float32) - 32.0
            q4 = ((ql[:, c, 32:64] >> 4) | (((qh[:, c, 0:32] >> 6) & 0x03) << 4)).astype(np.float32) - 32.0
            unit_w[:, c, 0:32] = np.repeat(sc[:, c, 0:2], 16, axis=1) * q1
            unit_w[:, c, 32:64] = np.repeat(sc[:, c, 2:4], 16, axis=1) * q2
            unit_w[:, c, 64:96] = np.repeat(sc[:, c, 4:6], 16, axis=1) * q3
            unit_w[:, c, 96:128] = np.repeat(sc[:, c, 6:8], 16, axis=1) * q4
        unit_t = torch.from_numpy(unit_w.reshape(n_sb, 256)).to(dev)
        d0 = torch.tensor(d_init, device=dev, dtype=torch.float32)
        ad = torch.ones((n_sb,), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([ad], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            w_hat = ((d0 * ad).unsqueeze(1) * unit_t).reshape(m, n)
            loss = ((y_ref - x @ w_hat.T) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ad.clamp_(min=0.0, max=4.0)
        buf[:, 208:210] = (d0 * ad).detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_sb, 2)
        raw_out = buf.tobytes()
        return raw_out, unpack_q6_k_blocks(raw_out, (m, n), device=str(dev))

    # Q8_0 (single scale d per 32-weight block)
    n_blk = len(raw_ggml) // 34
    buf = np.frombuffer(raw_ggml, dtype=np.uint8).reshape(n_blk, 34).copy()
    d_init = buf[:, :2].copy().view(np.float16).astype(np.float32).reshape(n_blk)
    qs_t = torch.from_numpy(buf[:, 2:].view(np.int8).astype(np.float32)).to(dev)
    d_param = torch.tensor(d_init, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([d_param], lr=lr * max(float(np.median(d_init)), 1e-4))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        w_hat = (d_param.unsqueeze(1) * qs_t).reshape(m, n)
        loss = ((y_ref - x @ w_hat.T) ** 2).mean()
        loss.backward()
        opt.step()
    buf[:, :2] = d_param.detach().cpu().to(torch.float16).numpy().view(np.uint8).reshape(n_blk, 2)
    raw_out = buf.tobytes()
    return raw_out, unpack_q8_0_blocks(raw_out, (m, n), device=str(dev))


# ---------------------------------------------------------------------------
# 3. GGUF v3 Binary Parser & Zero-Intermediate In-Place Tensor Patcher
# ---------------------------------------------------------------------------

_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass
class GGUFTensorEntry:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    rel_offset: int
    abs_offset: int


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_val(f, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _read_gguf_str(f)
    if vtype == 9:  # ARRAY
        elem_t, count = struct.unpack("<IQ", f.read(12))
        if elem_t in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_t] * count, 1)
            return None
        if elem_t == 8:
            # Fast zero-decode skip for large 150K-256K token string arrays (20x faster on FUSE/Drive!)
            for _ in range(count):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            return None
        for _ in range(count):
            _skip_gguf_val(f, elem_t)
        return None
    if vtype in _GGUF_SCALAR_SIZES:
        raw = f.read(_GGUF_SCALAR_SIZES[vtype])
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        return raw
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


_GGUF_SCALAR_UNPACK: dict[int, tuple[int, str]] = {
    0: (1, "<B"),   # UINT8
    1: (1, "<b"),   # INT8
    2: (2, "<H"),   # UINT16
    3: (2, "<h"),   # INT16
    4: (4, "<I"),   # UINT32
    5: (4, "<i"),   # INT32
    6: (4, "<f"),   # FLOAT32
    7: (1, "<?"),   # BOOL
    10: (8, "<Q"),  # UINT64
    11: (8, "<q"),  # INT64
    12: (8, "<d"),  # FLOAT64
}


def _read_gguf_scalar_or_str(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        return _skip_gguf_val(f, vtype)
    if vtype in _GGUF_SCALAR_UNPACK:
        sz, fmt = _GGUF_SCALAR_UNPACK[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def read_gguf_metadata(
    gguf_path: str | Path,
    *,
    wanted_keys: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Read scalar & string KV metadata from a GGUF v2/v3 header (0-decode skips large token arrays)."""
    p = Path(gguf_path)
    meta: dict[str, Any] = {}
    with p.open("rb", buffering=1024 * 1024) as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}): {p}")
        version, _, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if wanted_keys is not None and key not in wanted_keys:
                _skip_gguf_val(f, vtype)
                continue
            val = _read_gguf_scalar_or_str(f, vtype)
            if val is not None:
                meta[key] = val
    return meta


def inspect_gguf_tensors(gguf_path: str | Path) -> tuple[int, dict[str, GGUFTensorEntry]]:
    """Parse a real GGUF v2/v3 file header and return `(data_start_offset, {tensor_name: GGUFTensorEntry})`."""
    p = Path(gguf_path)
    with p.open("rb", buffering=1024 * 1024) as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}): {p}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")

        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _skip_gguf_val(f, vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        raw_entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _read_gguf_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            raw_entries.append((tname, tuple(int(x) for x in dims), int(gtype), int(rel_off)))

        pos = f.tell()
        rem = pos % alignment
        data_start = pos if rem == 0 else (pos + alignment - rem)

    entries = {
        name: GGUFTensorEntry(
            name=name,
            dims=dims,
            ggml_type=gtype,
            rel_offset=rel_off,
            abs_offset=data_start + rel_off,
        )
        for name, dims, gtype, rel_off in raw_entries
    }
    return data_start, entries


def patch_gguf_tensors_inplace(
    gguf_path: str | Path,
    tensor_payloads: dict[str, tuple[int, bytes]],
) -> dict[str, Any]:
    """Patch optimized `ggml` tensor byte payloads directly IN-PLACE inside a standard GGUF v3 file!

    `tensor_payloads`: `{gguf_tensor_name: (expected_ggml_type_id, exact_raw_bytes)}`.
    Validates exact byte bounds & matching `ggml_type` before writing so file integrity is 100% preserved.
    """
    p = Path(gguf_path)
    _, entries = inspect_gguf_tensors(p)
    file_size = p.stat().st_size

    # Compute exact byte span of every tensor from sorted offsets
    ordered = sorted(entries.values(), key=lambda e: e.abs_offset)
    max_span: dict[str, int] = {}
    for idx, ent in enumerate(ordered):
        nxt_off = ordered[idx + 1].abs_offset if idx + 1 < len(ordered) else file_size
        max_span[ent.name] = nxt_off - ent.abs_offset

    patched = 0
    bytes_written = 0
    with p.open("r+b") as f:
        for name, (exp_type, raw_bytes) in tensor_payloads.items():
            ent = entries.get(name)
            if ent is None or ent.ggml_type != exp_type:
                continue
            if len(raw_bytes) > max_span[name]:
                raise ValueError(
                    f"Payload for '{name}' ({len(raw_bytes)}B) exceeds tensor slot ({max_span[name]}B) in {p.name}"
                )
            f.seek(ent.abs_offset)
            f.write(raw_bytes)
            patched += 1
            bytes_written += len(raw_bytes)
        f.flush()
    return {"patched_tensors": patched, "bytes_written": bytes_written, "gguf_path": str(p)}


def write_minimal_gguf_v3(
    output_path: str | Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    *,
    alignment: int = 32,
) -> Path:
    """Write a 100% spec-compliant GGUF v3 binary file directly from quantized tensor byte payloads (zero intermediate!)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.ultron.tmp")

    def _enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_items = dict(metadata)
    kv_items.setdefault("general.alignment", int(alignment))

    with tmp.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_items)))
        for k, v in kv_items.items():
            f.write(_enc_str(k))
            if isinstance(v, bool):
                f.write(struct.pack("<IB", 7, 1 if v else 0))
            elif isinstance(v, int):
                f.write(struct.pack("<II", 4, int(v)))
            elif isinstance(v, float):
                f.write(struct.pack("<If", 6, float(v)))
            else:
                f.write(struct.pack("<I", 8))
                f.write(_enc_str(str(v)))

        rel_off = 0
        padded_payloads: list[bytes] = []
        for tname, dims, gtype, payload in tensors:
            f.write(_enc_str(tname))
            f.write(struct.pack("<I", len(dims)))
            # GGUF stores dimensions in reverse (innermost/cols first: ne[0] = n, ne[1] = m)
            f.write(struct.pack(f"<{len(dims)}Q", *[int(d) for d in dims]))
            f.write(struct.pack("<IQ", int(gtype), rel_off))
            pad = (-len(payload)) % alignment
            padded_payloads.append(payload + (b"\x00" * pad))
            rel_off += len(payload) + pad

        pos = f.tell()
        hdr_pad = (-pos) % alignment
        if hdr_pad:
            f.write(b"\x00" * hdr_pad)
        for blob in padded_payloads:
            f.write(blob)
        f.flush()
    tmp.replace(out)
    return out
