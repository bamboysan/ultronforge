"""OCP Microscaling MXFP4 (E2M1 + UE8M0) & NVFP4 (E2M1 + FP8 E4M3) On-the-Fly Dequantizer & Quantizer.

Enables UltronForge to ingest modern 4-bit QAT / Microscaling frontier checkpoints (2D Dense and
3D Fused MoE checkpoints using either flat `(..., N//2)` or blocked `(..., num_blocks, 16)` layouts)
and convert/compress them seamlessly into ULTRON-X, FP8, or GGUF outputs.
"""

from __future__ import annotations

from typing import Any, Optional

# Exact OCP Microscaling FP4 E2M1 lookup table (indices 0..15)
FP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _unpack_e2m1_nibbles_pt(packed_u8: Any) -> Any:
    """Unpack uint8 tensor containing 2 FP4 E2M1 nibbles/byte (low nibble first) -> float32 tensor with last dim x2."""
    import torch

    lut = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    unpacked = torch.stack([lut[lo], lut[hi]], dim=-1)
    return unpacked.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def dequantize_mxfp4_pt(
    blocks: Any,
    scales_ue8m0: Any,
    *,
    block_size: int = 32,
    out_dtype: Optional[Any] = None,
) -> Any:
    """Dequantize OCP MXFP4 (`E2M1` + `UE8M0` exponent scales) into float32/bf16/fp16.

    Automatically supports BOTH standard Hugging Face MXFP4 tensor layouts:
      1. Blocked layout: `blocks` `(..., num_blocks, block_size//2)` uint8, `scales` `(..., num_blocks)` uint8
      2. Flat layout:    `blocks` `(..., N//2)` uint8, `scales` `(..., N//block_size)` uint8
    """
    import torch

    vals = _unpack_e2m1_nibbles_pt(blocks)  # (..., num_blocks, 32) or (..., N)
    # Decode UE8M0 unsigned 8-bit exponent-only scales: 2^(exp - 127), guarding 255 (NaN) -> 0.0
    sc_u8 = scales_ue8m0.to(device=blocks.device, dtype=torch.int32)
    is_nan = sc_u8 >= 255
    sc_exp = torch.where(is_nan, torch.zeros_like(sc_u8), sc_u8 - 127)
    scales_f32 = torch.where(is_nan, torch.zeros((), dtype=torch.float32, device=blocks.device), torch.pow(2.0, sc_exp.float()))

    if vals.ndim == scales_f32.ndim + 1 and vals.shape[:-1] == scales_f32.shape:
        # Blocked layout: (..., num_blocks, block_size) * (..., num_blocks, 1) -> (..., num_blocks * block_size)
        deq = (vals * scales_f32.unsqueeze(-1)).reshape(*vals.shape[:-2], vals.shape[-2] * vals.shape[-1])
    else:
        # Flat layout: (..., N) with scales (..., num_blocks)
        n = int(vals.shape[-1])
        num_blocks = int(scales_f32.shape[-1])
        blk = max(1, (n + num_blocks - 1) // num_blocks)
        deq = vals * scales_f32.repeat_interleave(blk, dim=-1)[..., :n]

    return deq.to(out_dtype) if out_dtype is not None else deq


def dequantize_nvfp4_pt(
    packed_u8: Any,
    block_scales: Any,
    *,
    tensor_scale: Optional[Any] = None,
    block_size: int = 16,
    out_dtype: Optional[Any] = None,
) -> Any:
    """Dequantize NVFP4 (`E2M1` + FP8 E4M3 / float block scales over 16-element blocks + optional global scale)."""
    vals = _unpack_e2m1_nibbles_pt(packed_u8)
    sc = block_scales.to(device=packed_u8.device).float()
    if vals.ndim == sc.ndim + 1 and vals.shape[:-1] == sc.shape:
        deq = (vals * sc.unsqueeze(-1)).reshape(*vals.shape[:-2], vals.shape[-2] * vals.shape[-1])
    else:
        n = int(vals.shape[-1])
        num_blocks = int(sc.shape[-1])
        blk = max(1, (n + num_blocks - 1) // num_blocks)
        deq = vals * sc.repeat_interleave(blk, dim=-1)[..., :n]
    if tensor_scale is not None:
        deq = deq * tensor_scale.to(device=packed_u8.device).float().reshape(-1)[0]
    return deq.to(out_dtype) if out_dtype is not None else deq


def quantize_mxfp4_pt(tensor: Any, *, block_size: int = 32, blocked_layout: bool = False) -> tuple[Any, Any]:
    """Quantize any float tensor (2D or 3D, last dim divisible by `block_size`) into OCP MXFP4 `(blocks_u8, scales_ue8m0)`.

    Primarily used for bit-exact MXFP4 verification, testing, and microscaling pipeline roundtrips.
    """
    import torch

    wf = tensor.float()
    n = int(wf.shape[-1])
    if n % block_size != 0:
        raise ValueError(f"Last dimension ({n}) must be divisible by MXFP4 block_size ({block_size}).")

    num_blocks = n // block_size
    grouped = wf.reshape(*wf.shape[:-1], num_blocks, block_size)
    max_abs = grouped.abs().amax(dim=-1).clamp(min=1e-30)
    # Largest power-of-2 scale so max_abs / scale <= 6.0 (max representable E2M1 magnitude)
    exp_unbiased = torch.ceil(torch.log2(max_abs / 6.0)).to(torch.int32).clamp(-127, 127)
    scales_ue8m0 = (exp_unbiased + 127).to(torch.uint8)
    scale_f32 = torch.pow(2.0, exp_unbiased.float()).unsqueeze(-1)

    scaled = (grouped / scale_f32).clamp(-6.0, 6.0)
    lut = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=wf.device)
    # Nearest E2M1 code per element
    diffs = (scaled.unsqueeze(-1) - lut).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8)  # (..., num_blocks, block_size)
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    packed = (lo | (hi << 4)).contiguous()  # (..., num_blocks, block_size // 2)
    if not blocked_layout:
        packed = packed.reshape(*wf.shape[:-1], n // 2).contiguous()
    return packed, scales_ue8m0.contiguous()
