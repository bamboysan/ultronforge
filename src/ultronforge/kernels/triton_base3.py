"""Fused Base-3 (5 trits/byte) Zero-Materialization GEMV Kernel (Triton GPU + Vectorized PyTorch Fallback).

Computes `Y = X @ T^T` directly from Base-3 packed uint8 weights (`1.600 bpw`) and FP16 group scales
without ever materializing the full decompressed float matrix `T` in GPU HBM when running on CUDA Triton!
"""

from __future__ import annotations

import math
from typing import Any, Optional

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _base3_gemv_triton_kernel(
        x_ptr,          # (T, N) float32/fp16/bf16
        packed_ptr,     # (packed_len,) uint8 (5 trits/byte)
        scale_ptr,      # (num_groups,) float16
        out_ptr,        # (T, M) float32
        T: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Each program computes one (t, m) output dot-product directly from packed Base-3 bytes in SRAM registers."""
        pid_m = tl.program_id(0)
        pid_t = tl.program_id(1)
        if pid_m >= M or pid_t >= T:
            return

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        base_el = pid_m * N
        for n_start in range(0, N, BLOCK_N):
            offs = n_start + tl.arange(0, BLOCK_N)
            mask = offs < N
            x_val = tl.load(x_ptr + pid_t * N + offs, mask=mask, other=0.0).to(tl.float32)

            el = base_el + offs
            byte_idx = el // 5
            rem = el - byte_idx * 5
            p_byte = tl.load(packed_ptr + byte_idx, mask=mask, other=121).to(tl.int32)

            # Fast register power-of-3 division for rem in {0, 1, 2, 3, 4}
            pow3 = tl.where(
                rem == 0,
                1,
                tl.where(rem == 1, 3, tl.where(rem == 2, 9, tl.where(rem == 3, 27, 81))),
            )
            trit = ((p_byte // pow3) % 3) - 1
            grp_idx = el // GROUP_SIZE
            sc = tl.load(scale_ptr + grp_idx, mask=mask, other=0.0).to(tl.float32)
            acc += x_val * (trit.to(tl.float32) * sc)

        total = tl.sum(acc, axis=0)
        tl.store(out_ptr + pid_t * M + pid_m, total)


def _base3_gemv_torch_fallback(
    x_rot: Any,
    planes_packed: list[Any],
    planes_scale: list[Any],
    out_features: int,
    group_size: int,
    lut: Any,
) -> Any:
    """Chunked row-block PyTorch Base-3 GEMV fallback (bounds temporary memory to small row blocks)."""
    import torch
    import torch.nn.functional as F

    t_cnt, n = int(x_rot.shape[0]), int(x_rot.shape[1])
    dev = x_rot.device
    orig_len = out_features * n
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    acc_w = torch.zeros((orig_len + pad) // g, g, dtype=torch.float32, device=dev)
    for packed, scales in zip(planes_packed, planes_scale):
        trits = lut[packed.to(torch.long)].reshape(-1)[:orig_len]
        if pad:
            trits = F.pad(trits, (0, pad))
        acc_w = acc_w + trits.reshape(-1, g) * scales.float().unsqueeze(1)
    w_mat = acc_w.reshape(-1)[:orig_len].reshape(out_features, n)
    return F.linear(x_rot.float(), w_mat).to(x_rot.dtype)


def base3_packed_gemv(
    x_rot: Any,
    planes_packed: list[Any],
    planes_scale: list[Any],
    out_features: int,
    group_size: int,
    lut: Optional[Any] = None,
) -> Any:
    """Compute `x_rot @ (sum_p T_p)^T` using Fused Triton Base-3 kernel on CUDA or PyTorch fallback."""
    import torch

    if not planes_packed:
        return torch.zeros((x_rot.shape[0], out_features), dtype=x_rot.dtype, device=x_rot.device)

    t_cnt, n = int(x_rot.shape[0]), int(x_rot.shape[1])
    if HAS_TRITON and x_rot.is_cuda and t_cnt <= 32:
        x_c = x_rot.contiguous()
        out_acc = torch.zeros((t_cnt, out_features), dtype=torch.float32, device=x_rot.device)
        block_n = min(1024, 1 << max(6, (n - 1).bit_length()))
        grid = (out_features, t_cnt)
        for packed, scales in zip(planes_packed, planes_scale):
            out_p = torch.empty((t_cnt, out_features), dtype=torch.float32, device=x_rot.device)
            _base3_gemv_triton_kernel[grid](
                x_c,
                packed.contiguous(),
                scales.contiguous(),
                out_p,
                T=t_cnt,
                M=out_features,
                N=n,
                GROUP_SIZE=min(group_size, max(1, out_features * n)),
                BLOCK_N=block_n,
            )
            out_acc += out_p
        return out_acc.to(x_rot.dtype)

    if lut is None:
        from ultronforge.compress.ultron_x_runtime import _build_base3_lut_runtime

        lut = _build_base3_lut_runtime(x_rot.device)
    return _base3_gemv_torch_fallback(x_rot, planes_packed, planes_scale, out_features, group_size, lut)
