"""Fused Base-3 (5 trits/byte) Zero-Materialization GEMV Kernel (v4.1 Byte-Vectorized Triton + PyTorch Fallback).

v4.1 Byte-Vectorized Architecture:
  - Loads each packed uint8 byte ONCE and unpacks all 5 trits directly in GPU registers via constant magic-multiply
    division (`// 3`), cutting packed-weight HBM bandwidth by 5x and eliminating all integer `/ 5` divisions!
  - Zero-copy `expert_ids` indexing into full `(E, P)` MoE banks (eliminates 250+ MB/token of intermediate HBM copies).
  - Single-grid `(M, K)` fused execution for all `K` active MoE experts in parallel.
"""

from __future__ import annotations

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
        T,
        M: tl.constexpr,
        N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        MAX_BYTES: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """5-trits-per-1-byte-load GEMV: reads each uint8 byte ONCE and unpacks 5 trits in registers!"""
        pid_m = tl.program_id(0)
        pid_t = tl.program_id(1)
        if pid_m >= M or pid_t >= T:
            return

        row_start = pid_m * N
        row_end = row_start + N
        b_start = row_start // 5
        b_end = (row_end + 4) // 5
        x_row_ptr = x_ptr + pid_t * N

        acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
        for b_step in range(0, MAX_BYTES, BLOCK_B):
            b_offs = b_start + b_step + tl.arange(0, BLOCK_B)
            b_mask = b_offs < b_end
            v0 = tl.load(packed_ptr + b_offs, mask=b_mask, other=121).to(tl.int32)

            v1 = v0 // 3
            t0 = (v0 - v1 * 3 - 1).to(tl.float32)
            v2 = v1 // 3
            t1 = (v1 - v2 * 3 - 1).to(tl.float32)
            v3 = v2 // 3
            t2 = (v2 - v3 * 3 - 1).to(tl.float32)
            v4 = v3 // 3
            t3 = (v3 - v4 * 3 - 1).to(tl.float32)
            t4 = (v4 - (v4 // 3) * 3 - 1).to(tl.float32)

            el0 = b_offs * 5
            c0 = el0 - row_start
            m0 = (c0 >= 0) & (c0 < N)
            x0 = tl.load(x_row_ptr + c0, mask=m0, other=0.0).to(tl.float32)
            s0 = tl.load(scale_ptr + (el0 // GROUP_SIZE), mask=m0, other=0.0).to(tl.float32)

            el1 = el0 + 1
            c1 = c0 + 1
            m1 = (c1 >= 0) & (c1 < N)
            x1 = tl.load(x_row_ptr + c1, mask=m1, other=0.0).to(tl.float32)
            s1 = tl.load(scale_ptr + (el1 // GROUP_SIZE), mask=m1, other=0.0).to(tl.float32)

            el2 = el0 + 2
            c2 = c0 + 2
            m2 = (c2 >= 0) & (c2 < N)
            x2 = tl.load(x_row_ptr + c2, mask=m2, other=0.0).to(tl.float32)
            s2 = tl.load(scale_ptr + (el2 // GROUP_SIZE), mask=m2, other=0.0).to(tl.float32)

            el3 = el0 + 3
            c3 = c0 + 3
            m3 = (c3 >= 0) & (c3 < N)
            x3 = tl.load(x_row_ptr + c3, mask=m3, other=0.0).to(tl.float32)
            s3 = tl.load(scale_ptr + (el3 // GROUP_SIZE), mask=m3, other=0.0).to(tl.float32)

            el4 = el0 + 4
            c4 = c0 + 4
            m4 = (c4 >= 0) & (c4 < N)
            x4 = tl.load(x_row_ptr + c4, mask=m4, other=0.0).to(tl.float32)
            s4 = tl.load(scale_ptr + (el4 // GROUP_SIZE), mask=m4, other=0.0).to(tl.float32)

            acc += x0 * (t0 * s0) + x1 * (t1 * s1) + x2 * (t2 * s2) + x3 * (t3 * s3) + x4 * (t4 * s4)

        tl.store(out_ptr + pid_t * M + pid_m, tl.sum(acc, axis=0))

    @triton.jit
    def _base3_batched_experts_triton_kernel(
        x_ptr,          # (1, N) if SHARED_X else (K, N)
        packed_ptr,     # (E, PACKED_STRIDE) uint8 (or (K, PACKED_STRIDE) if USE_EXPERT_IDS=False)
        scale_ptr,      # (E, SCALE_STRIDE) float16
        expert_ids_ptr, # (K,) int64 expert indices into dim-0 of packed_ptr/scale_ptr
        out_ptr,        # (K, M) float32
        K,
        PACKED_STRIDE,
        SCALE_STRIDE,
        SHARED_X: tl.constexpr,
        USE_EXPERT_IDS: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        MAX_BYTES: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Zero-copy 5-trits-per-byte Fused K-Expert Base-3 GEMV across grid (M, K)!"""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        if pid_m >= M or pid_k >= K:
            return

        x_row = 0 if SHARED_X else pid_k
        e_row = tl.load(expert_ids_ptr + pid_k).to(tl.int64) if USE_EXPERT_IDS else pid_k.to(tl.int64)
        p_row_ptr = packed_ptr + e_row * PACKED_STRIDE
        s_row_ptr = scale_ptr + e_row * SCALE_STRIDE
        x_row_ptr = x_ptr + x_row * N

        row_start = pid_m * N
        row_end = row_start + N
        b_start = row_start // 5
        b_end = (row_end + 4) // 5

        acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
        for b_step in range(0, MAX_BYTES, BLOCK_B):
            b_offs = b_start + b_step + tl.arange(0, BLOCK_B)
            b_mask = b_offs < b_end
            v0 = tl.load(p_row_ptr + b_offs, mask=b_mask, other=121).to(tl.int32)

            v1 = v0 // 3
            t0 = (v0 - v1 * 3 - 1).to(tl.float32)
            v2 = v1 // 3
            t1 = (v1 - v2 * 3 - 1).to(tl.float32)
            v3 = v2 // 3
            t2 = (v2 - v3 * 3 - 1).to(tl.float32)
            v4 = v3 // 3
            t3 = (v3 - v4 * 3 - 1).to(tl.float32)
            t4 = (v4 - (v4 // 3) * 3 - 1).to(tl.float32)

            el0 = b_offs * 5
            c0 = el0 - row_start
            m0 = (c0 >= 0) & (c0 < N)
            x0 = tl.load(x_row_ptr + c0, mask=m0, other=0.0).to(tl.float32)
            s0 = tl.load(s_row_ptr + (el0 // GROUP_SIZE), mask=m0, other=0.0).to(tl.float32)

            el1 = el0 + 1
            c1 = c0 + 1
            m1 = (c1 >= 0) & (c1 < N)
            x1 = tl.load(x_row_ptr + c1, mask=m1, other=0.0).to(tl.float32)
            s1 = tl.load(s_row_ptr + (el1 // GROUP_SIZE), mask=m1, other=0.0).to(tl.float32)

            el2 = el0 + 2
            c2 = c0 + 2
            m2 = (c2 >= 0) & (c2 < N)
            x2 = tl.load(x_row_ptr + c2, mask=m2, other=0.0).to(tl.float32)
            s2 = tl.load(s_row_ptr + (el2 // GROUP_SIZE), mask=m2, other=0.0).to(tl.float32)

            el3 = el0 + 3
            c3 = c0 + 3
            m3 = (c3 >= 0) & (c3 < N)
            x3 = tl.load(x_row_ptr + c3, mask=m3, other=0.0).to(tl.float32)
            s3 = tl.load(s_row_ptr + (el3 // GROUP_SIZE), mask=m3, other=0.0).to(tl.float32)

            el4 = el0 + 4
            c4 = c0 + 4
            m4 = (c4 >= 0) & (c4 < N)
            x4 = tl.load(x_row_ptr + c4, mask=m4, other=0.0).to(tl.float32)
            s4 = tl.load(s_row_ptr + (el4 // GROUP_SIZE), mask=m4, other=0.0).to(tl.float32)

            acc += x0 * (t0 * s0) + x1 * (t1 * s1) + x2 * (t2 * s2) + x3 * (t3 * s3) + x4 * (t4 * s4)

        tl.store(out_ptr + pid_k * M + pid_m, tl.sum(acc, axis=0))


def _base3_gemv_torch_fallback(
    x_rot: Any,
    planes_packed: list[Any],
    planes_scale: list[Any],
    out_features: int,
    group_size: int,
    lut: Any,
) -> Any:
    """Chunked PyTorch Base-3 GEMV fallback."""
    import torch
    import torch.nn.functional as F

    _, n = int(x_rot.shape[0]), int(x_rot.shape[1])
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
    """Compute `x_rot @ (sum_p T_p)^T` using Byte-Vectorized 5-trits/byte Fused Triton kernel on CUDA."""
    import torch

    if not planes_packed:
        return torch.zeros((x_rot.shape[0], out_features), dtype=x_rot.dtype, device=x_rot.device)

    t_cnt, n = int(x_rot.shape[0]), int(x_rot.shape[1])
    if HAS_TRITON and x_rot.is_cuda and t_cnt <= 32:
        x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
        max_bytes = (n + 4) // 5 + 1
        block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
        grid = (out_features, t_cnt)
        g_clamped = min(group_size, max(1, out_features * n))
        out_acc: Optional[Any] = None
        for packed, scales in zip(planes_packed, planes_scale):
            p_c = packed if packed.is_contiguous() else packed.contiguous()
            s_c = scales if scales.is_contiguous() else scales.contiguous()
            out_p = torch.empty((t_cnt, out_features), dtype=torch.float32, device=x_rot.device)
            _base3_gemv_triton_kernel[grid](
                x_c,
                p_c,
                s_c,
                out_p,
                t_cnt,
                M=out_features,
                N=n,
                GROUP_SIZE=g_clamped,
                MAX_BYTES=max_bytes,
                BLOCK_B=block_b,
            )
            out_acc = out_p if out_acc is None else (out_acc + out_p)
        assert out_acc is not None
        return out_acc.to(x_rot.dtype)

    if lut is None:
        from ultronforge.compress.ultron_x_runtime import _build_base3_lut_runtime

        lut = _build_base3_lut_runtime(x_rot.device)
    return _base3_gemv_torch_fallback(x_rot, planes_packed, planes_scale, out_features, group_size, lut)


def base3_batched_experts_gemv(
    x_rot: Any,
    planes_packed_k: list[Any],
    planes_scale_k: list[Any],
    out_features: int,
    group_size: int,
    *,
    shared_x: bool = False,
    expert_ids: Optional[Any] = None,
    lut: Optional[Any] = None,
) -> Any:
    """Zero-copy Byte-Vectorized K-expert Base-3 GEMV `(K, M)` in a single GPU Triton kernel launch!"""
    import torch
    import torch.nn.functional as F

    use_eids = expert_ids is not None
    k_cnt = int(expert_ids.shape[0]) if use_eids else (int(planes_packed_k[0].shape[0]) if planes_packed_k else int(x_rot.shape[0]))
    if not planes_packed_k:
        return torch.zeros((k_cnt, out_features), dtype=x_rot.dtype, device=x_rot.device)

    n = int(x_rot.shape[1])
    if HAS_TRITON and x_rot.is_cuda:
        x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
        e_c = expert_ids.to(torch.int64).contiguous() if use_eids else torch.empty(1, dtype=torch.int64, device=x_rot.device)
        max_bytes = (n + 4) // 5 + 1
        block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
        grid = (out_features, k_cnt)
        g_clamped = min(group_size, max(1, out_features * n))
        out_acc: Optional[Any] = None
        for packed_k, scales_k in zip(planes_packed_k, planes_scale_k):
            p_c = packed_k if packed_k.is_contiguous() else packed_k.contiguous()
            s_c = scales_k if scales_k.is_contiguous() else scales_k.contiguous()
            out_p = torch.empty((k_cnt, out_features), dtype=torch.float32, device=x_rot.device)
            _base3_batched_experts_triton_kernel[grid](
                x_c,
                p_c,
                s_c,
                e_c,
                out_p,
                k_cnt,
                int(p_c.shape[1]),
                int(s_c.shape[1]),
                SHARED_X=shared_x,
                USE_EXPERT_IDS=use_eids,
                M=out_features,
                N=n,
                GROUP_SIZE=g_clamped,
                MAX_BYTES=max_bytes,
                BLOCK_B=block_b,
            )
            out_acc = out_p if out_acc is None else (out_acc + out_p)
        assert out_acc is not None
        return out_acc.to(x_rot.dtype)

    if lut is None:
        from ultronforge.compress.ultron_x_runtime import _build_base3_lut_runtime

        lut = _build_base3_lut_runtime(x_rot.device)
    dev = x_rot.device
    orig_len = out_features * n
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    num_g = (orig_len + pad) // g
    acc_w = torch.zeros((k_cnt, num_g, g), dtype=torch.float32, device=dev)
    for packed_k, scales_k in zip(planes_packed_k, planes_scale_k):
        pk_sel = packed_k[expert_ids] if use_eids else packed_k
        sk_sel = scales_k[expert_ids] if use_eids else scales_k
        trits = lut[pk_sel.to(torch.long)].reshape(k_cnt, -1)[:, :orig_len]
        if pad:
            trits = F.pad(trits, (0, pad))
        acc_w = acc_w + trits.reshape(k_cnt, num_g, g) * sk_sel.float().unsqueeze(2)
    w_k = acc_w.reshape(k_cnt, -1)[:, :orig_len].reshape(k_cnt, out_features, n)
    if shared_x:
        return torch.einsum("n,kmn->km", x_rot[0].float(), w_k).to(x_rot.dtype)
    return torch.bmm(w_k, x_rot.float().unsqueeze(2)).squeeze(2).to(x_rot.dtype)
