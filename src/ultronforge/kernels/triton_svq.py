"""ULTRON-X v5.1 Tiled Zero-Copy Byte-Aligned SVQ (2D / 3D / 4D) Fused Triton GPU GEMV Kernel.

Computes `Y = X_rot @ W_svq^T` directly from `uint8` codebook indices (`1 byte = D weights`), FP16 group scales,
and a tiny 1-2 KB L1-cached `(256, D)` FP16 codebook:
  - ZERO bit-packing, ZERO integer `/ 3`, `/ 5`, or `/ GROUP_SIZE` divisions (uses bit-shift for pow2 groups!)
  - Multi-row `BLOCK_M` tiling (`4x` fewer thread blocks launched per layer)
  - Zero-copy `expert_ids` indexing into full `(E, P)` MoE banks across grid `(cdiv(M, BLOCK_M), K)`.
  - Clean vectorized PyTorch fallback for CPU / non-Triton environments.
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


def _pow2_shift(v: int) -> int:
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return -1


if HAS_TRITON:

    @triton.jit
    def _svq_gemv_triton_kernel(
        x_ptr,          # (T, N)
        idx_ptr,        # (num_bytes,) uint8
        scale_ptr,      # (num_groups,) fp16
        cb_ptr,         # (256, D) fp16
        out_ptr,        # (T, M) fp32
        T,
        M: tl.constexpr,
        N: tl.constexpr,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUP_SHIFT: tl.constexpr,
        MAX_BYTES: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_mb = tl.program_id(0)
        pid_t = tl.program_id(1)
        if pid_t >= T:
            return
        x_row_ptr = x_ptr + pid_t * N
        m_base = pid_mb * BLOCK_M

        for mi in tl.static_range(0, BLOCK_M):
            m = m_base + mi
            if m < M:
                row_start = m * N
                row_end = row_start + N
                b_start = row_start // D
                b_end = (row_end + D - 1) // D
                acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
                for b_step in range(0, MAX_BYTES, BLOCK_B):
                    b_offs = b_start + b_step + tl.arange(0, BLOCK_B)
                    b_mask = b_offs < b_end
                    code = tl.load(idx_ptr + b_offs, mask=b_mask, other=0).to(tl.int32)
                    el0 = b_offs * D
                    c0 = el0 - row_start
                    for lane in tl.static_range(0, D):
                        el_l = el0 + lane
                        col_l = c0 + lane
                        m_l = (col_l >= 0) & (col_l < N)
                        x_l = tl.load(x_row_ptr + col_l, mask=m_l, other=0.0).to(tl.float32)
                        w_l = tl.load(cb_ptr + code * D + lane, mask=b_mask, other=0.0).to(tl.float32)
                        g_l = (el_l >> GROUP_SHIFT) if GROUP_SHIFT >= 0 else (el_l // GROUP_SIZE)
                        s_l = tl.load(scale_ptr + g_l, mask=m_l, other=0.0).to(tl.float32)
                        acc += x_l * (w_l * s_l)
                tl.store(out_ptr + pid_t * M + m, tl.sum(acc, axis=0))

    @triton.jit
    def _svq_batched_experts_triton_kernel(
        x_ptr,          # (1, N) if SHARED_X else (K, N)
        idx_ptr,        # (E, IDX_STRIDE) uint8
        scale_ptr,      # (E, SCALE_STRIDE) fp16
        cb_ptr,         # (256, D) fp16
        expert_ids_ptr, # (K,) int64
        out_ptr,        # (K, M) fp32
        K,
        IDX_STRIDE,
        SCALE_STRIDE,
        SHARED_X: tl.constexpr,
        USE_EXPERT_IDS: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUP_SHIFT: tl.constexpr,
        MAX_BYTES: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Tiled Zero-Copy K-Expert SVQ GEMV across grid `(cdiv(M, BLOCK_M), K)`."""
        pid_mb = tl.program_id(0)
        pid_k = tl.program_id(1)
        if pid_k >= K:
            return

        x_row = 0 if SHARED_X else pid_k
        e_row = tl.load(expert_ids_ptr + pid_k).to(tl.int64) if USE_EXPERT_IDS else pid_k.to(tl.int64)
        i_row_ptr = idx_ptr + e_row * IDX_STRIDE
        s_row_ptr = scale_ptr + e_row * SCALE_STRIDE
        x_row_ptr = x_ptr + x_row * N
        m_base = pid_mb * BLOCK_M

        for mi in tl.static_range(0, BLOCK_M):
            m = m_base + mi
            if m < M:
                row_start = m * N
                row_end = row_start + N
                b_start = row_start // D
                b_end = (row_end + D - 1) // D
                acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
                for b_step in range(0, MAX_BYTES, BLOCK_B):
                    b_offs = b_start + b_step + tl.arange(0, BLOCK_B)
                    b_mask = b_offs < b_end
                    code = tl.load(i_row_ptr + b_offs, mask=b_mask, other=0).to(tl.int32)
                    el0 = b_offs * D
                    c0 = el0 - row_start
                    for lane in tl.static_range(0, D):
                        el_l = el0 + lane
                        col_l = c0 + lane
                        m_l = (col_l >= 0) & (col_l < N)
                        x_l = tl.load(x_row_ptr + col_l, mask=m_l, other=0.0).to(tl.float32)
                        w_l = tl.load(cb_ptr + code * D + lane, mask=b_mask, other=0.0).to(tl.float32)
                        g_l = (el_l >> GROUP_SHIFT) if GROUP_SHIFT >= 0 else (el_l // GROUP_SIZE)
                        s_l = tl.load(s_row_ptr + g_l, mask=m_l, other=0.0).to(tl.float32)
                        acc += x_l * (w_l * s_l)
                tl.store(out_ptr + pid_k * M + m, tl.sum(acc, axis=0))


def svq_packed_gemv(
    x_rot: Any,
    idx: Any,
    scales: Any,
    codebook: Any,
    out_features: int,
    group_size: int,
) -> Any:
    """Compute `x_rot @ W_svq^T` via Tiled Byte-Aligned Triton SVQ kernel (or PyTorch fallback)."""
    import torch
    import torch.nn.functional as F

    t_cnt, n = int(x_rot.shape[0]), int(x_rot.shape[1])
    d = int(codebook.shape[1])
    if HAS_TRITON and x_rot.is_cuda and t_cnt <= 32:
        x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
        i_c = idx if idx.is_contiguous() else idx.contiguous()
        s_c = scales if scales.is_contiguous() else scales.contiguous()
        cb_c = codebook if codebook.is_contiguous() else codebook.contiguous()
        max_bytes = (n + d - 1) // d + 1
        block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
        block_m = 4
        g_eff = min(group_size, max(1, out_features * n))
        out_p = torch.empty((t_cnt, out_features), dtype=torch.float32, device=x_rot.device)
        grid = ((out_features + block_m - 1) // block_m, t_cnt)
        _svq_gemv_triton_kernel[grid](
            x_c,
            i_c,
            s_c,
            cb_c,
            out_p,
            t_cnt,
            M=out_features,
            N=n,
            D=d,
            GROUP_SIZE=g_eff,
            GROUP_SHIFT=_pow2_shift(g_eff),
            MAX_BYTES=max_bytes,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return out_p.to(x_rot.dtype)

    orig_len = out_features * n
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    rec_f = codebook.float()[idx.to(torch.long)].reshape(-1)[:orig_len]
    if pad:
        rec_f = F.pad(rec_f, (0, pad))
    w_mat = (rec_f.reshape(-1, g) * scales.float().unsqueeze(1)).reshape(-1)[:orig_len].reshape(out_features, n)
    return F.linear(x_rot.float(), w_mat).to(x_rot.dtype)


def svq_batched_experts_gemv(
    x_rot: Any,
    idx_bank: Any,
    scales_bank: Any,
    codebook: Any,
    out_features: int,
    group_size: int,
    *,
    shared_x: bool = False,
    expert_ids: Optional[Any] = None,
) -> Any:
    """Tiled Zero-Copy K-Expert SVQ GEMV `(K, M)` in a single GPU Triton kernel launch!"""
    import torch
    import torch.nn.functional as F

    use_eids = expert_ids is not None
    k_cnt = int(expert_ids.shape[0]) if use_eids else int(idx_bank.shape[0])
    n = int(x_rot.shape[1])
    d = int(codebook.shape[1])

    if HAS_TRITON and x_rot.is_cuda:
        x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
        i_c = idx_bank if idx_bank.is_contiguous() else idx_bank.contiguous()
        s_c = scales_bank if scales_bank.is_contiguous() else scales_bank.contiguous()
        cb_c = codebook if codebook.is_contiguous() else codebook.contiguous()
        e_c = expert_ids.to(torch.int64).contiguous() if use_eids else torch.empty(1, dtype=torch.int64, device=x_rot.device)
        max_bytes = (n + d - 1) // d + 1
        block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
        block_m = 4
        g_eff = min(group_size, max(1, out_features * n))
        out_p = torch.empty((k_cnt, out_features), dtype=torch.float32, device=x_rot.device)
        grid = ((out_features + block_m - 1) // block_m, k_cnt)
        _svq_batched_experts_triton_kernel[grid](
            x_c,
            i_c,
            s_c,
            cb_c,
            e_c,
            out_p,
            k_cnt,
            int(i_c.shape[1]),
            int(s_c.shape[1]),
            SHARED_X=shared_x,
            USE_EXPERT_IDS=use_eids,
            M=out_features,
            N=n,
            D=d,
            GROUP_SIZE=g_eff,
            GROUP_SHIFT=_pow2_shift(g_eff),
            MAX_BYTES=max_bytes,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return out_p.to(x_rot.dtype)

    idx_sel = idx_bank[expert_ids] if use_eids else idx_bank
    sc_sel = scales_bank[expert_ids] if use_eids else scales_bank
    orig_len = out_features * n
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    num_g = (orig_len + pad) // g
    rec_f = codebook.float()[idx_sel.to(torch.long)].reshape(k_cnt, -1)[:, :orig_len]
    if pad:
        rec_f = F.pad(rec_f, (0, pad))
    w_k = (rec_f.reshape(k_cnt, num_g, g) * sc_sel.float().unsqueeze(2)).reshape(k_cnt, -1)[:, :orig_len].reshape(k_cnt, out_features, n)
    if shared_x:
        return torch.einsum("n,kmn->km", x_rot[0].float(), w_k).to(x_rot.dtype)
    return torch.bmm(w_k, x_rot.float().unsqueeze(2)).squeeze(2).to(x_rot.dtype)
