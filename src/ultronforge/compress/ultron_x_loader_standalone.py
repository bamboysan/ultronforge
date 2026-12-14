"""ULTRON-X HSR-Codec v5.0 Standalone On-the-Fly Low-VRAM PyTorch Loader (Auto-bundled by UltronForge).

Runs massive 100GB-600GB+ Sparse MoE (3D Fused & 2D Separated-Expert DeltaMoE) + PLE + Dense models
compressed by ULTRON-X (v5.0 Byte-Aligned Adaptive SVQ & v4.x Base-3) directly inside bounded GPU VRAM
by keeping weights compressed in memory, computing Zero-Materialization Factored MoE GEMV on active experts,
and optionally paging cold experts through a Zipfian Hot-Expert LRU Cache with async CUDA-stream prefetching.

Example:
    from ultron_x_loader import load_ultron_x_model, run_quick_intelligence_suite
    model, tokenizer = load_ultron_x_model("./ultron_x_checkpoint")
    run_quick_intelligence_suite(model, tokenizer)
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _build_base3_lut(device: torch.device) -> torch.Tensor:
    rows = []
    for b in range(256):
        if b < 243:
            v = b
            row = []
            for _ in range(5):
                row.append((v % 3) - 1)
                v //= 3
            rows.append(row)
        else:
            rows.append([0, 0, 0, 0, 0])
    return torch.tensor(rows, dtype=torch.float32, device=device)


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (int(n), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    res = (h / math.sqrt(float(n))).to(dtype).contiguous()
    _HADAMARD_CACHE[key] = res
    return res


def _block_hadamard(x: torch.Tensor, max_block: int = 128) -> torch.Tensor:
    dim = x.shape[-1]
    blk = 1
    while blk * 2 <= max_block and dim % (blk * 2) == 0:
        blk *= 2
    if blk <= 1:
        pow2 = 1 << (dim.bit_length() - 1)
        bsz = min(pow2, max_block)
        h = _hadamard_matrix(bsz, x.device, x.dtype)
        usable = (dim // bsz) * bsz
        out = x.clone()
        out[..., :usable] = (x[..., :usable].reshape(*x.shape[:-1], usable // bsz, bsz) @ h).reshape(*x.shape[:-1], usable)
        return out
    h = _hadamard_matrix(blk, x.device, x.dtype)
    return (x.reshape(*x.shape[:-1], dim // blk, blk) @ h).reshape_as(x)


def _unpack_ternary_planes(
    packed_planes: list[torch.Tensor],
    scale_planes: list[torch.Tensor],
    shape: tuple[int, int],
    group_size: int,
    lut: torch.Tensor,
) -> torch.Tensor:
    orig_len = shape[0] * shape[1]
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    acc = torch.zeros((orig_len + pad) // g, g, dtype=torch.float32, device=lut.device)
    for packed, scales in zip(packed_planes, scale_planes):
        t = lut[packed.to(torch.long)].reshape(-1)[:orig_len]
        if pad:
            t = F.pad(t, (0, pad))
        acc = acc + t.reshape(-1, g) * scales.float().unsqueeze(1)
    return acc.reshape(-1)[:orig_len].reshape(shape)


def _dequant_svq_mat(
    idx: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    shape: tuple[int, int],
    group_size: int,
) -> torch.Tensor:
    orig_len = shape[0] * shape[1]
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    rec = codebook.float()[idx.to(torch.long)].reshape(-1)[:orig_len]
    if pad:
        rec = F.pad(rec, (0, pad))
    return (rec.reshape(-1, g) * scales.float().unsqueeze(1)).reshape(-1)[:orig_len].reshape(shape)


def _unpack_ngram_rows_svq(
    svq_idx: torch.Tensor,
    svq_scale: torch.Tensor,
    svq_cb_f: torch.Tensor,
    row_ids: torch.Tensor,
    width: int,
    group_size: int,
    hadamard_block: int,
    h_mat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    k = int(row_ids.numel())
    if k == 0:
        return torch.empty((0, width), dtype=torch.float32, device=svq_cb_f.device)
    ids = row_ids.to(device=svq_cb_f.device, dtype=torch.long).reshape(-1)
    rot = svq_cb_f[svq_idx[ids].to(torch.long)].reshape(k, -1)[:, :width]
    sc = svq_scale[ids].float()
    if sc.shape[1] == 1:
        rot = rot * sc
    else:
        rot = (rot.reshape(k, sc.shape[1], group_size) * sc.unsqueeze(2)).reshape(k, width)
    if h_mat is not None and width == h_mat.shape[0]:
        return rot @ h_mat
    return _block_hadamard(rot, max_block=hadamard_block)


def _unpack_ngram_rows(
    packed_planes: list[torch.Tensor],
    scale_planes: list[torch.Tensor],
    row_ids: torch.Tensor,
    width: int,
    group_size: int,
    hadamard_block: int,
    lut: torch.Tensor,
    h_mat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    k = int(row_ids.numel())
    if k == 0:
        return torch.empty((0, width), dtype=torch.float32, device=lut.device)
    ids = row_ids.to(device=lut.device, dtype=torch.long).reshape(-1)
    g = math.gcd(width, min(group_size, max(1, width))) or 1
    groups_per_row = width // g
    start_el = ids * width
    start_byte = torch.div(start_el, 5, rounding_mode="floor")
    bit_offset = start_el - start_byte * 5
    max_bytes = (width + 8) // 5
    byte_range = torch.arange(max_bytes, device=lut.device, dtype=torch.long).unsqueeze(0)
    col_range = torch.arange(width, device=lut.device, dtype=torch.long).unsqueeze(0)
    col_idx = bit_offset.unsqueeze(1) + col_range
    grp_range = torch.arange(groups_per_row, device=lut.device, dtype=torch.long).unsqueeze(0)
    scale_idx = ids.unsqueeze(1) * groups_per_row + grp_range

    acc = torch.zeros((k, width), dtype=torch.float32, device=lut.device)
    for packed, scales in zip(packed_planes, scale_planes):
        b_idx = (start_byte.unsqueeze(1) + byte_range).clamp(max=packed.shape[0] - 1)
        trits = lut[packed[b_idx].to(torch.long)].reshape(k, max_bytes * 5)
        row_trits = trits.gather(1, col_idx)
        row_sc = scales[scale_idx].float()
        acc = acc + (row_trits.reshape(k, groups_per_row, g) * row_sc.unsqueeze(2)).reshape(k, width)

    if h_mat is not None and width == h_mat.shape[0]:
        return acc @ h_mat
    return _block_hadamard(acc, max_block=hadamard_block)


# ---------------------------------------------------------------------------
# On-the-Fly Compressed PyTorch Modules (Zero Full-Model Decompression!)
# ---------------------------------------------------------------------------

try:
    from ultronforge.kernels.triton_base3 import (
        base3_batched_experts_gemv as _CACHED_BASE3_BATCHED_GEMV,
        base3_packed_gemv as _CACHED_BASE3_GEMV,
    )
except Exception:
    _CACHED_BASE3_GEMV = None
    _CACHED_BASE3_BATCHED_GEMV = None
    # Embedded zero-dependency Triton 5-trits/byte GPU kernel so Hugging Face repos run at FULL GPU speed
    # even WITHOUT installing or cloning the UltronForge GitHub repository!
    try:
        import triton as _triton  # type: ignore[import-not-found]
        import triton.language as _tl  # type: ignore[import-not-found]

        @_triton.jit
        def _standalone_base3_batched_kernel(
            x_ptr, packed_ptr, scale_ptr, expert_ids_ptr, out_ptr,
            K, PACKED_STRIDE, SCALE_STRIDE,
            SHARED_X: _tl.constexpr, USE_EXPERT_IDS: _tl.constexpr,
            M: _tl.constexpr, N: _tl.constexpr, GROUP_SIZE: _tl.constexpr,
            MAX_BYTES: _tl.constexpr, BLOCK_B: _tl.constexpr,
        ):
            pid_m = _tl.program_id(0)
            pid_k = _tl.program_id(1)
            if pid_m >= M or pid_k >= K:
                return
            x_row = 0 if SHARED_X else pid_k
            e_row = _tl.load(expert_ids_ptr + pid_k).to(_tl.int64) if USE_EXPERT_IDS else pid_k.to(_tl.int64)
            p_row_ptr = packed_ptr + e_row * PACKED_STRIDE
            s_row_ptr = scale_ptr + e_row * SCALE_STRIDE
            x_row_ptr = x_ptr + x_row * N
            row_start = pid_m * N
            b_start = row_start // 5
            b_end = (row_start + N + 4) // 5
            acc = _tl.zeros((BLOCK_B,), dtype=_tl.float32)
            for b_step in range(0, MAX_BYTES, BLOCK_B):
                b_offs = b_start + b_step + _tl.arange(0, BLOCK_B)
                v0 = _tl.load(p_row_ptr + b_offs, mask=b_offs < b_end, other=121).to(_tl.int32)
                v1 = v0 // 3
                t0 = (v0 - v1 * 3 - 1).to(_tl.float32)
                v2 = v1 // 3
                t1 = (v1 - v2 * 3 - 1).to(_tl.float32)
                v3 = v2 // 3
                t2 = (v2 - v3 * 3 - 1).to(_tl.float32)
                v4 = v3 // 3
                t3 = (v3 - v4 * 3 - 1).to(_tl.float32)
                t4 = (v4 - (v4 // 3) * 3 - 1).to(_tl.float32)
                el0 = b_offs * 5
                c0 = el0 - row_start
                m0 = (c0 >= 0) & (c0 < N)
                acc += _tl.load(x_row_ptr + c0, mask=m0, other=0.0).to(_tl.float32) * (t0 * _tl.load(s_row_ptr + (el0 // GROUP_SIZE), mask=m0, other=0.0).to(_tl.float32))
                c1 = c0 + 1
                m1 = (c1 >= 0) & (c1 < N)
                acc += _tl.load(x_row_ptr + c1, mask=m1, other=0.0).to(_tl.float32) * (t1 * _tl.load(s_row_ptr + ((el0 + 1) // GROUP_SIZE), mask=m1, other=0.0).to(_tl.float32))
                c2 = c0 + 2
                m2 = (c2 >= 0) & (c2 < N)
                acc += _tl.load(x_row_ptr + c2, mask=m2, other=0.0).to(_tl.float32) * (t2 * _tl.load(s_row_ptr + ((el0 + 2) // GROUP_SIZE), mask=m2, other=0.0).to(_tl.float32))
                c3 = c0 + 3
                m3 = (c3 >= 0) & (c3 < N)
                acc += _tl.load(x_row_ptr + c3, mask=m3, other=0.0).to(_tl.float32) * (t3 * _tl.load(s_row_ptr + ((el0 + 3) // GROUP_SIZE), mask=m3, other=0.0).to(_tl.float32))
                c4 = c0 + 4
                m4 = (c4 >= 0) & (c4 < N)
                acc += _tl.load(x_row_ptr + c4, mask=m4, other=0.0).to(_tl.float32) * (t4 * _tl.load(s_row_ptr + ((el0 + 4) // GROUP_SIZE), mask=m4, other=0.0).to(_tl.float32))
            _tl.store(out_ptr + pid_k * M + pid_m, _tl.sum(acc, axis=0))

        def _standalone_triton_batched(x_rot, p_k_list, s_k_list, out_features, group_size, *, shared_x=False, expert_ids=None, lut=None):
            if not x_rot.is_cuda or not p_k_list:
                return None
            use_eids = expert_ids is not None
            k_cnt = int(expert_ids.shape[0]) if use_eids else int(p_k_list[0].shape[0])
            n = int(x_rot.shape[1])
            x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
            e_c = expert_ids.to(torch.int64).contiguous() if use_eids else torch.empty(1, dtype=torch.int64, device=x_rot.device)
            max_bytes = (n + 4) // 5 + 1
            block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
            g_c = min(group_size, max(1, out_features * n))
            out_acc = None
            for pk, sk in zip(p_k_list, s_k_list):
                pc = pk if pk.is_contiguous() else pk.contiguous()
                sc = sk if sk.is_contiguous() else sk.contiguous()
                out_p = torch.empty((k_cnt, out_features), dtype=torch.float32, device=x_rot.device)
                _standalone_base3_batched_kernel[(out_features, k_cnt)](
                    x_c, pc, sc, e_c, out_p, k_cnt, int(pc.shape[1]), int(sc.shape[1]),
                    SHARED_X=shared_x, USE_EXPERT_IDS=use_eids, M=out_features, N=n,
                    GROUP_SIZE=g_c, MAX_BYTES=max_bytes, BLOCK_B=block_b,
                )
                out_acc = out_p if out_acc is None else (out_acc + out_p)
            return out_acc.to(x_rot.dtype)

        _CACHED_BASE3_BATCHED_GEMV = _standalone_triton_batched
    except Exception:
        pass

try:
    from ultronforge.kernels.triton_svq import (
        svq_batched_experts_gemv as _CACHED_SVQ_BATCHED_GEMV,
        svq_packed_gemv as _CACHED_SVQ_GEMV,
    )
except Exception:
    _CACHED_SVQ_GEMV = None
    _CACHED_SVQ_BATCHED_GEMV = None
    # Embedded zero-dependency Triton v5.0 Byte-Aligned SVQ GPU kernels (ZERO integer divisions!)
    try:
        import triton as _triton_svq  # type: ignore[import-not-found]
        import triton.language as _tl_svq  # type: ignore[import-not-found]

        @_triton_svq.jit
        def _standalone_svq_gemv_kernel(
            x_ptr, idx_ptr, scale_ptr, cb_ptr, out_ptr, T,
            M: _tl_svq.constexpr, N: _tl_svq.constexpr, D: _tl_svq.constexpr,
            GROUP_SIZE: _tl_svq.constexpr, MAX_BYTES: _tl_svq.constexpr, BLOCK_B: _tl_svq.constexpr,
        ):
            pid_m = _tl_svq.program_id(0)
            pid_t = _tl_svq.program_id(1)
            if pid_m >= M or pid_t >= T:
                return
            row_start = pid_m * N
            b_start = row_start // D
            b_end = (row_start + N + D - 1) // D
            x_row_ptr = x_ptr + pid_t * N
            acc = _tl_svq.zeros((BLOCK_B,), dtype=_tl_svq.float32)
            for b_step in range(0, MAX_BYTES, BLOCK_B):
                b_offs = b_start + b_step + _tl_svq.arange(0, BLOCK_B)
                b_mask = b_offs < b_end
                code = _tl_svq.load(idx_ptr + b_offs, mask=b_mask, other=0).to(_tl_svq.int32)
                el0 = b_offs * D
                c0 = el0 - row_start
                for lane in _tl_svq.static_range(0, D):
                    col_l = c0 + lane
                    m_l = (col_l >= 0) & (col_l < N)
                    x_l = _tl_svq.load(x_row_ptr + col_l, mask=m_l, other=0.0).to(_tl_svq.float32)
                    w_l = _tl_svq.load(cb_ptr + code * D + lane, mask=b_mask, other=0.0).to(_tl_svq.float32)
                    s_l = _tl_svq.load(scale_ptr + ((el0 + lane) // GROUP_SIZE), mask=m_l, other=0.0).to(_tl_svq.float32)
                    acc += x_l * (w_l * s_l)
            _tl_svq.store(out_ptr + pid_t * M + pid_m, _tl_svq.sum(acc, axis=0))

        @_triton_svq.jit
        def _standalone_svq_batched_kernel(
            x_ptr, idx_ptr, scale_ptr, cb_ptr, expert_ids_ptr, out_ptr,
            K, IDX_STRIDE, SCALE_STRIDE,
            SHARED_X: _tl_svq.constexpr, USE_EXPERT_IDS: _tl_svq.constexpr,
            M: _tl_svq.constexpr, N: _tl_svq.constexpr, D: _tl_svq.constexpr,
            GROUP_SIZE: _tl_svq.constexpr, MAX_BYTES: _tl_svq.constexpr, BLOCK_B: _tl_svq.constexpr,
        ):
            pid_m = _tl_svq.program_id(0)
            pid_k = _tl_svq.program_id(1)
            if pid_m >= M or pid_k >= K:
                return
            x_row = 0 if SHARED_X else pid_k
            e_row = _tl_svq.load(expert_ids_ptr + pid_k).to(_tl_svq.int64) if USE_EXPERT_IDS else pid_k.to(_tl_svq.int64)
            i_row_ptr = idx_ptr + e_row * IDX_STRIDE
            s_row_ptr = scale_ptr + e_row * SCALE_STRIDE
            x_row_ptr = x_ptr + x_row * N
            row_start = pid_m * N
            b_start = row_start // D
            b_end = (row_start + N + D - 1) // D
            acc = _tl_svq.zeros((BLOCK_B,), dtype=_tl_svq.float32)
            for b_step in range(0, MAX_BYTES, BLOCK_B):
                b_offs = b_start + b_step + _tl_svq.arange(0, BLOCK_B)
                b_mask = b_offs < b_end
                code = _tl_svq.load(i_row_ptr + b_offs, mask=b_mask, other=0).to(_tl_svq.int32)
                el0 = b_offs * D
                c0 = el0 - row_start
                for lane in _tl_svq.static_range(0, D):
                    col_l = c0 + lane
                    m_l = (col_l >= 0) & (col_l < N)
                    x_l = _tl_svq.load(x_row_ptr + col_l, mask=m_l, other=0.0).to(_tl_svq.float32)
                    w_l = _tl_svq.load(cb_ptr + code * D + lane, mask=b_mask, other=0.0).to(_tl_svq.float32)
                    s_l = _tl_svq.load(s_row_ptr + ((el0 + lane) // GROUP_SIZE), mask=m_l, other=0.0).to(_tl_svq.float32)
                    acc += x_l * (w_l * s_l)
            _tl_svq.store(out_ptr + pid_k * M + pid_m, _tl_svq.sum(acc, axis=0))

        def _standalone_triton_svq_gemv(x_rot, idx, scales, codebook, out_features, group_size):
            if not x_rot.is_cuda or x_rot.shape[0] > 32:
                return None
            t_cnt, n = int(x_rot.shape[0]), int(x_rot.shape[1])
            d = int(codebook.shape[1])
            x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
            i_c = idx if idx.is_contiguous() else idx.contiguous()
            s_c = scales if scales.is_contiguous() else scales.contiguous()
            cb_c = codebook if codebook.is_contiguous() else codebook.contiguous()
            max_bytes = (n + d - 1) // d + 1
            block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
            out_p = torch.empty((t_cnt, out_features), dtype=torch.float32, device=x_rot.device)
            _standalone_svq_gemv_kernel[(out_features, t_cnt)](
                x_c, i_c, s_c, cb_c, out_p, t_cnt,
                M=out_features, N=n, D=d, GROUP_SIZE=min(group_size, max(1, out_features * n)),
                MAX_BYTES=max_bytes, BLOCK_B=block_b,
            )
            return out_p.to(x_rot.dtype)

        def _standalone_triton_svq_batched(x_rot, idx_bank, scales_bank, codebook, out_features, group_size, *, shared_x=False, expert_ids=None):
            if not x_rot.is_cuda:
                return None
            use_eids = expert_ids is not None
            k_cnt = int(expert_ids.shape[0]) if use_eids else int(idx_bank.shape[0])
            n = int(x_rot.shape[1])
            d = int(codebook.shape[1])
            x_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
            i_c = idx_bank if idx_bank.is_contiguous() else idx_bank.contiguous()
            s_c = scales_bank if scales_bank.is_contiguous() else scales_bank.contiguous()
            cb_c = codebook if codebook.is_contiguous() else codebook.contiguous()
            e_c = expert_ids.to(torch.int64).contiguous() if use_eids else torch.empty(1, dtype=torch.int64, device=x_rot.device)
            max_bytes = (n + d - 1) // d + 1
            block_b = min(256, 1 << max(5, (max_bytes - 1).bit_length()))
            out_p = torch.empty((k_cnt, out_features), dtype=torch.float32, device=x_rot.device)
            _standalone_svq_batched_kernel[(out_features, k_cnt)](
                x_c, i_c, s_c, cb_c, e_c, out_p, k_cnt, int(i_c.shape[1]), int(s_c.shape[1]),
                SHARED_X=shared_x, USE_EXPERT_IDS=use_eids, M=out_features, N=n, D=d,
                GROUP_SIZE=min(group_size, max(1, out_features * n)), MAX_BYTES=max_bytes, BLOCK_B=block_b,
            )
            return out_p.to(x_rot.dtype)

        _CACHED_SVQ_GEMV = _standalone_triton_svq_gemv
        _CACHED_SVQ_BATCHED_GEMV = _standalone_triton_svq_batched
    except Exception:
        pass

try:
    from ultronforge.kernels.cuda_svq import (
        int8_core_indexed_gemv as _CACHED_INT8_CORE_GEMV,
        load_ultron_x_svq_cuda_ext as _LOAD_SVQ_CUDA_EXT,
        patch_transformers_causal_conv1d as _PATCH_CAUSAL_CONV1D,
        patch_transformers_gated_delta_rule as _PATCH_GATED_DELTA_RULE,
        svq_outliers_fused_add as _CACHED_SVQ_OUTLIERS_FUSED_ADD,
        ultron_causal_conv1d_update as _CACHED_CAUSAL_CONV1D_UPDATE,
        ultron_gated_delta_rule_step as _CACHED_GATED_DELTA_STEP,
    )
except Exception:
    _CACHED_INT8_CORE_GEMV = None
    _CACHED_SVQ_OUTLIERS_FUSED_ADD = None
    _CACHED_CAUSAL_CONV1D_UPDATE = None
    _CACHED_GATED_DELTA_STEP = None
    _PATCH_CAUSAL_CONV1D = None
    _PATCH_GATED_DELTA_RULE = None
    _STANDALONE_CUDA_EXT_CACHE: Any = False

    def _LOAD_SVQ_CUDA_EXT(*, verbose: bool = False) -> Optional[Any]:  # type: ignore[misc]
        global _STANDALONE_CUDA_EXT_CACHE
        if _STANDALONE_CUDA_EXT_CACHE is not False:
            return _STANDALONE_CUDA_EXT_CACHE
        import shutil as _shutil
        import subprocess as _subprocess
        import sys as _sys
        import tempfile as _tempfile

        cu_path = Path(__file__).with_name("ultron_x_svq_fused.cu")
        if not (torch.cuda.is_available() and _shutil.which("nvcc") and cu_path.exists()):
            _STANDALONE_CUDA_EXT_CACHE = None
            return None
        if _shutil.which("ninja") is None:
            try:
                print("[ULTRON-X v5.3 Turbo] Auto-installing ninja (1.5s) for standalone CUDA C++ JIT...", flush=True)
                _subprocess.run([_sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
            except Exception:
                pass
        try:
            from torch.utils.cpp_extension import load as _cpp_load

            bdir = Path(_tempfile.gettempdir()) / "ultronforge_svq_cuda_v53"
            bdir.mkdir(parents=True, exist_ok=True)
            print("[ULTRON-X v5.3 Turbo] Compiling standalone Native CUDA C++ SVQ+DeltaNet kernels...", flush=True)
            _STANDALONE_CUDA_EXT_CACHE = _cpp_load(
                name="ultron_x_svq_fused_v53",
                sources=[str(cu_path)],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                build_directory=str(bdir),
                verbose=verbose,
            )
            print("[ULTRON-X v5.3 Turbo] Native CUDA C++ SVQ+Outlier+Conv1d+DeltaNet kernels ACTIVE!", flush=True)
            return _STANDALONE_CUDA_EXT_CACHE
        except Exception:
            _STANDALONE_CUDA_EXT_CACHE = None
            return None

    def _PATCH_CAUSAL_CONV1D(model: Optional[Any] = None) -> bool:  # type: ignore[misc]
        import importlib.util as _iutil
        import sys as _sys

        try:
            if _iutil.find_spec("causal_conv1d") is not None:
                return False
        except Exception:
            pass
        ext = _LOAD_SVQ_CUDA_EXT()
        if ext is None:
            return False

        def _make_w(orig_fn):
            def _wrapped(x, conv_state, weight, bias=None, activation=None, *args, **kwargs):
                is_3d = x.ndim == 3
                can_fast = (
                    not args
                    and x.is_cuda
                    and conv_state.is_cuda
                    and conv_state.is_contiguous()
                    and kwargs.get("cache_seqlens") is None
                    and kwargs.get("conv_state_indices") is None
                    and (not is_3d or x.shape[2] == 1)
                    and activation in (None, "silu", "swish")
                )
                if can_fast:
                    x2d = (x.squeeze(2) if is_3d else x).contiguous()
                    w2d = (weight.squeeze(1) if weight.ndim == 3 else weight).to(x2d.dtype).contiguous()
                    b1d = bias.to(x2d.dtype).contiguous() if bias is not None else None
                    out2d = ext.causal_conv1d_update(x2d, conv_state, w2d, b1d, activation in ("silu", "swish"))
                    return out2d.unsqueeze(2) if is_3d else out2d
                if orig_fn is not None:
                    return orig_fn(x, conv_state, weight, bias, activation, *args, **kwargs)
                dt = x.dtype
                x_in = x if is_3d else x.unsqueeze(2)
                w2d = weight.squeeze(1) if weight.ndim == 3 else weight
                new_st = torch.cat([conv_state, x_in], dim=-1)
                conv_state.copy_(new_st[:, :, -conv_state.shape[2] :])
                y = F.conv1d(new_st.float(), w2d.float().unsqueeze(1), bias.float() if bias is not None else None, groups=x_in.shape[1])[:, :, -x_in.shape[2] :]
                if activation in ("silu", "swish"):
                    y = F.silu(y)
                y = y.to(dt)
                return y if is_3d else y.squeeze(2)

            _wrapped._is_ultron_patched = True  # type: ignore[attr-defined]
            return _wrapped

        patched = False
        for mn, md in list(_sys.modules.items()):
            if mn.startswith("transformers.models.") and md is not None and hasattr(md, "causal_conv1d_update"):
                orig = getattr(md, "causal_conv1d_update", None)
                if orig is None or not getattr(orig, "_is_ultron_patched", False):
                    setattr(md, "causal_conv1d_update", _make_w(orig))
                    patched = True
        if model is not None:
            for sm in model.modules():
                if hasattr(sm, "causal_conv1d_update"):
                    orig = getattr(sm, "causal_conv1d_update", None)
                    if orig is None or not getattr(orig, "_is_ultron_patched", False):
                        setattr(sm, "causal_conv1d_update", _make_w(orig))
                        patched = True
        return patched


def _run_causal_conv1d_step(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: Optional[str],
) -> torch.Tensor:
    if _CACHED_CAUSAL_CONV1D_UPDATE is not None:
        return _CACHED_CAUSAL_CONV1D_UPDATE(x, conv_state, weight, bias=bias, activation=activation)
    if x.is_cuda and conv_state.is_cuda and conv_state.is_contiguous() and x.shape[2] == 1:
        ext = _LOAD_SVQ_CUDA_EXT()
        if ext is not None and hasattr(ext, "causal_conv1d_update"):
            x2d = x.squeeze(2).contiguous()
            w2d = (weight.squeeze(1) if weight.ndim == 3 else weight).to(x2d.dtype).contiguous()
            b1d = bias.to(x2d.dtype).contiguous() if bias is not None else None
            return ext.causal_conv1d_update(x2d, conv_state, w2d, b1d, activation in ("silu", "swish")).unsqueeze(2)
    conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
    conv_state[:, :, -1] = x[:, :, 0]
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    y = torch.sum(conv_state.float() * w2d.float().unsqueeze(0), dim=-1)
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y.to(x.dtype).unsqueeze(2)


def _run_gated_delta_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    *,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    if _CACHED_GATED_DELTA_STEP is not None:
        return _CACHED_GATED_DELTA_STEP(query, key, value, g, beta, recurrent_state, use_qk_l2norm=use_qk_l2norm)
    if query.is_cuda and recurrent_state.is_cuda and recurrent_state.is_contiguous():
        ext = _LOAD_SVQ_CUDA_EXT()
        if ext is not None and hasattr(ext, "gated_delta_rule_step"):
            dt = query.dtype
            return ext.gated_delta_rule_step(
                query.contiguous(),
                key.to(dt).contiguous(),
                value.to(dt).contiguous(),
                g.to(torch.float32).contiguous(),
                beta.to(dt).contiguous(),
                recurrent_state,
                bool(use_qk_l2norm),
            )
    dt = query.dtype
    h_k, k_dim = int(query.shape[2]), int(query.shape[3])
    h_v = int(value.shape[2])
    qf = query[:, 0].float()
    kf = key[:, 0].float()
    if h_k != h_v:
        rep = h_v // h_k
        qf = qf.repeat_interleave(rep, dim=1)
        kf = kf.repeat_interleave(rep, dim=1)
    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf / (float(k_dim) ** 0.5)
    vf = value[:, 0].float()
    decay = g[:, 0].float().exp()[..., None, None]
    bf = beta[:, 0].float().unsqueeze(-1)
    st = recurrent_state.float() * decay
    kv_mem = (st * kf.unsqueeze(-1)).sum(dim=-2)
    delta = (vf - kv_mem) * bf
    st = st + kf.unsqueeze(-1) * delta.unsqueeze(-2)
    recurrent_state.copy_(st.to(recurrent_state.dtype))
    return (st * qf.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(dt)


def _run_int8_core_gemv(
    xv: torch.Tensor,
    cores_q: torch.Tensor,
    cores_sc: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    shared_x: bool,
) -> torch.Tensor:
    if _CACHED_INT8_CORE_GEMV is not None:
        return _CACHED_INT8_CORE_GEMV(xv, cores_q, cores_sc, expert_ids, shared_x=shared_x)
    if xv.is_cuda:
        ext = _LOAD_SVQ_CUDA_EXT()
        if ext is not None:
            return ext.int8_core_indexed_gemv(
                xv.contiguous(),
                cores_q.contiguous(),
                cores_sc.to(torch.float16).contiguous(),
                expert_ids.to(torch.int64).contiguous(),
                bool(shared_x),
            )
    dt = xv.dtype
    cq = cores_q[expert_ids].to(dt) * cores_sc[expert_ids].to(dt).unsqueeze(2)
    if shared_x:
        xv_1d = xv[0] if xv.ndim == 2 else xv
        return torch.matmul(cq, xv_1d)
    return torch.bmm(cq, xv.unsqueeze(2)).squeeze(2)


def _run_svq_outliers_fused_add(
    x: torch.Tensor,
    x_rot: torch.Tensor,
    y_base: torch.Tensor,
    idx_bank: torch.Tensor,
    scales_bank: torch.Tensor,
    codebook: torch.Tensor,
    oidx_bank: Optional[torch.Tensor],
    oval_bank: Optional[torch.Tensor],
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    shared_x: bool,
    expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _CACHED_SVQ_OUTLIERS_FUSED_ADD is not None:
        return _CACHED_SVQ_OUTLIERS_FUSED_ADD(
            x, x_rot, y_base, idx_bank, scales_bank, codebook, oidx_bank, oval_bank,
            out_features, in_features, group_size, shared_x=shared_x, expert_ids=expert_ids,
        )
    if x_rot.is_cuda:
        ext = _LOAD_SVQ_CUDA_EXT()
        if ext is not None:
            dt = x_rot.dtype
            oi_c = oidx_bank.to(torch.int32).contiguous() if (oidx_bank is not None and oidx_bank.numel() > 0) else None
            ov_c = oval_bank.to(torch.float16).contiguous() if (oval_bank is not None and oi_c is not None) else None
            ei_c = expert_ids.to(torch.int64).contiguous() if expert_ids is not None else None
            return ext.svq_outliers_fused_add(
                x.to(dt).contiguous(), x_rot.contiguous(), y_base.to(dt).contiguous(),
                idx_bank.contiguous(), scales_bank.to(torch.float16).contiguous(), codebook.to(torch.float16).contiguous(),
                oi_c, ov_c, ei_c, int(out_features), int(group_size), bool(shared_x),
            )
    dt = x_rot.dtype
    y = y_base + _run_svq_batched_gemv(
        x_rot, idx_bank, scales_bank, codebook, out_features, in_features, group_size, shared_x=shared_x, expert_ids=expert_ids
    )
    if oidx_bank is not None and oval_bank is not None and oidx_bank.shape[1] > 0:
        oidx = (oidx_bank[expert_ids] if expert_ids is not None else oidx_bank).to(torch.long)
        oval = (oval_bank[expert_ids] if expert_ids is not None else oval_bank).to(dt)
        rows = torch.div(oidx, in_features, rounding_mode="floor")
        cols = oidx - rows * in_features
        x_vals = x[0][cols] if shared_x else x.gather(1, cols)
        y.scatter_add_(1, rows, x_vals * oval)
    return y


def _run_svq_gemv(
    x_rot: torch.Tensor,
    idx: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
) -> torch.Tensor:
    if _CACHED_SVQ_GEMV is not None:
        res = _CACHED_SVQ_GEMV(x_rot, idx, scales, codebook, out_features, group_size)
        if res is not None:
            return res
    w_mat = _dequant_svq_mat(idx, scales, codebook, (out_features, in_features), group_size).to(x_rot.dtype)
    return F.linear(x_rot, w_mat)


def _run_svq_batched_gemv(
    x_rot: torch.Tensor,
    idx_bank: torch.Tensor,
    scales_bank: torch.Tensor,
    codebook: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    shared_x: bool,
    expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _CACHED_SVQ_BATCHED_GEMV is not None:
        res = _CACHED_SVQ_BATCHED_GEMV(
            x_rot, idx_bank, scales_bank, codebook, out_features, group_size, shared_x=shared_x, expert_ids=expert_ids
        )
        if res is not None:
            return res
    use_eids = expert_ids is not None
    idx_sel = idx_bank[expert_ids] if use_eids else idx_bank
    sc_sel = scales_bank[expert_ids] if use_eids else scales_bank
    k_cnt = int(idx_sel.shape[0])
    orig_len = out_features * in_features
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    num_g = (orig_len + pad) // g
    rec_f = codebook.float()[idx_sel.to(torch.long)].reshape(k_cnt, -1)[:, :orig_len]
    if pad:
        rec_f = F.pad(rec_f, (0, pad))
    w_k = (rec_f.reshape(k_cnt, num_g, g) * sc_sel.float().unsqueeze(2)).reshape(k_cnt, -1)[:, :orig_len].reshape(k_cnt, out_features, in_features)
    if shared_x:
        return torch.einsum("n,kmn->km", x_rot[0].float(), w_k).to(x_rot.dtype)
    return torch.bmm(w_k, x_rot.float().unsqueeze(2)).squeeze(2).to(x_rot.dtype)


def _run_base3_batched_gemv(
    x_rot: torch.Tensor,
    p_k_list: list[torch.Tensor],
    s_k_list: list[torch.Tensor],
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    shared_x: bool,
    expert_ids: Optional[torch.Tensor] = None,
    lut: torch.Tensor,
) -> torch.Tensor:
    if _CACHED_BASE3_BATCHED_GEMV is not None:
        res_b = _CACHED_BASE3_BATCHED_GEMV(
            x_rot, p_k_list, s_k_list, out_features, group_size, shared_x=shared_x, expert_ids=expert_ids, lut=lut
        )
        if res_b is not None:
            return res_b
    use_eids = expert_ids is not None
    k_cnt = int(expert_ids.shape[0]) if use_eids else int(p_k_list[0].shape[0])
    dev = x_rot.device
    lut_d = lut if lut.device == dev else lut.to(dev)
    orig_len = out_features * in_features
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    num_g = (orig_len + pad) // g
    acc_w = torch.zeros((k_cnt, num_g, g), dtype=torch.float32, device=dev)
    for pk, sk in zip(p_k_list, s_k_list):
        pk_s = pk[expert_ids] if use_eids else pk
        sk_s = sk[expert_ids] if use_eids else sk
        trits = lut_d[pk_s.to(torch.long)].reshape(k_cnt, -1)[:, :orig_len]
        if pad:
            trits = F.pad(trits, (0, pad))
        acc_w = acc_w + trits.reshape(k_cnt, num_g, g) * sk_s.float().unsqueeze(2)
    w_k = acc_w.reshape(k_cnt, -1)[:, :orig_len].reshape(k_cnt, out_features, in_features)
    if shared_x:
        return torch.einsum("n,kmn->km", x_rot[0].float(), w_k).to(x_rot.dtype)
    return torch.bmm(w_k, x_rot.float().unsqueeze(2)).squeeze(2).to(x_rot.dtype)


def _run_base3_gemv(
    x_rot: torch.Tensor,
    p_list: list[torch.Tensor],
    s_list: list[torch.Tensor],
    out_features: int,
    in_features: int,
    group_size: int,
    lut: torch.Tensor,
) -> torch.Tensor:
    if _CACHED_BASE3_GEMV is not None:
        return _CACHED_BASE3_GEMV(x_rot, p_list, s_list, out_features, group_size, lut=lut)
    lut_d = lut if lut.device == x_rot.device else lut.to(x_rot.device)
    t_mat = _unpack_ternary_planes(p_list, s_list, (out_features, in_features), group_size, lut_d).to(x_rot.dtype)
    return F.linear(x_rot, t_mat)


class UltronXLinear(nn.Module):
    """On-the-fly ULTRON-X compressed nn.Linear with Zero-Materialization Factored Decode GEMV (v5.0 SVQ + Base-3)."""

    def __init__(
        self,
        shape: tuple[int, int],
        meta: dict[str, Any],
        core_u: Optional[torch.Tensor],
        core_v: Optional[torch.Tensor],
        planes_packed: list[torch.Tensor],
        planes_scale: list[torch.Tensor],
        outlier_idx: torch.Tensor,
        outlier_val: torch.Tensor,
        bias: Optional[torch.Tensor],
        lut: torch.Tensor,
        *,
        svq_idx: Optional[torch.Tensor] = None,
        svq_scale: Optional[torch.Tensor] = None,
        svq_codebook: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(shape[0]), int(shape[1])
        self.num_planes = int(meta.get("num_planes", 0))
        self.svq_dim = int(meta.get("svq_dim", 0))
        self.group_size = int(meta["group_size"])
        self.hadamard_block = int(meta["hadamard_block"])
        self._lut = lut
        self.register_buffer("core_u", core_u, persistent=False)
        self.register_buffer("core_v", core_v, persistent=False)
        self.register_buffer("outlier_idx", outlier_idx, persistent=False)
        self.register_buffer("outlier_val", outlier_val, persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        self.register_buffer("svq_idx", svq_idx, persistent=False)
        self.register_buffer("svq_scale", svq_scale, persistent=False)
        self.register_buffer("svq_codebook", svq_codebook, persistent=False)
        for pi, (p, s) in enumerate(zip(planes_packed, planes_scale)):
            self.register_buffer(f"plane{pi}_packed", p, persistent=False)
            self.register_buffer(f"plane{pi}_scale", s, persistent=False)

    def _reconstruct(self, dtype: torch.dtype) -> torch.Tensor:
        dev = self.outlier_idx.device
        out = torch.zeros((self.out_features, self.in_features), dtype=torch.float32, device=dev)
        if self.core_u is not None and self.core_v is not None and self.core_u.numel() > 0:
            out = out + (self.core_u.float() @ self.core_v.float())
        if self.svq_dim > 0 and self.svq_idx is not None and self.svq_scale is not None and self.svq_codebook is not None:
            rot = _dequant_svq_mat(self.svq_idx, self.svq_scale, self.svq_codebook, (self.out_features, self.in_features), self.group_size)
            out = out + _block_hadamard(rot, max_block=self.hadamard_block)
        elif self.num_planes > 0:
            p_list = [getattr(self, f"plane{pi}_packed") for pi in range(self.num_planes)]
            s_list = [getattr(self, f"plane{pi}_scale") for pi in range(self.num_planes)]
            lut = self._lut if self._lut.device == dev else self._lut.to(dev)
            rot = _unpack_ternary_planes(p_list, s_list, (self.out_features, self.in_features), self.group_size, lut)
            out = out + _block_hadamard(rot, max_block=self.hadamard_block)
        if self.outlier_idx.numel() > 0:
            out.reshape(-1).index_add_(0, self.outlier_idx.to(torch.long), self.outlier_val.float())
        return out.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        dt = x2d.dtype
        # Zero-Materialization Factored Decode Path (<= 32 tokens): skips full (M, N) weight reconstruction!
        if x2d.shape[0] <= 32:
            if self.core_u is not None and self.core_v is not None and self.core_u.numel() > 0:
                cu = self.core_u if self.core_u.dtype == dt else self.core_u.to(dt)
                cv = self.core_v if self.core_v.dtype == dt else self.core_v.to(dt)
                y = F.linear(F.linear(x2d, cv), cu)
            else:
                y = torch.zeros((x2d.shape[0], self.out_features), dtype=dt, device=x2d.device)
            if self.outlier_idx.numel() > 0:
                y = y + _sparse_outlier_gemv_fn(x2d, self.outlier_idx, self.outlier_val, self.out_features, self.in_features)
            if self.svq_dim > 0 and self.svq_idx is not None and self.svq_scale is not None and self.svq_codebook is not None:
                x_rot = _block_hadamard(x2d, max_block=self.hadamard_block)
                y = y + _run_svq_gemv(x_rot, self.svq_idx, self.svq_scale, self.svq_codebook, self.out_features, self.in_features, self.group_size)
            elif self.num_planes > 0:
                p_list = [getattr(self, f"plane{pi}_packed") for pi in range(self.num_planes)]
                s_list = [getattr(self, f"plane{pi}_scale") for pi in range(self.num_planes)]
                x_rot = _block_hadamard(x2d, max_block=self.hadamard_block)
                y = y + _run_base3_gemv(x_rot, p_list, s_list, self.out_features, self.in_features, self.group_size, self._lut)
            if self.bias is not None:
                b = self.bias if self.bias.dtype == dt else self.bias.to(dt)
                y = y + b
            return y.reshape(*orig_shape, self.out_features)
        w = self._reconstruct(dt)
        b = (self.bias if self.bias.dtype == dt else self.bias.to(dt)) if self.bias is not None else None
        return F.linear(x, w, b)


class UltronXShardedNgramEmbedding(nn.Module):
    """Zero-VRAM O(1) On-the-Fly Compressed Sharded PLE/N-Gram Embedding (stays compressed in CPU RAM!)."""

    def __init__(
        self,
        shards: list[dict[str, Any]],
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.target_dtype = target_dtype
        self.width = int(shards[0]["shape"][1])
        self.group_size = int(shards[0]["group_size"])
        self.hadamard_block = int(shards[0]["hadamard_block"])
        self.num_planes = int(shards[0].get("num_planes", 0))
        self.svq_dim = int(shards[0].get("svq_dim", 0))

        # Lightweight dummy .weight buffer on CPU so `self.ngram_embedding.weight.device` returns CPU!
        self.register_buffer("weight", torch.empty(0, dtype=target_dtype, device="cpu"), persistent=False)
        self._lut = _build_base3_lut(torch.device("cpu"))
        self._h_mat = _hadamard_matrix(self.width, torch.device("cpu")) if (self.width <= self.hadamard_block and (self.width & (self.width - 1)) == 0) else None

        starts, ends = [], []
        row_counts: list[int] = []
        cur = 0
        self._packed: list[list[torch.Tensor]] = []
        self._scales: list[list[torch.Tensor]] = []
        self._svq_idx: list[Optional[torch.Tensor]] = []
        self._svq_sc: list[Optional[torch.Tensor]] = []
        self._svq_cb: list[Optional[torch.Tensor]] = []
        for sh in shards:
            rows = int(sh["shape"][0])
            row_counts.append(rows)
            starts.append(cur)
            cur += rows
            ends.append(cur)
            self._packed.append(sh.get("planes_packed", []))
            self._scales.append(sh.get("planes_scale", []))
            self._svq_idx.append(sh.get("svq_idx"))
            self._svq_sc.append(sh.get("svq_scale"))
            cb = sh.get("svq_codebook")
            self._svq_cb.append(cb.float() if cb is not None else None)
        self.total_rows = cur
        self._all_svq = all(x is not None for x in self._svq_idx) and len(self._svq_idx) > 0
        self._uniform_rows = row_counts[0] if (row_counts and all(r == row_counts[0] for r in row_counts[:-1])) else 0
        self._h_mat_dev_cache: dict[tuple[str, torch.dtype], torch.Tensor] = {}
        self.register_buffer("shard_starts", torch.tensor(starts, dtype=torch.long, device="cpu"), persistent=False)
        self.register_buffer("shard_ends", torch.tensor(ends, dtype=torch.long, device="cpu"), persistent=False)

    def _get_h_mat_for(self, dev: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self._h_mat is None:
            return None
        key = (str(dev), dtype)
        cached = self._h_mat_dev_cache.get(key)
        if cached is None:
            cached = self._h_mat.to(device=dev, dtype=dtype).contiguous()
            self._h_mat_dev_cache[key] = cached
        return cached

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        out_dev = input_ids.device
        n_el = int(input_ids.numel())

        # ULTRA-FAST DECODE PATH (<= 32 rows, SVQ shards): O(1) direct row lookup, ZERO OpenMP CPU BLAS wakeups!
        if self._all_svq and n_el <= 32 and n_el > 0:
            rids = input_ids.detach().reshape(-1).tolist()
            rot_all = torch.empty((n_el, self.width), dtype=torch.float32, device="cpu")
            max_row = self.total_rows - 1
            n_sh = len(self._svq_idx)
            u_rows = self._uniform_rows
            starts_l = self.shard_starts.tolist() if u_rows == 0 else None
            ends_l = self.shard_ends.tolist() if u_rows == 0 else None
            for i, raw_id in enumerate(rids):
                rid = 0 if raw_id < 0 else (max_row if raw_id > max_row else int(raw_id))
                if u_rows > 0:
                    sid = rid // u_rows
                    if sid >= n_sh:
                        sid = n_sh - 1
                    loc = rid - sid * u_rows
                else:
                    # Binary search over shard ends
                    lo, hi = 0, n_sh - 1
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if rid < ends_l[mid]:  # type: ignore[index]
                            hi = mid
                        else:
                            lo = mid + 1
                    sid = lo
                    loc = rid - starts_l[sid]  # type: ignore[index]
                cb_f = self._svq_cb[sid]
                idx_row = self._svq_idx[sid][loc].to(torch.long)  # type: ignore[index]
                sc_row = self._svq_sc[sid][loc].float()  # type: ignore[index]
                row_rot = cb_f[idx_row].reshape(-1)[: self.width]  # type: ignore[index]
                if sc_row.numel() == 1:
                    rot_all[i] = row_rot * sc_row
                else:
                    rot_all[i] = (row_rot.reshape(sc_row.numel(), self.group_size) * sc_row.unsqueeze(1)).reshape(self.width)

            h_dev = self._get_h_mat_for(out_dev, self.target_dtype)
            if h_dev is not None and self.width == h_dev.shape[0]:
                rot_dev = rot_all.to(device=out_dev, dtype=self.target_dtype, non_blocking=True)
                return (rot_dev @ h_dev).reshape(*orig_shape, self.width)
            out_cpu = _block_hadamard(rot_all, max_block=self.hadamard_block)
            return out_cpu.reshape(*orig_shape, self.width).to(device=out_dev, dtype=self.target_dtype, non_blocking=True)

        flat = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1).clamp(0, self.total_rows - 1)
        out = torch.empty((flat.numel(), self.width), dtype=torch.float32, device="cpu")
        shard_ids = torch.searchsorted(self.shard_ends, flat, right=True).clamp(max=len(self._packed) - 1)
        for sid_t in torch.unique(shard_ids):
            sid = int(sid_t.item())
            mask = shard_ids == sid
            local_rows = flat[mask] - int(self.shard_starts[sid].item())
            if self._svq_idx[sid] is not None and self._svq_sc[sid] is not None and self._svq_cb[sid] is not None:
                out[mask] = _unpack_ngram_rows_svq(
                    self._svq_idx[sid],  # type: ignore[arg-type]
                    self._svq_sc[sid],  # type: ignore[arg-type]
                    self._svq_cb[sid],  # type: ignore[arg-type]
                    local_rows,
                    self.width,
                    self.group_size,
                    self.hadamard_block,
                    self._h_mat,
                )
            else:
                out[mask] = _unpack_ngram_rows(
                    self._packed[sid],
                    self._scales[sid],
                    local_rows,
                    self.width,
                    self.group_size,
                    self.hadamard_block,
                    self._lut,
                    self._h_mat,
                )
        return out.reshape(*orig_shape, self.width).to(device=out_dev, dtype=self.target_dtype, non_blocking=True)


class _ExpertLRUCache:
    """Standalone bounded Zipfian Hot-Expert LRU Cache with non-blocking CUDA-stream async prefetch."""

    def __init__(
        self,
        cpu_bank: dict[str, Any],
        *,
        num_experts: int,
        max_cached_experts: int,
        device: torch.device,
    ) -> None:
        self.num_experts = int(num_experts)
        self.max_cached = max(1, min(int(max_cached_experts), self.num_experts))
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.stats = {"hits": 0, "prefetch_hits": 0, "misses": 0, "evictions": 0}
        self._cpu_bank: dict[str, Any] = {}
        for k, v in cpu_bank.items():
            if isinstance(v, list):
                self._cpu_bank[k] = [t.pin_memory() if (self.is_cuda and t.device.type == "cpu") else t for t in v]
            elif isinstance(v, torch.Tensor):
                self._cpu_bank[k] = v.pin_memory() if (self.is_cuda and v.device.type == "cpu") else v
            else:
                self._cpu_bank[k] = v
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._inflight: dict[int, tuple[dict[str, Any], Any]] = {}
        self._stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None

    def _slice_to_device(self, ei: int, *, non_blocking: bool) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        for k, v in self._cpu_bank.items():
            if v is None:
                entry[k] = None
            elif isinstance(v, list):
                entry[k] = [t[ei].to(self.device, non_blocking=non_blocking) for t in v]
            else:
                entry[k] = v[ei].to(self.device, non_blocking=non_blocking)
        return entry

    def _insert_lru(self, ei: int, payload: dict[str, Any]) -> None:
        if ei in self._cache:
            self._cache.move_to_end(ei)
            return
        while len(self._cache) >= self.max_cached:
            self._cache.popitem(last=False)
            self.stats["evictions"] += 1
        self._cache[ei] = payload

    def prefetch_async(self, expert_ids: list[int]) -> None:
        for ei in expert_ids:
            ei = int(ei)
            if ei < 0 or ei >= self.num_experts or ei in self._cache or ei in self._inflight:
                continue
            if self._stream is not None:
                with torch.cuda.stream(self._stream):
                    payload = self._slice_to_device(ei, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                self._inflight[ei] = (payload, ev)
            else:
                self._inflight[ei] = (self._slice_to_device(ei, non_blocking=False), None)

    def get(self, ei: int) -> dict[str, Any]:
        ei = int(ei)
        if ei in self._cache:
            self._cache.move_to_end(ei)
            self.stats["hits"] += 1
            return self._cache[ei]
        if ei in self._inflight:
            payload, ev = self._inflight.pop(ei)
            if ev is not None:
                ev.synchronize()
            self._insert_lru(ei, payload)
            self.stats["prefetch_hits"] += 1
            return payload
        payload = self._slice_to_device(ei, non_blocking=False)
        self._insert_lru(ei, payload)
        self.stats["misses"] += 1
        return payload


def _sparse_outlier_gemv_fn(
    x_e: torch.Tensor,
    oidx: torch.Tensor,
    oval: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    t_e = int(x_e.shape[0])
    out = torch.zeros((t_e, out_features), dtype=x_e.dtype, device=x_e.device)
    if oidx.numel() == 0:
        return out
    idx_l = oidx.to(torch.long)
    rows = torch.div(idx_l, in_features, rounding_mode="floor")
    cols = idx_l - rows * in_features
    x_sel = x_e.index_select(1, cols)
    prod = x_sel * oval.to(x_e.dtype).unsqueeze(0)
    out.index_add_(1, rows, prod)
    return out


class UltronXFusedMoEExperts(nn.Module):
    """On-the-Fly Active-Expert Reconstructing 3D Fused MoE with Zero-Materialization GEMV & optional Zipfian LRU cache."""

    def __init__(
        self,
        num_experts: int,
        act_fn: Any,
        gu_pack: dict[str, Any],
        dn_pack: dict[str, Any],
        lut: torch.Tensor,
        *,
        expert_cache_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(gu_pack["meta"]["shape"][2])
        self.intermediate_dim = int(dn_pack["meta"]["shape"][2])
        self.act_fn = act_fn
        self._lut = lut
        self._meta = {"gu": gu_pack["meta"], "dn": dn_pack["meta"]}
        self._use_cache = 0.0 < float(expert_cache_fraction) < 1.0
        self._caches: dict[str, _ExpertLRUCache] = {}
        self._t1_graph: Any = None
        self._t1_graph_key: Any = None
        self._graph_warmup: int = 0
        self._graph_disabled: bool = False
        self._g_h: Any = None
        self._g_idx: Any = None
        self._g_w: Any = None
        self._g_out: Any = None
        target_dev = gu_pack["mean_fp16"].device
        max_cached = max(1, int(round(self.num_experts * float(expert_cache_fraction))))

        for pref, pk in (("gu", gu_pack), ("dn", dn_pack)):
            self.register_buffer(f"{pref}_mean", pk["mean_fp16"], persistent=False)
            self.register_buffer(f"{pref}_u", pk["shared_u"], persistent=False)
            self.register_buffer(f"{pref}_v", pk["shared_v"], persistent=False)
            self.register_buffer(f"{pref}_svq_cb", pk.get("svq_codebook"), persistent=False)
            if self._use_cache:
                self._caches[pref] = _ExpertLRUCache(
                    {
                        "cores_q": pk["cores_q"],
                        "cores_sc": pk["cores_sc"],
                        "outlier_idx": pk["outlier_idx"],
                        "outlier_val": pk["outlier_val"],
                        "planes_packed": pk["planes_packed"],
                        "planes_scale": pk["planes_scale"],
                        "svq_idx": pk.get("svq_idx"),
                        "svq_scale": pk.get("svq_scale"),
                    },
                    num_experts=self.num_experts,
                    max_cached_experts=max_cached,
                    device=target_dev,
                )
            else:
                self.register_buffer(f"{pref}_cores_q", pk["cores_q"], persistent=False)
                self.register_buffer(f"{pref}_cores_sc", pk["cores_sc"], persistent=False)
                self.register_buffer(f"{pref}_oidx", pk["outlier_idx"], persistent=False)
                self.register_buffer(f"{pref}_oval", pk["outlier_val"], persistent=False)
                self.register_buffer(f"{pref}_svq_idx", pk.get("svq_idx"), persistent=False)
                self.register_buffer(f"{pref}_svq_sc", pk.get("svq_scale"), persistent=False)
                for pi, (p, s) in enumerate(zip(pk["planes_packed"], pk["planes_scale"])):
                    self.register_buffer(f"{pref}_p{pi}", p, persistent=False)
                    self.register_buffer(f"{pref}_s{pi}", s, persistent=False)

    def prefetch_experts(self, expert_ids: list[int]) -> None:
        if self._use_cache:
            for cache in self._caches.values():
                cache.prefetch_async(expert_ids)

    def _get_expert_slice(
        self, pref: str, ei: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if self._use_cache:
            sl = self._caches[pref].get(ei)
            return (
                sl["cores_q"],
                sl["cores_sc"],
                sl["outlier_idx"],
                sl["outlier_val"],
                sl["planes_packed"],
                sl["planes_scale"],
                sl.get("svq_idx"),
                sl.get("svq_scale"),
            )
        num_p = int(self._meta[pref].get("num_planes", 0))
        s_idx_all = getattr(self, f"{pref}_svq_idx", None)
        s_sc_all = getattr(self, f"{pref}_svq_sc", None)
        return (
            getattr(self, f"{pref}_cores_q")[ei],
            getattr(self, f"{pref}_cores_sc")[ei],
            getattr(self, f"{pref}_oidx")[ei],
            getattr(self, f"{pref}_oval")[ei],
            [getattr(self, f"{pref}_p{pi}")[ei] for pi in range(num_p)],
            [getattr(self, f"{pref}_s{pi}")[ei] for pi in range(num_p)],
            s_idx_all[ei] if s_idx_all is not None else None,
            s_sc_all[ei] if s_sc_all is not None else None,
        )

    def _reconstruct_one(self, pref: str, ei: int, dtype: torch.dtype) -> torch.Tensor:
        meta = self._meta[pref]
        m, n = int(meta["shape"][1]), int(meta["shape"][2])
        mean_w = getattr(self, f"{pref}_mean").to(dtype)
        u = getattr(self, f"{pref}_u").to(dtype)
        v = getattr(self, f"{pref}_v").to(dtype)
        cq_r, csc_r, oidx, oval_r, p_list, s_list, s_idx, s_sc = self._get_expert_slice(pref, ei)
        cq = cq_r.to(dtype)
        csc = csc_r.to(dtype).unsqueeze(1)
        w = mean_w + ((u @ (cq * csc)) @ v)
        svq_dim = int(meta.get("svq_dim", 0))
        svq_cb = getattr(self, f"{pref}_svq_cb", None)
        if svq_dim > 0 and s_idx is not None and s_sc is not None and svq_cb is not None:
            rot = _dequant_svq_mat(s_idx, s_sc, svq_cb, (m, n), int(meta["group_size"]))
            w = w + _block_hadamard(rot, max_block=int(meta["hadamard_block"])).to(dtype)
        elif int(meta.get("num_planes", 0)) > 0:
            lut = self._lut if self._lut.device == w.device else self._lut.to(w.device)
            rot = _unpack_ternary_planes(p_list, s_list, (m, n), int(meta["group_size"]), lut)
            w = w + _block_hadamard(rot, max_block=int(meta["hadamard_block"])).to(dtype)
        if oidx.numel() > 0:
            w.reshape(-1).index_add_(0, oidx.to(torch.long), oval_r.to(dtype))
        return w

    def _reconstruct_batch(self, pref: str, hit_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Vectorized Tensor-Core batched reconstruction of all active experts (K << num_experts) in parallel."""
        if self._use_cache:
            return torch.stack([self._reconstruct_one(pref, int(e.item()), dtype) for e in hit_ids], dim=0)
        meta = self._meta[pref]
        k = int(hit_ids.numel())
        m, n = int(meta["shape"][1]), int(meta["shape"][2])
        mean_w = getattr(self, f"{pref}_mean").to(dtype)
        u = getattr(self, f"{pref}_u").to(dtype)
        v = getattr(self, f"{pref}_v").to(dtype)
        cq = getattr(self, f"{pref}_cores_q")[hit_ids].to(dtype)
        csc = getattr(self, f"{pref}_cores_sc")[hit_ids].to(dtype).unsqueeze(2)
        uc = torch.einsum("mr,krv->kmv", u, cq * csc)
        w_batch = mean_w.unsqueeze(0) + torch.einsum("kmv,vn->kmn", uc, v)
        svq_dim = int(meta.get("svq_dim", 0))
        num_p = int(meta.get("num_planes", 0))
        if svq_dim > 0:
            idx_k = getattr(self, f"{pref}_svq_idx")[hit_ids]
            sc_k = getattr(self, f"{pref}_svq_sc")[hit_ids]
            cb_f = getattr(self, f"{pref}_svq_cb").float()
            orig_len = m * n
            g = min(int(meta["group_size"]), max(1, orig_len))
            pad = (-orig_len) % g
            rec_f = cb_f[idx_k.to(torch.long)].reshape(k, -1)[:, :orig_len]
            if pad:
                rec_f = F.pad(rec_f, (0, pad))
            rot_k = (rec_f.reshape(k, -1, g) * sc_k.float().unsqueeze(2)).reshape(k, -1)[:, :orig_len].reshape(k, m, n)
            w_batch = w_batch + _block_hadamard(rot_k, max_block=int(meta["hadamard_block"])).to(dtype)
        elif num_p > 0:
            lut = self._lut if self._lut.device == w_batch.device else self._lut.to(w_batch.device)
            for idx_pos in range(k):
                ei = int(hit_ids[idx_pos].item())
                p_list = [getattr(self, f"{pref}_p{pi}")[ei] for pi in range(num_p)]
                s_list = [getattr(self, f"{pref}_s{pi}")[ei] for pi in range(num_p)]
                rot = _unpack_ternary_planes(p_list, s_list, (m, n), int(meta["group_size"]), lut)
                w_batch[idx_pos] = w_batch[idx_pos] + _block_hadamard(rot, max_block=int(meta["hadamard_block"])).to(dtype)
        oidx = getattr(self, f"{pref}_oidx")[hit_ids]
        if oidx.shape[1] > 0:
            oval = getattr(self, f"{pref}_oval")[hit_ids].to(dtype)
            w_batch.reshape(k, -1).scatter_add_(1, oidx.to(torch.long), oval)
        return w_batch

    def _factored_proj(
        self,
        pref: str,
        ei: int,
        x_e: torch.Tensor,
        y_mean_e: torch.Tensor,
        xv_e: torch.Tensor,
        x_rot_e: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Zero-Materialization Factored GEMV: computes x @ W_e^T without ever materializing full (M, N) weight!"""
        meta = self._meta[pref]
        dt = x_e.dtype
        m, n = int(meta["shape"][1]), int(meta["shape"][2])
        u = getattr(self, f"{pref}_u").to(dt)
        cq_r, csc_r, oidx, oval_r, p_list, s_list, s_idx, s_sc = self._get_expert_slice(pref, ei)
        cq = cq_r.to(dt)
        csc = csc_r.to(dt).unsqueeze(1)
        y = y_mean_e + F.linear(F.linear(xv_e, cq * csc), u)

        if oidx.numel() > 0:
            y = y + _sparse_outlier_gemv_fn(x_e, oidx, oval_r, m, n)

        svq_dim = int(meta.get("svq_dim", 0))
        svq_cb = getattr(self, f"{pref}_svq_cb", None)
        if svq_dim > 0 and x_rot_e is not None and s_idx is not None and s_sc is not None and svq_cb is not None:
            y = y + _run_svq_gemv(x_rot_e, s_idx, s_sc, svq_cb, m, n, int(meta["group_size"]))
        elif int(meta.get("num_planes", 0)) > 0 and x_rot_e is not None:
            y = y + _run_base3_gemv(x_rot_e, p_list, s_list, m, n, int(meta["group_size"]), self._lut)
        return y

    def _forward_t1_eager(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        dt = hidden_states.dtype
        e_raw = top_k_index[0].to(torch.long)
        valid = e_raw < self.num_experts
        e_idx = e_raw.clamp(0, self.num_experts - 1)
        w_k = top_k_weights[0].to(dt) * valid.to(dt)

        gu_meta = self._meta["gu"]
        dn_meta = self._meta["dn"]
        m_gu, n_gu = int(gu_meta["shape"][1]), int(gu_meta["shape"][2])
        m_dn, n_dn = int(dn_meta["shape"][1]), int(dn_meta["shape"][2])
        svq_gu = int(gu_meta.get("svq_dim", 0))
        svq_dn = int(dn_meta.get("svq_dim", 0))
        num_p_gu = int(gu_meta.get("num_planes", 0))
        num_p_dn = int(dn_meta.get("num_planes", 0))

        gu_mean = self.gu_mean if self.gu_mean.dtype == dt else self.gu_mean.to(dt)
        gu_u = self.gu_u if self.gu_u.dtype == dt else self.gu_u.to(dt)
        gu_v = self.gu_v if self.gu_v.dtype == dt else self.gu_v.to(dt)
        xv_gu = F.linear(hidden_states, gu_v)
        xc_gu = _run_int8_core_gemv(xv_gu, self.gu_cores_q, self.gu_cores_sc, e_idx, shared_x=True)
        y_gu = F.linear(hidden_states, gu_mean) + F.linear(xc_gu, gu_u)
        if svq_gu > 0:
            x_gu_rot = _block_hadamard(hidden_states, max_block=int(gu_meta["hadamard_block"]))
            y_gu = _run_svq_outliers_fused_add(
                hidden_states,
                x_gu_rot,
                y_gu,
                self.gu_svq_idx,
                self.gu_svq_sc,
                self.gu_svq_cb,
                self.gu_oidx if self.gu_oidx.shape[1] > 0 else None,
                self.gu_oval if self.gu_oidx.shape[1] > 0 else None,
                m_gu,
                n_gu,
                int(gu_meta["group_size"]),
                shared_x=True,
                expert_ids=e_idx,
            )
        else:
            if self.gu_oidx.shape[1] > 0:
                oidx_gu = self.gu_oidx[e_idx].to(torch.long)
                oval_gu = self.gu_oval[e_idx].to(dt)
                rows_gu = torch.div(oidx_gu, n_gu, rounding_mode="floor")
                cols_gu = oidx_gu - rows_gu * n_gu
                y_gu.scatter_add_(1, rows_gu, hidden_states[0][cols_gu] * oval_gu)
            if num_p_gu > 0:
                x_gu_rot = _block_hadamard(hidden_states, max_block=int(gu_meta["hadamard_block"]))
                p_all_gu = [getattr(self, f"gu_p{pi}") for pi in range(num_p_gu)]
                s_all_gu = [getattr(self, f"gu_s{pi}") for pi in range(num_p_gu)]
                y_gu = y_gu + _run_base3_batched_gemv(
                    x_gu_rot, p_all_gu, s_all_gu, m_gu, n_gu, int(gu_meta["group_size"]), shared_x=True, expert_ids=e_idx, lut=self._lut
                )

        gate, up = y_gu.chunk(2, dim=-1)
        cur_h = self.act_fn(gate) * up

        dn_mean = self.dn_mean if self.dn_mean.dtype == dt else self.dn_mean.to(dt)
        dn_u = self.dn_u if self.dn_u.dtype == dt else self.dn_u.to(dt)
        dn_v = self.dn_v if self.dn_v.dtype == dt else self.dn_v.to(dt)
        xv_dn = F.linear(cur_h, dn_v)
        xc_dn = _run_int8_core_gemv(xv_dn, self.dn_cores_q, self.dn_cores_sc, e_idx, shared_x=False)
        y_dn = F.linear(cur_h, dn_mean) + F.linear(xc_dn, dn_u)
        if svq_dn > 0:
            x_dn_rot = _block_hadamard(cur_h, max_block=int(dn_meta["hadamard_block"]))
            y_dn = _run_svq_outliers_fused_add(
                cur_h,
                x_dn_rot,
                y_dn,
                self.dn_svq_idx,
                self.dn_svq_sc,
                self.dn_svq_cb,
                self.dn_oidx if self.dn_oidx.shape[1] > 0 else None,
                self.dn_oval if self.dn_oidx.shape[1] > 0 else None,
                m_dn,
                n_dn,
                int(dn_meta["group_size"]),
                shared_x=False,
                expert_ids=e_idx,
            )
        else:
            if self.dn_oidx.shape[1] > 0:
                oidx_dn = self.dn_oidx[e_idx].to(torch.long)
                oval_dn = self.dn_oval[e_idx].to(dt)
                rows_dn = torch.div(oidx_dn, n_dn, rounding_mode="floor")
                cols_dn = oidx_dn - rows_dn * n_dn
                y_dn.scatter_add_(1, rows_dn, cur_h.gather(1, cols_dn) * oval_dn)
            if num_p_dn > 0:
                x_dn_rot = _block_hadamard(cur_h, max_block=int(dn_meta["hadamard_block"]))
                p_all_dn = [getattr(self, f"dn_p{pi}") for pi in range(num_p_dn)]
                s_all_dn = [getattr(self, f"dn_s{pi}") for pi in range(num_p_dn)]
                y_dn = y_dn + _run_base3_batched_gemv(
                    x_dn_rot, p_all_dn, s_all_dn, m_dn, n_dn, int(dn_meta["group_size"]), shared_x=False, expert_ids=e_idx, lut=self._lut
                )
        return (y_dn * w_k.unsqueeze(1)).sum(dim=0, keepdim=True).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # ULTRA-FAST ZERO-SYNC DECODE PATH (T == 1, GPU-resident experts) + Automatic Per-Layer CUDAGraph Replay!
        if hidden_states.shape[0] == 1 and not self._use_cache:
            if hidden_states.is_cuda and not self._graph_disabled and not _IN_ULTRON_GRAPH_CAPTURE and not torch.is_grad_enabled():
                g_key = (hidden_states.dtype, tuple(top_k_index.shape), top_k_index.dtype, top_k_weights.dtype)
                if self._t1_graph is not None and self._t1_graph_key == g_key:
                    self._g_h.copy_(hidden_states)
                    self._g_idx.copy_(top_k_index)
                    self._g_w.copy_(top_k_weights)
                    self._t1_graph.replay()
                    return self._g_out.clone()
                if self._graph_warmup < 2:
                    self._graph_warmup += 1
                    return self._forward_t1_eager(hidden_states, top_k_index, top_k_weights)
                if self._t1_graph is None:
                    try:
                        self._g_h = hidden_states.detach().clone()
                        self._g_idx = top_k_index.detach().clone()
                        self._g_w = top_k_weights.detach().clone()
                        s = torch.cuda.Stream(device=hidden_states.device)
                        cur_s = torch.cuda.current_stream(device=hidden_states.device)
                        s.wait_stream(cur_s)
                        with torch.cuda.stream(s):
                            _ = self._forward_t1_eager(self._g_h, self._g_idx, self._g_w)
                        cur_s.wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            self._g_out = self._forward_t1_eager(self._g_h, self._g_idx, self._g_w)
                        self._t1_graph = g
                        self._t1_graph_key = g_key
                        self._t1_graph.replay()
                        return self._g_out.clone()
                    except Exception:
                        self._graph_disabled = True
            return self._forward_t1_eager(hidden_states, top_k_index, top_k_weights)

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit_ids = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().reshape(-1)
            hit_ids = hit_ids[hit_ids < self.num_experts]

        if hit_ids.numel() == 0:
            return final_hidden_states

        # FAST PATH (Decode & short prefill <= 64 tokens): Zero-Materialization Factored MoE GEMV!
        # Computes shared W_mean, V, and Hadamard projections ONCE across all tokens & active experts!
        if hidden_states.shape[0] <= 64:
            dt = hidden_states.dtype
            gu_has_p = int(self._meta["gu"].get("svq_dim", 0)) > 0 or int(self._meta["gu"].get("num_planes", 0)) > 0
            dn_has_p = int(self._meta["dn"].get("svq_dim", 0)) > 0 or int(self._meta["dn"].get("num_planes", 0)) > 0
            y_gu_mean_all = F.linear(hidden_states, self.gu_mean.to(dt))
            xv_gu_all = F.linear(hidden_states, self.gu_v.to(dt))
            x_gu_rot_all = _block_hadamard(hidden_states.float(), max_block=int(self._meta["gu"]["hadamard_block"])).to(dt) if gu_has_p else None
            dn_mean_t = self.dn_mean.to(dt)
            dn_v_t = self.dn_v.to(dt)

            for ei_t in hit_ids:
                ei = int(ei_t.item())
                top_k_pos, token_idx = torch.where(expert_mask[ei])
                x_e = hidden_states[token_idx]
                gu_out = self._factored_proj(
                    "gu", ei, x_e, y_gu_mean_all[token_idx], xv_gu_all[token_idx],
                    x_gu_rot_all[token_idx] if x_gu_rot_all is not None else None,
                )
                gate, up = gu_out.chunk(2, dim=-1)
                cur_h = self.act_fn(gate) * up
                x_dn_rot_e = _block_hadamard(cur_h.float(), max_block=int(self._meta["dn"]["hadamard_block"])).to(dt) if dn_has_p else None
                dn_out = self._factored_proj(
                    "dn", ei, cur_h, F.linear(cur_h, dn_mean_t), F.linear(cur_h, dn_v_t), x_dn_rot_e,
                )
                dn_out = dn_out * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, dn_out.to(final_hidden_states.dtype))
            return final_hidden_states

        # LARGE-BATCH PREFILL PATH (> 64 tokens): Batched Tensor-Core reconstruction in bounded 16-expert chunks
        chunk_k = 16
        for s in range(0, int(hit_ids.numel()), chunk_k):
            sub_ids = hit_ids[s : s + chunk_k]
            w_gu_batch = self._reconstruct_batch("gu", sub_ids, hidden_states.dtype)
            w_dn_batch = self._reconstruct_batch("dn", sub_ids, hidden_states.dtype)
            for j in range(int(sub_ids.numel())):
                ei = int(sub_ids[j].item())
                top_k_pos, token_idx = torch.where(expert_mask[ei])
                current_state = hidden_states[token_idx]
                gate, up = F.linear(current_state, w_gu_batch[j]).chunk(2, dim=-1)
                cur_h = self.act_fn(gate) * up
                cur_h = F.linear(cur_h, w_dn_batch[j])
                cur_h = cur_h * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, cur_h.to(final_hidden_states.dtype))
        return final_hidden_states


class UltronXDeltaMoESharedBank(nn.Module):
    """Shared-Subspace DeltaMoE Bank for Universal 2D Separated-Expert MoE (Mixtral / DeepSeek / Qwen3-MoE / Kimi)."""

    def __init__(
        self,
        pack: dict[str, Any],
        lut: torch.Tensor,
        *,
        expert_cache_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        meta = pack["meta"]
        self.meta = meta
        self.num_experts = int(meta["shape"][0])
        self.out_features = int(meta["shape"][1])
        self.in_features = int(meta["shape"][2])
        self.num_planes = int(meta.get("num_planes", 0))
        self.svq_dim = int(meta.get("svq_dim", 0))
        self.group_size = int(meta["group_size"])
        self.hadamard_block = int(meta["hadamard_block"])
        self._lut = lut
        self._use_cache = 0.0 < float(expert_cache_fraction) < 1.0
        target_dev = pack["mean_fp16"].device

        self.register_buffer("mean_w", pack["mean_fp16"], persistent=False)
        self.register_buffer("shared_u", pack["shared_u"], persistent=False)
        self.register_buffer("shared_v", pack["shared_v"], persistent=False)
        self.register_buffer("svq_cb", pack.get("svq_codebook"), persistent=False)
        if self._use_cache:
            self._cache = _ExpertLRUCache(
                {
                    "cores_q": pack["cores_q"],
                    "cores_sc": pack["cores_sc"],
                    "outlier_idx": pack["outlier_idx"],
                    "outlier_val": pack["outlier_val"],
                    "planes_packed": pack["planes_packed"],
                    "planes_scale": pack["planes_scale"],
                    "svq_idx": pack.get("svq_idx"),
                    "svq_scale": pack.get("svq_scale"),
                },
                num_experts=self.num_experts,
                max_cached_experts=max(1, int(round(self.num_experts * float(expert_cache_fraction)))),
                device=target_dev,
            )
        else:
            self._cache = None
            self.register_buffer("cores_q", pack["cores_q"], persistent=False)
            self.register_buffer("cores_sc", pack["cores_sc"], persistent=False)
            self.register_buffer("oidx", pack["outlier_idx"], persistent=False)
            self.register_buffer("oval", pack["outlier_val"], persistent=False)
            self.register_buffer("svq_idx", pack.get("svq_idx"), persistent=False)
            self.register_buffer("svq_sc", pack.get("svq_scale"), persistent=False)
            for pi, (p, s) in enumerate(zip(pack["planes_packed"], pack["planes_scale"])):
                self.register_buffer(f"p{pi}", p, persistent=False)
                self.register_buffer(f"s{pi}", s, persistent=False)

    def prefetch_experts(self, slot_ids: list[int]) -> None:
        if self._cache is not None:
            self._cache.prefetch_async(slot_ids)

    def _get_slot_slice(
        self, slot_idx: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if self._cache is not None:
            sl = self._cache.get(slot_idx)
            return (
                sl["cores_q"],
                sl["cores_sc"],
                sl["outlier_idx"],
                sl["outlier_val"],
                sl["planes_packed"],
                sl["planes_scale"],
                sl.get("svq_idx"),
                sl.get("svq_scale"),
            )
        return (
            self.cores_q[slot_idx],
            self.cores_sc[slot_idx],
            self.oidx[slot_idx],
            self.oval[slot_idx],
            [getattr(self, f"p{pi}")[slot_idx] for pi in range(self.num_planes)],
            [getattr(self, f"s{pi}")[slot_idx] for pi in range(self.num_planes)],
            self.svq_idx[slot_idx] if self.svq_idx is not None else None,
            self.svq_sc[slot_idx] if self.svq_sc is not None else None,
        )

    def reconstruct_expert(self, slot_idx: int, dtype: torch.dtype) -> torch.Tensor:
        cq_r, csc_r, oidx, oval_r, p_list, s_list, s_idx, s_sc = self._get_slot_slice(slot_idx)
        w = self.mean_w.to(dtype) + ((self.shared_u.to(dtype) @ (cq_r.to(dtype) * csc_r.to(dtype).unsqueeze(1))) @ self.shared_v.to(dtype))
        if self.svq_dim > 0 and s_idx is not None and s_sc is not None and self.svq_cb is not None:
            rot = _dequant_svq_mat(s_idx, s_sc, self.svq_cb, (self.out_features, self.in_features), self.group_size)
            w = w + _block_hadamard(rot, max_block=self.hadamard_block).to(dtype)
        elif self.num_planes > 0:
            lut = self._lut if self._lut.device == w.device else self._lut.to(w.device)
            rot = _unpack_ternary_planes(p_list, s_list, (self.out_features, self.in_features), self.group_size, lut)
            w = w + _block_hadamard(rot, max_block=self.hadamard_block).to(dtype)
        if oidx.numel() > 0:
            w.reshape(-1).index_add_(0, oidx.to(torch.long), oval_r.to(dtype))
        return w

    def forward_expert(self, slot_idx: int, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        dt = x2d.dtype
        if x2d.shape[0] <= 64:
            cq_r, csc_r, oidx, oval_r, p_list, s_list, s_idx, s_sc = self._get_slot_slice(slot_idx)
            y = F.linear(x2d, self.mean_w.to(dt))
            xv = F.linear(x2d, self.shared_v.to(dt))
            y = y + F.linear(F.linear(xv, cq_r.to(dt) * csc_r.to(dt).unsqueeze(1)), self.shared_u.to(dt))
            if oidx.numel() > 0:
                y = y + _sparse_outlier_gemv_fn(x2d, oidx, oval_r, self.out_features, self.in_features)
            if self.svq_dim > 0 and s_idx is not None and s_sc is not None and self.svq_cb is not None:
                x_rot = _block_hadamard(x2d, max_block=self.hadamard_block)
                y = y + _run_svq_gemv(x_rot, s_idx, s_sc, self.svq_cb, self.out_features, self.in_features, self.group_size)
            elif self.num_planes > 0:
                x_rot = _block_hadamard(x2d.float(), max_block=self.hadamard_block).to(dt)
                y = y + _run_base3_gemv(x_rot, p_list, s_list, self.out_features, self.in_features, self.group_size, self._lut)
            if bias is not None:
                y = y + bias.to(dt)
        else:
            w = self.reconstruct_expert(slot_idx, dt)
            y = F.linear(x2d, w, bias.to(dt) if bias is not None else None)
        return y.reshape(*orig_shape, self.out_features)


class UltronXDeltaMoELinear(nn.Module):
    """Lightweight per-expert nn.Linear drop-in backed by a shared UltronXDeltaMoESharedBank (0 duplicated shared bases!)."""

    def __init__(
        self,
        bank: UltronXDeltaMoESharedBank,
        slot_idx: int,
        bias: Optional[torch.Tensor] = None,
        *,
        owns_bank: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = bank.in_features
        self.out_features = bank.out_features
        self.slot_idx = int(slot_idx)
        # Store bank in a plain tuple so PyTorch only registers its buffers once (on slot 0)
        self._bank_ref = (bank,)
        if owns_bank:
            self._owned_bank = bank
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._bank_ref[0].forward_expert(self.slot_idx, x, self.bias)


# ---------------------------------------------------------------------------
# Full State-Dict Unpacker (for small models / export)
# ---------------------------------------------------------------------------

def _scan_safetensors_headers(ckpt_dir: Path) -> dict[str, Path]:
    wmap: dict[str, Path] = {}
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                wmap[k] = sf
    return wmap


def _index_weight_files(ckpt_dir: Path) -> dict[str, Path]:
    idx_path = ckpt_dir / "model.safetensors.index.json"
    wmap: dict[str, Path] = {}
    if idx_path.exists():
        try:
            for k, sf in json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"].items():
                wmap[k] = ckpt_dir / sf
        except Exception:
            wmap = {}
    # Self-heal stale/raw HF index.json (e.g. when a checkpoint folder has raw keys instead of `.ux_` keys)
    is_ultron = (ckpt_dir / "ultron_x_manifest.json").exists()
    if not wmap or (is_ultron and not any(".ux_" in k for k in wmap)):
        wmap = _scan_safetensors_headers(ckpt_dir)
    return wmap


def unpack_ultron_x_state_dict(
    checkpoint_dir: str | Path,
    *,
    device: str = "cpu",
    target_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Full-unpack an ULTRON-X checkpoint into a standard dense PyTorch state_dict (use low_vram=True for large models!)."""
    ckpt_dir = Path(checkpoint_dir)
    manifest = json.loads((ckpt_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    wmap = _index_weight_files(ckpt_dir)
    dev = torch.device(device)
    lut = _build_base3_lut(dev)

    def get_t(k: str) -> torch.Tensor:
        with safe_open(str(wmap[k]), framework="pt", device=str(dev)) as f:
            return f.get_tensor(k)

    state: dict[str, torch.Tensor] = {}
    for key, meta in manifest.items():
        codec = meta["codec"]
        if codec in ("fp16_protected", "bf16_protected"):
            t = get_t(key)
            state[key] = t.to(dtype=target_dtype, device="cpu") if t.is_floating_point() else t.to("cpu")
        elif codec == "ultron_x_fused_moe_3d":
            e_cnt, m, n = int(meta["shape"][0]), int(meta["shape"][1]), int(meta["shape"][2])
            mean_w = get_t(f"{key}.ux_mean_fp16").float()
            u = get_t(f"{key}.ux_shared_u_q").float() * get_t(f"{key}.ux_shared_u_scale").float().unsqueeze(1)
            v = get_t(f"{key}.ux_shared_v_q").float() * get_t(f"{key}.ux_shared_v_scale").float().unsqueeze(1)
            cores_q = get_t(f"{key}.ux_cores_q")
            cores_sc = get_t(f"{key}.ux_cores_scale")
            oidx_all = get_t(f"{key}.ux_outlier_idx")
            oval_all = get_t(f"{key}.ux_outlier_val")
            svq_dim = int(meta.get("svq_dim", 0))
            svq_idx_all = get_t(f"{key}.ux_svq_idx") if svq_dim > 0 else None
            svq_sc_all = get_t(f"{key}.ux_svq_scale") if svq_dim > 0 else None
            svq_cb = get_t(f"{key}.ux_svq_codebook") if svq_dim > 0 else None
            p_all = [get_t(f"{key}.ux_plane{pi}_packed") for pi in range(meta.get("num_planes", 0))]
            s_all = [get_t(f"{key}.ux_plane{pi}_scale") for pi in range(meta.get("num_planes", 0))]
            recon = torch.empty((e_cnt, m, n), dtype=target_dtype, device="cpu")
            for ei in range(e_cnt):
                c = cores_q[ei].to(dev).float() * cores_sc[ei].to(dev).float().unsqueeze(1)
                w_e = mean_w + ((u @ c) @ v)
                if svq_dim > 0 and svq_idx_all is not None and svq_sc_all is not None and svq_cb is not None:
                    rot_r = _dequant_svq_mat(svq_idx_all[ei].to(dev), svq_sc_all[ei].to(dev), svq_cb, (m, n), meta["group_size"])
                    w_e = w_e + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                elif meta.get("num_planes", 0) > 0:
                    rot_r = _unpack_ternary_planes([p[ei].to(dev) for p in p_all], [s[ei].to(dev) for s in s_all], (m, n), meta["group_size"], lut)
                    w_e = w_e + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                oidx = oidx_all[ei].to(device=dev, dtype=torch.long)
                if oidx.numel() > 0:
                    w_e.reshape(-1).index_add_(0, oidx, oval_all[ei].to(dev).float())
                recon[ei] = w_e.to(dtype=target_dtype, device="cpu")
            state[key] = recon
        elif codec == "ultron_x_ngram_table":
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            bk = key.removesuffix(".weight")
            svq_dim = int(meta.get("svq_dim", 0))
            if svq_dim > 0:
                s_idx = get_t(f"{bk}.ux_svq_idx")
                s_sc = get_t(f"{bk}.ux_svq_scale")
                s_cb = get_t(f"{bk}.ux_svq_codebook").float()
                g_ng = int(meta["group_size"])
                rot_r = s_cb[s_idx.to(torch.long)].reshape(m, -1)[:, :n] * s_sc.float().repeat_interleave(g_ng, dim=1)
                out = _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            else:
                p_list = [get_t(f"{bk}.ux_plane{pi}_packed") for pi in range(meta.get("num_planes", 0))]
                s_list = [get_t(f"{bk}.ux_plane{pi}_scale") for pi in range(meta.get("num_planes", 0))]
                rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
                out = _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            state[key] = out.to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_dense":
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            bk = key.removesuffix(".weight")
            out = torch.zeros((m, n), dtype=torch.float32, device=dev)
            if meta.get("rank", 0) > 0:
                u = get_t(f"{bk}.ux_core_u_q").float() * get_t(f"{bk}.ux_core_u_scale").float().unsqueeze(1)
                v = get_t(f"{bk}.ux_core_v_q").float() * get_t(f"{bk}.ux_core_v_scale").float().unsqueeze(1)
                out = out + (u @ v)
            svq_dim = int(meta.get("svq_dim", 0))
            if svq_dim > 0:
                rot_r = _dequant_svq_mat(get_t(f"{bk}.ux_svq_idx"), get_t(f"{bk}.ux_svq_scale"), get_t(f"{bk}.ux_svq_codebook"), (m, n), meta["group_size"])
                out = out + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            elif meta.get("num_planes", 0) > 0:
                p_list = [get_t(f"{bk}.ux_plane{pi}_packed") for pi in range(meta.get("num_planes", 0))]
                s_list = [get_t(f"{bk}.ux_plane{pi}_scale") for pi in range(meta.get("num_planes", 0))]
                rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
                out = out + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            oidx = get_t(f"{bk}.ux_outlier_idx").to(torch.long)
            if oidx.numel() > 0:
                oval = get_t(f"{bk}.ux_outlier_val").float()
                out.reshape(-1).index_add_(0, oidx, oval)
            state[key] = out.to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_deltamoE":
            pref, suf = key.split("*", 1)
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            gk = f"{pref}ux_shared{suf.removesuffix('.weight')}"
            mean_w = get_t(f"{gk}.mean_fp16").float()
            u = get_t(f"{gk}.shared_u_q").float() * get_t(f"{gk}.shared_u_scale").float().unsqueeze(1)
            v = get_t(f"{gk}.shared_v_q").float() * get_t(f"{gk}.shared_v_scale").float().unsqueeze(1)
            for ei in range(int(meta["num_stored_experts"])):
                ek = f"{pref}{ei}{suf.removesuffix('.weight')}"
                out = mean_w.clone()
                if u.shape[1] > 0 and v.shape[0] > 0:
                    c = get_t(f"{ek}.ux_core_q").float() * get_t(f"{ek}.ux_core_scale").float().unsqueeze(1)
                    out = out + ((u @ c) @ v)
                if meta["num_planes"] > 0:
                    p_list = [get_t(f"{ek}.ux_plane{pi}_packed") for pi in range(meta["num_planes"])]
                    s_list = [get_t(f"{ek}.ux_plane{pi}_scale") for pi in range(meta["num_planes"])]
                    rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
                    out = out + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                oidx = get_t(f"{ek}.ux_outlier_idx").to(torch.long)
                if oidx.numel() > 0:
                    oval = get_t(f"{ek}.ux_outlier_val").float()
                    out.reshape(-1).index_add_(0, oidx, oval)
                state[f"{pref}{ei}{suf}"] = out.to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_deltamoE_2d":
            stor_pref = meta["storage_prefix"]
            prefix = meta["prefix"]
            proj_suf = meta["proj_suffix"]
            expert_indices = meta["expert_indices"]
            m, n = int(meta["shape"][1]), int(meta["shape"][2])
            mean_w = get_t(f"{stor_pref}.ux_mean_fp16").float()
            u = get_t(f"{stor_pref}.ux_shared_u_q").float() * get_t(f"{stor_pref}.ux_shared_u_scale").float().unsqueeze(1)
            v = get_t(f"{stor_pref}.ux_shared_v_q").float() * get_t(f"{stor_pref}.ux_shared_v_scale").float().unsqueeze(1)
            cores_q = get_t(f"{stor_pref}.ux_cores_q")
            cores_sc = get_t(f"{stor_pref}.ux_cores_scale")
            oidx_all = get_t(f"{stor_pref}.ux_outlier_idx")
            oval_all = get_t(f"{stor_pref}.ux_outlier_val")
            svq_dim = int(meta.get("svq_dim", 0))
            svq_idx_all = get_t(f"{stor_pref}.ux_svq_idx") if svq_dim > 0 else None
            svq_sc_all = get_t(f"{stor_pref}.ux_svq_scale") if svq_dim > 0 else None
            svq_cb = get_t(f"{stor_pref}.ux_svq_codebook") if svq_dim > 0 else None
            p_all = [get_t(f"{stor_pref}.ux_plane{pi}_packed") for pi in range(meta.get("num_planes", 0))]
            s_all = [get_t(f"{stor_pref}.ux_plane{pi}_scale") for pi in range(meta.get("num_planes", 0))]
            for slot_idx, ei in enumerate(expert_indices):
                c = cores_q[slot_idx].to(dev).float() * cores_sc[slot_idx].to(dev).float().unsqueeze(1)
                w_e = mean_w + ((u @ c) @ v)
                if svq_dim > 0 and svq_idx_all is not None and svq_sc_all is not None and svq_cb is not None:
                    rot_r = _dequant_svq_mat(svq_idx_all[slot_idx].to(dev), svq_sc_all[slot_idx].to(dev), svq_cb, (m, n), meta["group_size"])
                    w_e = w_e + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                elif meta.get("num_planes", 0) > 0:
                    rot_r = _unpack_ternary_planes([p[slot_idx].to(dev) for p in p_all], [s[slot_idx].to(dev) for s in s_all], (m, n), meta["group_size"], lut)
                    w_e = w_e + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                oidx = oidx_all[slot_idx].to(device=dev, dtype=torch.long)
                if oidx.numel() > 0:
                    w_e.reshape(-1).index_add_(0, oidx, oval_all[slot_idx].to(dev).float())
                state[f"{prefix}.{ei}.{proj_suf}"] = w_e.to(dtype=target_dtype, device="cpu")
    return state


# ---------------------------------------------------------------------------
# Zero-Allocation On-the-Fly Model Loader (~8.5-12 GB VRAM for 105 GB Qwen4!)
# ---------------------------------------------------------------------------

def _get_parent_and_attr(root: nn.Module, dotted_path: str) -> Optional[tuple[nn.Module, str]]:
    parts = dotted_path.split(".")
    cur: Any = root
    for p in parts[:-1]:
        if not hasattr(cur, p):
            return None
        cur = getattr(cur, p)
    if not hasattr(cur, parts[-1]):
        return None
    return cur, parts[-1]


def _resolve_model_class(cfg: Any) -> Any:
    import transformers

    archs = getattr(cfg, "architectures", None) or []
    for arch in archs:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    if any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs):
        return getattr(transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM)
    return transformers.AutoModelForCausalLM


def load_ultron_x_model(
    checkpoint_dir: str | Path,
    *,
    device: Optional[str] = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    low_vram: bool = True,
    expert_cache_fraction: float = 1.0,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load an ULTRON-X checkpoint cleanly into PyTorch/Transformers.

    When `low_vram=True` (default):
      - Instantiates the model skeleton on `meta` device (0 GB RAM allocated!)
      - Replaces 3D Fused MoE, 2D Separated-Expert MoE, dense projections, and N-gram tables with On-the-Fly ULTRON-X modules
      - Optionally sets `expert_cache_fraction` (e.g. 0.30) to keep hot experts in GPU VRAM LRU cache while paging cold cores from pinned host RAM
    """
    import sys
    from transformers import AutoConfig, AutoTokenizer

    # Clear stale IPython/Jupyter exception tracebacks holding a previous model copy in GPU VRAM!
    if hasattr(sys, "last_traceback"):
        sys.last_traceback = None
    if hasattr(sys, "last_value"):
        sys.last_value = None
    if hasattr(sys, "last_exc"):
        sys.last_exc = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpt_dir = Path(checkpoint_dir)
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_cls = _resolve_model_class(cfg)

    def _build_from_config() -> Any:
        if hasattr(model_cls, "from_config"):
            for kw in (
                {"dtype": torch_dtype, "trust_remote_code": trust_remote_code},
                {"torch_dtype": torch_dtype, "trust_remote_code": trust_remote_code},
                {"trust_remote_code": trust_remote_code},
                {},
            ):
                try:
                    return model_cls.from_config(cfg, **kw)
                except TypeError:
                    continue
        # Concrete PreTrainedModel subclass (e.g. Qwen4MoeForConditionalGeneration, LlamaForCausalLM)
        # does not expose public `.from_config`; instantiate via `_from_config` or `model_cls(cfg)`.
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch_dtype)
            if hasattr(model_cls, "_from_config"):
                for kw in ({"dtype": torch_dtype}, {"torch_dtype": torch_dtype}, {}):
                    try:
                        return model_cls._from_config(cfg, **kw)
                    except TypeError:
                        continue
            return model_cls(cfg)
        except RuntimeError:
            torch.set_default_dtype(prev_dt)
            return model_cls(cfg)
        finally:
            torch.set_default_dtype(prev_dt)

    if not low_vram:
        state = unpack_ultron_x_state_dict(ckpt_dir, device=str(dev), target_dtype=torch_dtype)
        model = _build_from_config()
        model.load_state_dict(state, strict=False)
        model = model.to(dev).eval()
        return model, tok

    manifest = json.loads((ckpt_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    wmap = _index_weight_files(ckpt_dir)
    lut_dev = _build_base3_lut(dev)

    with ExitStack() as stack:
        _handles: dict[tuple[Path, str], Any] = {}
        _rescanned = {"done": False}

        def load_tensor(k: str, target_dev: torch.device) -> torch.Tensor:
            if k not in wmap and not _rescanned["done"]:
                print("[ULTRON-X Self-Heal] Re-indexing .safetensors shard headers on disk (stale index.json detected)...", flush=True)
                wmap.update(_scan_safetensors_headers(ckpt_dir))
                _rescanned["done"] = True
            if k not in wmap:
                raise KeyError(
                    f"Compressed tensor '{k}' not found in any .safetensors shard inside '{ckpt_dir}'. "
                    "If loading from a partial Drive folder, pass the Hugging Face Repo URL instead."
                )
            sf_path = wmap[k]
            hkey = (sf_path, str(target_dev))
            if hkey not in _handles:
                _handles[hkey] = stack.enter_context(safe_open(str(sf_path), framework="pt", device=str(target_dev)))
            return _handles[hkey].get_tensor(k)

        print(f"[ULTRON-X v5.0] Initializing zero-RAM meta skeleton ({model_cls.__name__})...", flush=True)
        with torch.device("meta"):
            model = _build_from_config()

        use_expert_cache = 0.0 < float(expert_cache_fraction) < 1.0
        expert_store_dev = torch.device("cpu") if use_expert_cache else dev
        consumed_biases: set[str] = set()

        # 1. Group & install On-the-Fly Sharded N-Gram / PLE Embedding tables on CPU RAM (0 GB VRAM!)
        ngram_groups: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
        for k, meta in manifest.items():
            if meta["codec"] == "ultron_x_ngram_table":
                m_sh = re.match(r"^(.*)\.shard_(\d+)\.weight$", k)
                if m_sh:
                    ngram_groups.setdefault(m_sh.group(1), []).append((int(m_sh.group(2)), k, meta))
                else:
                    ngram_groups.setdefault(k.removesuffix(".weight"), []).append((0, k, meta))

        for mod_path, shard_entries in ngram_groups.items():
            loc = _get_parent_and_attr(model, mod_path)
            if loc is None:
                continue
            parent, attr = loc
            shard_entries.sort(key=lambda x: x[0])
            loaded_shards = []
            for _, k, meta in shard_entries:
                bk = k.removesuffix(".weight")
                svq_dim = int(meta.get("svq_dim", 0))
                sh_entry: dict[str, Any] = {
                    "shape": meta["shape"],
                    "group_size": meta["group_size"],
                    "hadamard_block": meta["hadamard_block"],
                    "num_planes": meta.get("num_planes", 0),
                    "svq_dim": svq_dim,
                    "planes_packed": [load_tensor(f"{bk}.ux_plane{pi}_packed", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))],
                    "planes_scale": [load_tensor(f"{bk}.ux_plane{pi}_scale", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))],
                }
                if svq_dim > 0:
                    sh_entry["svq_idx"] = load_tensor(f"{bk}.ux_svq_idx", torch.device("cpu"))
                    sh_entry["svq_scale"] = load_tensor(f"{bk}.ux_svq_scale", torch.device("cpu"))
                    sh_entry["svq_codebook"] = load_tensor(f"{bk}.ux_svq_codebook", torch.device("cpu"))
                loaded_shards.append(sh_entry)
            setattr(parent, attr, UltronXShardedNgramEmbedding(loaded_shards, target_dtype=torch_dtype))
            print(f"  [PLE N-Gram] Mounted {len(loaded_shards)} compressed shards on CPU RAM (0 GB VRAM) -> {mod_path}", flush=True)

        # 2. Group & install On-the-Fly 3D Fused MoE Experts on GPU (~2.9 GB VRAM for 20,992 experts!)
        moe_groups: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {}
        for k, meta in manifest.items():
            if meta["codec"] == "ultron_x_fused_moe_3d":
                if k.endswith(".gate_up_proj"):
                    moe_groups.setdefault(k.removesuffix(".gate_up_proj"), {})["gu"] = (k, meta)
                elif k.endswith(".down_proj"):
                    moe_groups.setdefault(k.removesuffix(".down_proj"), {})["dn"] = (k, meta)

        mounted_moe = 0
        for mod_path, pair in moe_groups.items():
            if "gu" not in pair or "dn" not in pair:
                continue
            loc = _get_parent_and_attr(model, mod_path)
            if loc is None:
                continue
            parent, attr = loc
            orig_mod = getattr(parent, attr)
            act_fn = getattr(orig_mod, "act_fn", F.silu)
            packs = {}
            for tag in ("gu", "dn"):
                k, meta = pair[tag]
                u_q = load_tensor(f"{k}.ux_shared_u_q", dev).float()
                u_sc = load_tensor(f"{k}.ux_shared_u_scale", dev).float().unsqueeze(1)
                v_q = load_tensor(f"{k}.ux_shared_v_q", dev).float()
                v_sc = load_tensor(f"{k}.ux_shared_v_scale", dev).float().unsqueeze(1)
                svq_dim = int(meta.get("svq_dim", 0))
                packs[tag] = {
                    "meta": meta,
                    "mean_fp16": load_tensor(f"{k}.ux_mean_fp16", dev).to(torch_dtype),
                    "shared_u": (u_q * u_sc).to(torch_dtype).contiguous(),
                    "shared_v": (v_q * v_sc).to(torch_dtype).contiguous(),
                    "cores_q": load_tensor(f"{k}.ux_cores_q", expert_store_dev),
                    "cores_sc": load_tensor(f"{k}.ux_cores_scale", expert_store_dev),
                    "outlier_idx": load_tensor(f"{k}.ux_outlier_idx", expert_store_dev),
                    "outlier_val": load_tensor(f"{k}.ux_outlier_val", expert_store_dev),
                    "planes_packed": [load_tensor(f"{k}.ux_plane{pi}_packed", expert_store_dev) for pi in range(meta.get("num_planes", 0))],
                    "planes_scale": [load_tensor(f"{k}.ux_plane{pi}_scale", expert_store_dev) for pi in range(meta.get("num_planes", 0))],
                    "svq_idx": load_tensor(f"{k}.ux_svq_idx", expert_store_dev) if svq_dim > 0 else None,
                    "svq_scale": load_tensor(f"{k}.ux_svq_scale", expert_store_dev) if svq_dim > 0 else None,
                    "svq_codebook": load_tensor(f"{k}.ux_svq_codebook", dev) if svq_dim > 0 else None,
                }
            num_exp = int(pair["gu"][1]["shape"][0])
            setattr(
                parent,
                attr,
                UltronXFusedMoEExperts(
                    num_exp,
                    act_fn,
                    packs["gu"],
                    packs["dn"],
                    lut_dev,
                    expert_cache_fraction=expert_cache_fraction,
                ),
            )
            mounted_moe += 1
        if mounted_moe:
            cache_note = f" (Zipfian LRU {int(round(expert_cache_fraction * 100))}%)" if use_expert_cache else ""
            print(f"  [MoE 3D] Mounted {mounted_moe} On-the-Fly compressed MoE layers on {dev.type.upper()}{cache_note}", flush=True)

        # 2b. Mount Universal 2D Separated-Expert DeltaMoE Banks (Mixtral / DeepSeek / Qwen3-MoE / Kimi)
        mounted_moe_2d_groups = 0
        mounted_moe_2d_linears = 0
        for k, meta in manifest.items():
            if meta["codec"] != "ultron_x_deltamoE_2d":
                continue
            stor_pref = meta["storage_prefix"]
            prefix = meta["prefix"]
            proj_suf = meta["proj_suffix"]
            expert_indices = meta["expert_indices"]
            u_q = load_tensor(f"{stor_pref}.ux_shared_u_q", dev).float()
            u_sc = load_tensor(f"{stor_pref}.ux_shared_u_scale", dev).float().unsqueeze(1)
            v_q = load_tensor(f"{stor_pref}.ux_shared_v_q", dev).float()
            v_sc = load_tensor(f"{stor_pref}.ux_shared_v_scale", dev).float().unsqueeze(1)
            svq_dim = int(meta.get("svq_dim", 0))
            bank_pack = {
                "meta": meta,
                "mean_fp16": load_tensor(f"{stor_pref}.ux_mean_fp16", dev).to(torch_dtype),
                "shared_u": (u_q * u_sc).to(torch_dtype).contiguous(),
                "shared_v": (v_q * v_sc).to(torch_dtype).contiguous(),
                "cores_q": load_tensor(f"{stor_pref}.ux_cores_q", expert_store_dev),
                "cores_sc": load_tensor(f"{stor_pref}.ux_cores_scale", expert_store_dev),
                "outlier_idx": load_tensor(f"{stor_pref}.ux_outlier_idx", expert_store_dev),
                "outlier_val": load_tensor(f"{stor_pref}.ux_outlier_val", expert_store_dev),
                "planes_packed": [load_tensor(f"{stor_pref}.ux_plane{pi}_packed", expert_store_dev) for pi in range(meta.get("num_planes", 0))],
                "planes_scale": [load_tensor(f"{stor_pref}.ux_plane{pi}_scale", expert_store_dev) for pi in range(meta.get("num_planes", 0))],
                "svq_idx": load_tensor(f"{stor_pref}.ux_svq_idx", expert_store_dev) if svq_dim > 0 else None,
                "svq_scale": load_tensor(f"{stor_pref}.ux_svq_scale", expert_store_dev) if svq_dim > 0 else None,
                "svq_codebook": load_tensor(f"{stor_pref}.ux_svq_codebook", dev) if svq_dim > 0 else None,
            }
            bank = UltronXDeltaMoESharedBank(bank_pack, lut_dev, expert_cache_fraction=expert_cache_fraction)
            owned_assigned = False
            for slot_idx, ei in enumerate(expert_indices):
                mod_path = f"{prefix}.{ei}.{proj_suf.removesuffix('.weight')}"
                loc = _get_parent_and_attr(model, mod_path)
                if loc is None:
                    continue
                parent, attr = loc
                bias_k = f"{mod_path}.bias"
                bias_t = None
                if bias_k in wmap:
                    bias_t = load_tensor(bias_k, dev).to(torch_dtype)
                    consumed_biases.add(bias_k)
                setattr(parent, attr, UltronXDeltaMoELinear(bank, slot_idx, bias_t, owns_bank=(not owned_assigned)))
                owned_assigned = True
                mounted_moe_2d_linears += 1
            if owned_assigned:
                mounted_moe_2d_groups += 1
        if mounted_moe_2d_groups:
            cache_note = f" (Zipfian LRU {int(round(expert_cache_fraction * 100))}%)" if use_expert_cache else ""
            print(f"  [MoE 2D] Mounted {mounted_moe_2d_groups} DeltaMoE banks ({mounted_moe_2d_linears} expert projections) on {dev.type.upper()}{cache_note}", flush=True)

        # 3. Install On-the-Fly UltronXLinear modules for compressed dense layers
        mounted_dense = 0
        for k, meta in manifest.items():
            if meta["codec"] != "ultron_x_dense" or not k.endswith(".weight"):
                continue
            mod_path = k.removesuffix(".weight")
            loc = _get_parent_and_attr(model, mod_path)
            if loc is None:
                continue
            parent, attr = loc
            target_mod = getattr(parent, attr)
            core_u = core_v = None
            if meta.get("rank", 0) > 0:
                uq = load_tensor(f"{mod_path}.ux_core_u_q", dev).float()
                usc = load_tensor(f"{mod_path}.ux_core_u_scale", dev).float().unsqueeze(1)
                vq = load_tensor(f"{mod_path}.ux_core_v_q", dev).float()
                vsc = load_tensor(f"{mod_path}.ux_core_v_scale", dev).float().unsqueeze(1)
                core_u = (uq * usc).to(torch_dtype).contiguous()
                core_v = (vq * vsc).to(torch_dtype).contiguous()
            svq_dim = int(meta.get("svq_dim", 0))
            svq_idx_t = load_tensor(f"{mod_path}.ux_svq_idx", dev) if svq_dim > 0 else None
            svq_sc_t = load_tensor(f"{mod_path}.ux_svq_scale", dev) if svq_dim > 0 else None
            svq_cb_t = load_tensor(f"{mod_path}.ux_svq_codebook", dev) if svq_dim > 0 else None
            p_list = [load_tensor(f"{mod_path}.ux_plane{pi}_packed", dev) for pi in range(meta.get("num_planes", 0))]
            s_list = [load_tensor(f"{mod_path}.ux_plane{pi}_scale", dev) for pi in range(meta.get("num_planes", 0))]
            oidx = load_tensor(f"{mod_path}.ux_outlier_idx", dev)
            oval = load_tensor(f"{mod_path}.ux_outlier_val", dev)
            if isinstance(target_mod, nn.Linear):
                bias_k = f"{mod_path}.bias"
                bias_t = None
                if bias_k in wmap:
                    bias_t = load_tensor(bias_k, dev).to(torch_dtype)
                    consumed_biases.add(bias_k)
                setattr(
                    parent,
                    attr,
                    UltronXLinear(
                        tuple(meta["shape"]),
                        meta,
                        core_u,
                        core_v,
                        p_list,
                        s_list,
                        oidx,
                        oval,
                        bias_t,
                        lut_dev,
                        svq_idx=svq_idx_t,
                        svq_scale=svq_sc_t,
                        svq_codebook=svq_cb_t,
                    ),
                )
            else:
                # Non-Linear 2D parameter fallback: reconstruct directly into parameter
                ux_tmp = UltronXLinear(
                    tuple(meta["shape"]),
                    meta,
                    core_u,
                    core_v,
                    p_list,
                    s_list,
                    oidx,
                    oval,
                    None,
                    lut_dev,
                    svq_idx=svq_idx_t,
                    svq_scale=svq_sc_t,
                    svq_codebook=svq_cb_t,
                )
                target_mod._parameters["weight"] = nn.Parameter(ux_tmp._reconstruct(torch_dtype), requires_grad=False)
            mounted_dense += 1
        if mounted_dense:
            print(f"  [Dense] Mounted {mounted_dense} On-the-Fly UltronXLinear layers on {dev.type.upper()}", flush=True)

        # 4. Stream all protected BF16/FP32/int64 tensors directly onto target device
        loaded_prot = 0
        for k, meta in manifest.items():
            if meta["codec"] not in ("bf16_protected", "fp16_protected") or k in consumed_biases:
                continue
            loc = _get_parent_and_attr(model, k)
            if loc is None:
                continue
            parent, attr = loc
            t = load_tensor(k, dev)
            if t.is_floating_point() and t.ndim >= 2:
                t = t.to(torch_dtype)
            existing = getattr(parent, attr)
            if isinstance(existing, nn.Parameter):
                parent._parameters[attr] = nn.Parameter(t, requires_grad=False)
            else:
                parent._buffers[attr] = t
            loaded_prot += 1
        print(f"  [Protected BF16] Loaded {loaded_prot} lossless critical tensors on {dev.type.upper()}", flush=True)

    # 5. Materialize any remaining non-persistent meta buffers (e.g. RotaryEmbedding.inv_freq on text/vision towers)
    for mname, mod in model.named_modules():
        has_meta_buf = any(b.device.type == "meta" for b in mod.buffers(recurse=False))
        if not has_meta_buf:
            continue
        rebuilt = False
        cand_cfgs: list[Any] = []
        if hasattr(mod, "config"):
            cand_cfgs.append(mod.config)
        if ("visual" in mname or "vision" in mname) and getattr(cfg, "vision_config", None) is not None:
            cand_cfgs.append(cfg.vision_config)
        if getattr(cfg, "text_config", None) is not None:
            cand_cfgs.append(cfg.text_config)
        cand_cfgs.append(cfg)
        for c_arg in cand_cfgs:
            try:
                fresh = mod.__class__(c_arg).to(dev)
                for bname, bval in fresh.named_buffers(recurse=False):
                    mod.register_buffer(bname, bval, persistent=False)
                rebuilt = True
                break
            except Exception:
                continue
        if not rebuilt:
            try:
                fresh = mod.__class__().to(dev)
                for bname, bval in fresh.named_buffers(recurse=False):
                    mod.register_buffer(bname, bval, persistent=False)
            except Exception:
                pass

    tie_emb = bool(
        getattr(cfg, "tie_word_embeddings", False)
        or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
    )
    lm_head_mod = getattr(model, "lm_head", None)
    lm_head_meta = bool(lm_head_mod is not None and hasattr(lm_head_mod, "weight") and lm_head_mod.weight.device.type == "meta")
    if (tie_emb or lm_head_meta) and hasattr(model, "tie_weights"):
        model.tie_weights()

    if (ckpt_dir / "generation_config.json").exists():
        try:
            from transformers import GenerationConfig

            model.generation_config = GenerationConfig.from_pretrained(str(ckpt_dir))
        except Exception:
            pass

    model.eval()
    gc.collect()
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cuda_ext = _LOAD_SVQ_CUDA_EXT()
        if _PATCH_CAUSAL_CONV1D is not None:
            _PATCH_CAUSAL_CONV1D(model)
        if _PATCH_GATED_DELTA_RULE is not None:
            _PATCH_GATED_DELTA_RULE()
        g_counts = _arm_ultron_cuda_graphs(model)
        torch.cuda.empty_cache()
        alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
        tier = "Native CUDA C++ SVQ+DeltaNet" if cuda_ext is not None else "Tiled Triton SVQ"
        print(
            f"[ULTRON-X v5.3 Ready] Live GPU VRAM Used: {alloc_gb:.2f} GB | "
            f"Turbo Engine: {tier} + Full-Block CUDAGraphs ({g_counts['mlp']} MLP + {g_counts['hc']} HyperConn + {g_counts['lin_attn']} LinearAttn)!",
            flush=True,
        )
    return model, tok


_IN_ULTRON_GRAPH_CAPTURE = False


def _is_decode_cuda_tensor(t: Any) -> bool:
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        return False
    if t.ndim <= 1:
        return int(t.numel()) <= 16384
    if t.shape[0] != 1:
        return False
    if t.ndim >= 3 and t.shape[1] != 1:
        return False
    return int(t.numel()) <= 65536


def _clone_graph_output(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, tuple):
        return tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in out)
    return out


def _is_graphable_output(out: Any) -> bool:
    if isinstance(out, torch.Tensor):
        return out.is_cuda
    if isinstance(out, tuple):
        return all(x is None or (isinstance(x, torch.Tensor) and x.is_cuda) for x in out)
    return False


def _wrap_method_with_cuda_graph(mod: nn.Module, method_name: str, *, on_fail_cb: Optional[Any] = None) -> bool:
    """Wrap a static-shape T=1 CUDA decode method with automatic multi-signature CUDAGraph capture & replay."""
    orig_fn = getattr(mod, method_name, None)
    if orig_fn is None or not callable(orig_fn) or getattr(orig_fn, "_is_ultron_graph_wrapped", False):
        return False

    graphs: dict[Any, dict[str, Any]] = {}
    warmups: dict[Any, int] = {}
    disabled: set[Any] = set()

    def _wrapped(*args, **kwargs):
        global _IN_ULTRON_GRAPH_CAPTURE
        if _IN_ULTRON_GRAPH_CAPTURE or torch.is_grad_enabled():
            return orig_fn(*args, **kwargs)
        # Validate every positional & keyword argument is a decode CUDA Tensor or immutable primitive
        t_pos: list[tuple[int, torch.Tensor]] = []
        t_kw: list[tuple[str, torch.Tensor]] = []
        s_pos: list[tuple[int, Any]] = []
        s_kw: list[tuple[str, Any]] = []
        for idx, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                if not _is_decode_cuda_tensor(a):
                    return orig_fn(*args, **kwargs)
                t_pos.append((idx, a))
            elif a is None or isinstance(a, (bool, int, float, str)):
                s_pos.append((idx, a))
            else:
                return orig_fn(*args, **kwargs)
        for k, v in sorted(kwargs.items()):
            if isinstance(v, torch.Tensor):
                if not _is_decode_cuda_tensor(v):
                    return orig_fn(*args, **kwargs)
                t_kw.append((k, v))
            elif v is None or isinstance(v, (bool, int, float, str)):
                s_kw.append((k, v))
            else:
                return orig_fn(*args, **kwargs)
        if not t_pos and not t_kw:
            return orig_fn(*args, **kwargs)

        sig = (
            tuple((i, tuple(t.shape), t.dtype) for i, t in t_pos),
            tuple((k, tuple(t.shape), t.dtype) for k, t in t_kw),
            tuple(s_pos),
            tuple(s_kw),
        )
        if sig in disabled:
            return orig_fn(*args, **kwargs)

        entry = graphs.get(sig)
        if entry is not None:
            for (_, t_in), buf in zip(t_pos, entry["pos_bufs"]):
                buf.copy_(t_in)
            for (_, t_in), buf in zip(t_kw, entry["kw_bufs"]):
                buf.copy_(t_in)
            entry["graph"].replay()
            return _clone_graph_output(entry["out"])

        w_cnt = warmups.get(sig, 0)
        if w_cnt < 2:
            warmups[sig] = w_cnt + 1
            return orig_fn(*args, **kwargs)
        if len(graphs) >= 4:
            return orig_fn(*args, **kwargs)

        # Capture CUDAGraph on side stream (official PyTorch zero-warning capture recipe)
        try:
            dev = t_pos[0][1].device if t_pos else t_kw[0][1].device
            pos_bufs = [t.detach().clone() for _, t in t_pos]
            kw_bufs = [t.detach().clone() for _, t in t_kw]
            a_list = list(args)
            for (i, _), buf in zip(t_pos, pos_bufs):
                a_list[i] = buf
            kw_dict = dict(kwargs)
            for (k, _), buf in zip(t_kw, kw_bufs):
                kw_dict[k] = buf

            s = torch.cuda.Stream(device=dev)
            cur_s = torch.cuda.current_stream(device=dev)
            s.wait_stream(cur_s)
            with torch.cuda.stream(s):
                probe_out = orig_fn(*a_list, **kw_dict)
            cur_s.wait_stream(s)
            if not _is_graphable_output(probe_out):
                disabled.add(sig)
                if on_fail_cb is not None:
                    on_fail_cb()
                return probe_out

            g = torch.cuda.CUDAGraph()
            _IN_ULTRON_GRAPH_CAPTURE = True
            try:
                with torch.cuda.graph(g):
                    g_out = orig_fn(*a_list, **kw_dict)
            finally:
                _IN_ULTRON_GRAPH_CAPTURE = False
            graphs[sig] = {"graph": g, "pos_bufs": pos_bufs, "kw_bufs": kw_bufs, "out": g_out}
            g.replay()
            return _clone_graph_output(g_out)
        except Exception:
            disabled.add(sig)
            if on_fail_cb is not None:
                on_fail_cb()
            return orig_fn(*args, **kwargs)

    _wrapped._is_ultron_graph_wrapped = True  # type: ignore[attr-defined]
    _wrapped._ultron_graphs = graphs  # type: ignore[attr-defined]
    setattr(mod, method_name, _wrapped)
    return True


def _wrap_gated_deltanet_with_cuda_graph(mod: nn.Module) -> bool:
    """Wrap a GatedDeltaNet `linear_attn` layer's T=1 decode step in a 1-slot Cache-Pointer-Keyed CUDAGraph!

    Runs 100% in-place Native CUDA C++ `causal_conv1d_update` + `gated_delta_rule_step` inside ONE graph replay,
    cutting 30-layer GatedDeltaNet decode latency from ~75ms to ~12ms with 0 MB VRAM leak across generations!
    """
    orig_fn = getattr(mod, "forward", None)
    if orig_fn is None or not callable(orig_fn) or getattr(orig_fn, "_is_ultron_graph_wrapped", False):
        return False

    graphs: dict[Any, dict[str, Any]] = {}
    disabled = {"flag": False}

    def _deltanet_t1_step(h: torch.Tensor, conv_st: torch.Tensor, rec_st: torch.Tensor) -> torch.Tensor:
        mixed_qkv = mod.in_proj_qkv(h).transpose(1, 2)
        z = mod.in_proj_z(h).reshape(1, 1, -1, mod.head_v_dim)
        b = mod.in_proj_b(h)
        a = mod.in_proj_a(h)
        mixed_qkv = _run_causal_conv1d_step(mixed_qkv, conv_st, mod.conv1d.weight.squeeze(1), mod.conv1d.bias, mod.activation)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        q, k, v = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        q = q.reshape(1, 1, -1, mod.head_k_dim)
        k = k.reshape(1, 1, -1, mod.head_k_dim)
        v = v.reshape(1, 1, -1, mod.head_v_dim)
        beta = b.sigmoid()
        g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias)
        core_out = _run_gated_delta_step(q, k, v, g, beta, rec_st, use_qk_l2norm=True)
        core_out = mod.norm(core_out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim)).reshape(1, 1, -1)
        return mod.out_proj(core_out)

    def _wrapped(hidden_states, cache=None, attention_mask=None, *args, **kwargs):
        global _IN_ULTRON_GRAPH_CAPTURE
        if (
            disabled["flag"]
            or _IN_ULTRON_GRAPH_CAPTURE
            or torch.is_grad_enabled()
            or args
            or not isinstance(hidden_states, torch.Tensor)
            or not hidden_states.is_cuda
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[1] != 1
            or cache is None
            or not (hasattr(cache, "get_conv_state") and hasattr(cache, "get_recurrent_state"))
            or (hasattr(cache, "is_recording_past") and cache.is_recording_past(mod.layer_idx))
            or (attention_mask is not None and not (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and attention_mask.shape == (1, 1)))
        ):
            return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, *args, **kwargs)

        conv_st = cache.get_conv_state(mod.layer_idx, state_idx=0)
        rec_st = cache.get_recurrent_state(mod.layer_idx, state_idx=0)
        if (
            conv_st is None
            or rec_st is None
            or not conv_st.is_cuda
            or not rec_st.is_cuda
            or not conv_st.is_contiguous()
            or not rec_st.is_contiguous()
        ):
            return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, *args, **kwargs)

        sig = (hidden_states.dtype, conv_st.data_ptr(), rec_st.data_ptr())
        entry = graphs.get(sig)
        if entry is not None:
            if hasattr(cache, "increase_count"):
                cache.increase_count(mod.layer_idx, 0)
            entry["h_buf"].copy_(hidden_states)
            entry["graph"].replay()
            return entry["out"].clone()

        # Capture fresh CUDAGraph for this cache's static conv_st & rec_st pointers (1 slot -> 0 VRAM leak!)
        try:
            dev = hidden_states.device
            graphs.clear()
            h_buf = hidden_states.detach().clone()
            # Warmup on side stream using temporary clones so we don't double-mutate live cache states!
            conv_tmp = conv_st.detach().clone()
            rec_tmp = rec_st.detach().clone()
            s = torch.cuda.Stream(device=dev)
            cur_s = torch.cuda.current_stream(device=dev)
            s.wait_stream(cur_s)
            with torch.cuda.stream(s):
                _ = _deltanet_t1_step(h_buf, conv_tmp, rec_tmp)
            cur_s.wait_stream(s)
            del conv_tmp, rec_tmp

            g = torch.cuda.CUDAGraph()
            _IN_ULTRON_GRAPH_CAPTURE = True
            try:
                with torch.cuda.graph(g):
                    g_out = _deltanet_t1_step(h_buf, conv_st, rec_st)
            finally:
                _IN_ULTRON_GRAPH_CAPTURE = False
            graphs[sig] = {"graph": g, "h_buf": h_buf, "out": g_out}
            if hasattr(cache, "increase_count"):
                cache.increase_count(mod.layer_idx, 0)
            g.replay()
            return g_out.clone()
        except Exception:
            disabled["flag"] = True
            return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, *args, **kwargs)

    _wrapped._is_ultron_graph_wrapped = True  # type: ignore[attr-defined]
    _wrapped._ultron_graphs = graphs  # type: ignore[attr-defined]
    setattr(mod, "forward", _wrapped)
    return True


def _arm_ultron_cuda_graphs(model: nn.Module) -> dict[str, int]:
    """Arm Full-Block CUDAGraphs on static-shape MLP, HyperConnection & GatedDeltaNet LinearAttn blocks."""
    nn_base_attrs = set(dir(nn.Module))
    counts = {"mlp": 0, "hc": 0, "lin_attn": 0}
    deltanet_req = (
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
        "conv1d", "A_log", "dt_bias", "norm", "out_proj",
        "key_dim", "value_dim", "head_k_dim", "head_v_dim", "layer_idx",
    )
    for mname, mod in model.named_modules():
        if "visual" in mname or "vision" in mname:
            continue
        low = mname.lower()
        if low.endswith(".mlp"):
            # Skip outer MLP graph if child experts use CPU LRU cache (CPU->GPU dynamic copies cannot be graphed)
            child_experts = [sm for sm in mod.modules() if isinstance(sm, UltronXFusedMoEExperts)]
            if any(getattr(ex, "_use_cache", False) for ex in child_experts):
                continue
            for ex in child_experts:
                ex._graph_disabled = True

            def _restore_inner(ex_list=child_experts):
                for ex in ex_list:
                    ex._graph_disabled = False

            if _wrap_method_with_cuda_graph(mod, "forward", on_fail_cb=_restore_inner):
                counts["mlp"] += 1
        elif low.endswith(".linear_attn") and all(hasattr(mod, a) for a in deltanet_req):
            if _wrap_gated_deltanet_with_cuda_graph(mod):
                counts["lin_attn"] += 1
        elif "hyper_connection" in low and low.count("hyper_connection") == 1 and "." not in low.split("hyper_connection", 1)[1]:
            wrapped_hc = False
            if _wrap_method_with_cuda_graph(mod, "forward"):
                wrapped_hc = True
            # Also wrap any custom public tensor methods (e.g. width_connection / depth_connection / mix / combine)
            for attr in dir(mod.__class__):
                if attr.startswith("_") or attr in nn_base_attrs or attr == "forward":
                    continue
                val = getattr(mod.__class__, attr, None)
                if callable(val) and not isinstance(val, (staticmethod, classmethod, property)):
                    if _wrap_method_with_cuda_graph(mod, attr):
                        wrapped_hc = True
            if wrapped_hc:
                counts["hc"] += 1
    return counts


def format_ultron_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Format chat messages cleanly across Jinja tokenizers, pure-Python tokenizers (Qwen4), and ChatML fallbacks."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
    added = getattr(tokenizer, "added_tokens_encoder", None) or {}
    if eos_tok == "<|im_end|>" or "<|im_start|>" in added:
        parts = []
        if not messages or messages[0].get("role") != "system":
            parts.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>")
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"


def run_quick_intelligence_suite(
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 160,
) -> list[dict[str, str]]:
    """Run a 4-domain live streaming intelligence sanity & reasoning test (Math, Logic, Coding, Indonesian)."""
    import time
    from transformers import TextStreamer

    prompts = [
        ("Math Reasoning", "Sebuah toko menjual 3 buku dan 2 pulpen seharga Rp46.000. Jika harga 1 buku Rp12.000, berapa harga 1 pulpen? Jelaskan langkahnya singkat dan berikan angka akhirnya."),
        ("Logic Trap", "Jika 5 mesin membutuhkan waktu 5 menit untuk membuat 5 barang, berapa menit waktu yang dibutuhkan 100 mesin untuk membuat 100 barang? Jawab singkat dan jelas."),
        ("Python Coding", "Write a clean Python function `is_palindrome(s: str) -> bool` that ignores spaces, punctuation, and case. Include 2 quick assertions."),
        ("Technical Explanation", "Jelaskan dalam 3 poin singkat perbedaan Sparse MoE dan Dense LLM."),
    ]
    results: list[dict[str, str]] = []
    cuda_dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    dev = cuda_dev or next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_id = gen_eos if gen_eos is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    for title, prompt in prompts:
        text = format_ultron_chat_prompt(tokenizer, [{"role": "user", "content": prompt}])
        inputs = tokenizer(text, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        print(f"\n--- [{title}] ---\nQ: {prompt}\nA: ", end="", flush=True)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                streamer=streamer,
            )
        dt_s = max(time.perf_counter() - t0, 1e-4)
        new_toks = out_ids[0][inputs["input_ids"].shape[1] :]
        gen = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
        print(f"[{int(new_toks.numel())} tok in {dt_s:.1f}s -> {int(new_toks.numel())/dt_s:.2f} tok/s]", flush=True)
        results.append({"task": title, "prompt": prompt, "response": gen})

    # Lightweight 12-token X-Ray Decode Latency Breakdown (MoE vs Attention/DeltaNet vs CPU N-Gram vs Other)
    try:
        profile_ultron_decode(model, tokenizer, num_tokens=12)
    except Exception:
        pass
    return results


def profile_ultron_decode(model: Any, tokenizer: Any, *, num_tokens: int = 12) -> dict[str, float]:
    """Measure TRUE un-hooked pure decode tok/s + 6-way ms/tok breakdown (MLP | HyperConn | Attn | N-Gram | LMHead | Other)."""
    import time

    cuda_dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    dev = cuda_dev or next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    is_cuda = dev.type == "cuda"

    def _sync():
        if is_cuda:
            torch.cuda.synchronize(dev)

    inputs = tokenizer("Explain gravity briefly:", return_tensors="pt")
    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    # 1. Measure TRUE un-hooked pure decode latency (subtract 1-token prefill from N+1 tokens -> 0 prefill/hook distortion!)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=3, min_new_tokens=3, do_sample=False)
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=1, min_new_tokens=1, do_sample=False)
    _sync()
    t_prefill = (time.perf_counter() - t0) * 1000.0

    _sync()
    t1 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=num_tokens + 1, min_new_tokens=num_tokens + 1, do_sample=False)
    _sync()
    t_total = (time.perf_counter() - t1) * 1000.0
    pure_ms = max(0.1, (t_total - t_prefill) / max(num_tokens, 1))
    pure_tps = 1000.0 / pure_ms

    # Count active captured CUDA Graphs across the model
    active_graphs = 0
    for mod in model.modules():
        if getattr(mod, "_t1_graph", None) is not None:
            active_graphs += 1
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            fn = mod.__dict__.get(attr)
            if fn is not None and getattr(fn, "_is_ultron_graph_wrapped", False):
                active_graphs += len(getattr(fn, "_ultron_graphs", {}))

    # 2. Detailed 6-token component breakdown (splits LinearAttn vs FullAttn!)
    acc = {"mlp": 0.0, "hc": 0.0, "lin_attn": 0.0, "full_attn": 0.0, "ngram": 0.0, "lm_head": 0.0}
    starts: dict[int, float] = {}
    handles = []
    p_toks = 6

    def _mk_pre(cat: str):
        def _pre(mod, inp):
            if cat == "ngram":
                if inp and isinstance(inp[0], torch.Tensor) and inp[0].numel() <= 32:
                    _sync()
                    starts[id(mod)] = time.perf_counter()
            elif inp and isinstance(inp[0], torch.Tensor) and inp[0].numel() > 0:
                if (inp[0].ndim == 2 and inp[0].shape[0] == 1) or (inp[0].ndim >= 3 and inp[0].shape[0] == 1 and inp[0].shape[1] == 1):
                    _sync()
                    starts[id(mod)] = time.perf_counter()
        return _pre

    def _mk_post(cat: str):
        def _post(mod, inp, out):
            t_s = starts.pop(id(mod), None)
            if t_s is not None:
                _sync()
                acc[cat] += (time.perf_counter() - t_s) * 1000.0
        return _post

    for mname, mod in model.named_modules():
        if "visual" in mname or "vision" in mname:
            continue
        if mname.endswith(".mlp"):
            handles.append(mod.register_forward_pre_hook(_mk_pre("mlp")))
            handles.append(mod.register_forward_hook(_mk_post("mlp")))
        elif "hyper_connection" in mname and "." not in mname.split("hyper_connection", 1)[1]:
            handles.append(mod.register_forward_pre_hook(_mk_pre("hc")))
            handles.append(mod.register_forward_hook(_mk_post("hc")))
        elif isinstance(mod, UltronXShardedNgramEmbedding):
            handles.append(mod.register_forward_pre_hook(_mk_pre("ngram")))
            handles.append(mod.register_forward_hook(_mk_post("ngram")))
        elif mname.endswith(".linear_attn"):
            handles.append(mod.register_forward_pre_hook(_mk_pre("lin_attn")))
            handles.append(mod.register_forward_hook(_mk_post("lin_attn")))
        elif mname.endswith(".self_attn"):
            handles.append(mod.register_forward_pre_hook(_mk_pre("full_attn")))
            handles.append(mod.register_forward_hook(_mk_post("full_attn")))
        elif mname == "lm_head" or mname.endswith(".lm_head"):
            handles.append(mod.register_forward_pre_hook(_mk_pre("lm_head")))
            handles.append(mod.register_forward_hook(_mk_post("lm_head")))

    try:
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=p_toks + 1, min_new_tokens=p_toks + 1, do_sample=False)
        mlp_ms = acc["mlp"] / p_toks
        hc_ms = acc["hc"] / p_toks
        la_ms = acc["lin_attn"] / p_toks
        fa_ms = acc["full_attn"] / p_toks
        ng_ms = acc["ngram"] / p_toks
        lm_ms = acc["lm_head"] / p_toks
        print(
            f"\n[Turbo X-Ray Profile] Pure Decode: {pure_ms:.1f} ms/tok ({pure_tps:.2f} tok/s) | Active CUDAGraphs: {active_graphs}\n"
            f"  Breakdown (synced): MLP+MoE={mlp_ms:.1f}ms | HyperConn={hc_ms:.1f}ms | LinearAttn={la_ms:.1f}ms | FullAttn={fa_ms:.1f}ms | PLE N-Gram={ng_ms:.1f}ms | LMHead={lm_ms:.1f}ms",
            flush=True,
        )
        return {
            "pure_ms": pure_ms,
            "pure_tok_s": pure_tps,
            "active_graphs": float(active_graphs),
            "mlp_ms": mlp_ms,
            "hc_ms": hc_ms,
            "lin_attn_ms": la_ms,
            "full_attn_ms": fa_ms,
            "ngram_ms": ng_ms,
            "lm_head_ms": lm_ms,
        }
    finally:
        for h in handles:
            h.remove()
