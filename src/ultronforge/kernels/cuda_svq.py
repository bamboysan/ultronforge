"""ULTRON-X v5.1 Native CUDA C++ SVQ Turbo Engine & 3-Tier Auto-Dispatcher.

Compiles & caches `csrc/ultron_x_svq_fused.cu` via PyTorch JIT on CUDA GPUs with `nvcc`:
  - Tier 1 (Fastest): Native CUDA C++ Shared-Memory Tiled SVQ + Zero-Copy Sparse FP16 Outliers
    + Zero-Copy Indexed Int8 Core GEMV + 1-Launch Causal Conv1d Update (CUDAGraph-safe!)
  - Tier 2 (Fast): Tiled Zero-Division Triton SVQ Kernel (`triton_svq.py`)
  - Tier 3 (Universal): Vectorized PyTorch CPU/MPS fallback
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

CUDA_SVQ_SRC_PATH = Path(__file__).parent / "csrc" / "ultron_x_svq_fused.cu"
_CACHED_SVQ_EXT: Any = False  # False = uninitialized, None = unavailable, module = loaded
_CONV1D_PATCHED = False


def get_svq_cuda_status() -> dict[str, Any]:
    """Return status of ULTRON-X v5.1 Native CUDA C++ SVQ Turbo acceleration."""
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    has_nvcc = bool(shutil.which("nvcc"))
    has_ninja = bool(shutil.which("ninja"))
    ready = bool(has_cuda and has_nvcc and CUDA_SVQ_SRC_PATH.exists())
    return {
        "svq_cuda_cpp_ready": ready,
        "has_cuda": has_cuda,
        "has_nvcc": has_nvcc,
        "has_ninja": has_ninja,
        "source_exists": CUDA_SVQ_SRC_PATH.exists(),
    }


def load_ultron_x_svq_cuda_ext(*, verbose: bool = False) -> Optional[Any]:
    """JIT-compile and cache `ultron_x_svq_fused.cu` when CUDA + nvcc exist."""
    global _CACHED_SVQ_EXT
    if _CACHED_SVQ_EXT is not False:
        return _CACHED_SVQ_EXT

    status = get_svq_cuda_status()
    if not status["svq_cuda_cpp_ready"]:
        _CACHED_SVQ_EXT = None
        return None

    if not status["has_ninja"]:
        try:
            print("[ULTRON-X v5.1 Turbo] Auto-installing ninja (1.5s) for Native CUDA C++ SVQ JIT...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
        except Exception:
            pass

    try:
        from torch.utils.cpp_extension import load

        build_dir = Path(tempfile.gettempdir()) / "ultronforge_svq_cuda_v51"
        build_dir.mkdir(parents=True, exist_ok=True)
        print("[ULTRON-X v5.1 Turbo] Compiling Native CUDA C++ SVQ+Outlier+Conv1d kernels (cached ~8s first run)...", flush=True)
        _CACHED_SVQ_EXT = load(
            name="ultron_x_svq_fused_v51",
            sources=[str(CUDA_SVQ_SRC_PATH)],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=str(build_dir),
            verbose=verbose,
        )
        print("[ULTRON-X v5.1 Turbo] Native CUDA C++ SVQ+Outlier+Conv1d kernels ACTIVE!", flush=True)
        return _CACHED_SVQ_EXT
    except Exception as exc:
        print(f"[ULTRON-X v5.1 Turbo] Native CUDA C++ JIT skipped ({exc}); using Tiled Triton SVQ.", flush=True)
        _CACHED_SVQ_EXT = None
        return None


def int8_core_indexed_gemv(
    xv: Any,
    cores_q: Any,
    cores_sc: Any,
    expert_ids: Any,
    *,
    shared_x: bool,
) -> Any:
    """Zero-copy indexed Int8 Tucker core GEMV `(K, R_u)` — CUDA C++ Tier 1 or PyTorch fallback."""
    import torch

    if xv.is_cuda:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            xv_c = xv if xv.is_contiguous() else xv.contiguous()
            cq_c = cores_q if cores_q.is_contiguous() else cores_q.contiguous()
            sc_c = cores_sc if (cores_sc.is_contiguous() and cores_sc.dtype == torch.float16) else cores_sc.to(torch.float16).contiguous()
            ei_c = expert_ids if (expert_ids.is_contiguous() and expert_ids.dtype == torch.int64) else expert_ids.to(torch.int64).contiguous()
            return ext.int8_core_indexed_gemv(xv_c, cq_c, sc_c, ei_c, bool(shared_x))

    dt = xv.dtype
    cq = cores_q[expert_ids].to(dt) * cores_sc[expert_ids].to(dt).unsqueeze(2)
    if shared_x:
        xv_1d = xv[0] if xv.ndim == 2 else xv
        return torch.matmul(cq, xv_1d)
    return torch.bmm(cq, xv.unsqueeze(2)).squeeze(2)


def svq_outliers_fused_add(
    x: Any,
    x_rot: Any,
    y_base: Optional[Any],
    idx_bank: Any,
    sc_bank: Any,
    codebook: Any,
    oidx_bank: Optional[Any],
    oval_bank: Optional[Any],
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    shared_x: bool,
    expert_ids: Optional[Any] = None,
) -> Any:
    """Fused `y_base + x_rot @ W_svq^T + x @ S_sparse^T` across K active experts in ONE C++ call!

    Tier 1: Native CUDA C++ Shared-Memory Tiled SVQ + Zero-Copy Sparse FP16 Outliers (`ultron_x_svq_fused.cu`).
    Tier 2: Tiled Zero-Division Triton SVQ (`triton_svq.py`) + sparse scatter-add.
    Tier 3: Exact vectorized PyTorch CPU/MPS fallback.
    """
    import torch
    from ultronforge.kernels.triton_svq import svq_batched_experts_gemv

    if x_rot.is_cuda:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            dt = x_rot.dtype
            x_c = (x if (x.is_contiguous() and x.dtype == dt) else x.to(dt).contiguous())
            xr_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
            yb_c = None
            if y_base is not None:
                yb_c = y_base if (y_base.is_contiguous() and y_base.dtype == dt) else y_base.to(dt).contiguous()
            ib_c = idx_bank if idx_bank.is_contiguous() else idx_bank.contiguous()
            sb_c = sc_bank if (sc_bank.is_contiguous() and sc_bank.dtype == torch.float16) else sc_bank.to(torch.float16).contiguous()
            cb_c = codebook if (codebook.is_contiguous() and codebook.dtype == torch.float16) else codebook.to(torch.float16).contiguous()
            oi_c = None
            ov_c = None
            if oidx_bank is not None and oval_bank is not None and oidx_bank.numel() > 0:
                oi_c = oidx_bank if (oidx_bank.is_contiguous() and oidx_bank.dtype == torch.int32) else oidx_bank.to(torch.int32).contiguous()
                ov_c = oval_bank if (oval_bank.is_contiguous() and oval_bank.dtype == torch.float16) else oval_bank.to(torch.float16).contiguous()
            ei_c = None
            if expert_ids is not None:
                ei_c = expert_ids if (expert_ids.is_contiguous() and expert_ids.dtype == torch.int64) else expert_ids.to(torch.int64).contiguous()
            return ext.svq_outliers_fused_add(
                x_c, xr_c, yb_c, ib_c, sb_c, cb_c, oi_c, ov_c, ei_c, int(out_features), int(group_size), bool(shared_x)
            )

    # Tier 2 / Tier 3 fallback (Tiled Triton SVQ on CUDA, or PyTorch CPU)
    dt = x_rot.dtype
    y_svq = svq_batched_experts_gemv(
        x_rot, idx_bank, sc_bank, codebook, out_features, group_size, shared_x=shared_x, expert_ids=expert_ids
    )
    out = (y_base.to(dt) + y_svq) if y_base is not None else y_svq
    if oidx_bank is not None and oval_bank is not None and oidx_bank.shape[1] > 0:
        oidx = (oidx_bank[expert_ids] if expert_ids is not None else oidx_bank).to(torch.long)
        oval = (oval_bank[expert_ids] if expert_ids is not None else oval_bank).to(dt)
        rows = torch.div(oidx, in_features, rounding_mode="floor")
        cols = oidx - rows * in_features
        x_t = x if x.dtype == dt else x.to(dt)
        x_vals = x_t[0][cols] if shared_x else x_t.gather(1, cols)
        out = out.clone()
        out.scatter_add_(1, rows, x_vals * oval)
    return out


def ultron_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Optional[Any] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[Any] = None,
    conv_state_indices: Optional[Any] = None,
    *,
    fallback_fn: Optional[Any] = None,
) -> Any:
    """Drop-in CUDA C++ accelerated `causal_conv1d_update` for Qwen4/DeltaNet when `causal_conv1d` isn't installed."""
    import torch
    import torch.nn.functional as F

    is_3d = x.ndim == 3
    can_fast = (
        x.is_cuda
        and conv_state.is_cuda
        and conv_state.is_contiguous()
        and cache_seqlens is None
        and conv_state_indices is None
        and (not is_3d or x.shape[2] == 1)
        and activation in (None, "silu", "swish")
    )
    if can_fast:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            x2d = (x.squeeze(2) if is_3d else x).contiguous()
            w2d = (weight.squeeze(1) if weight.ndim == 3 else weight).to(x2d.dtype).contiguous()
            b1d = bias.to(x2d.dtype).contiguous() if bias is not None else None
            out2d = ext.causal_conv1d_update(x2d, conv_state, w2d, b1d, activation in ("silu", "swish"))
            return out2d.unsqueeze(2) if is_3d else out2d

    if fallback_fn is not None:
        return fallback_fn(
            x, conv_state, weight, bias=bias, activation=activation,
            cache_seqlens=cache_seqlens, conv_state_indices=conv_state_indices,
        )

    # Pure PyTorch exact reference (handles both T=1 and T>1 cleanly)
    dt = x.dtype
    x_in = x if is_3d else x.unsqueeze(2)
    b_sz, d_sz, seq_len = x_in.shape
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    width = conv_state.shape[2]
    if seq_len == 1:
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x_in[:, :, 0]
        y = torch.sum(conv_state.float() * w2d.float().unsqueeze(0), dim=-1)
        if bias is not None:
            y = y + bias.float().unsqueeze(0)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        y = y.to(dt)
        return y.unsqueeze(2) if is_3d else y
    new_state = torch.cat([conv_state, x_in], dim=-1)
    conv_state.copy_(new_state[:, :, -width:])
    y = F.conv1d(new_state.float(), w2d.float().unsqueeze(1), bias.float() if bias is not None else None, groups=d_sz)
    y = y[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y.to(dt)


def patch_transformers_causal_conv1d(model: Optional[Any] = None) -> bool:
    """Patch Hugging Face `transformers` slow `causal_conv1d_update` fallback with our Native CUDA C++ kernel!

    Activates when third-party `causal_conv1d` is NOT installed AND our CUDA C++ JIT succeeded.
    Handles both module-level `causal_conv1d_update` (even when `None`) and bound submodule attributes!
    """
    global _CONV1D_PATCHED
    try:
        import importlib.util

        if importlib.util.find_spec("causal_conv1d") is not None:
            return False  # Real third-party causal_conv1d is already installed!
    except Exception:
        pass

    ext = load_ultron_x_svq_cuda_ext()
    if ext is None:
        return False

    def _make_wrapper(orig_fn):
        def _wrapped(hidden_states, conv_state, weight, bias=None, activation=None, *args, **kwargs):
            if args and orig_fn is not None:
                return orig_fn(hidden_states, conv_state, weight, bias, activation, *args, **kwargs)
            return ultron_causal_conv1d_update(
                hidden_states,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                cache_seqlens=kwargs.get("cache_seqlens"),
                conv_state_indices=kwargs.get("conv_state_indices"),
                fallback_fn=orig_fn,
            )

        _wrapped._is_ultron_patched = True  # type: ignore[attr-defined]
        return _wrapped

    patched_mods = 0
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("transformers.models.") or mod is None:
            continue
        if hasattr(mod, "causal_conv1d_update"):
            orig = getattr(mod, "causal_conv1d_update", None)
            if orig is not None and getattr(orig, "_is_ultron_patched", False):
                continue
            setattr(mod, "causal_conv1d_update", _make_wrapper(orig))
            patched_mods += 1

    patched_sub = 0
    if model is not None:
        for submod in model.modules():
            if hasattr(submod, "causal_conv1d_update"):
                orig_s = getattr(submod, "causal_conv1d_update", None)
                if orig_s is not None and getattr(orig_s, "_is_ultron_patched", False):
                    continue
                setattr(submod, "causal_conv1d_update", _make_wrapper(orig_s))
                patched_sub += 1

    patched_any = (patched_mods + patched_sub) > 0
    if patched_any:
        _CONV1D_PATCHED = True
        print(
            f"[ULTRON-X v5.1 Turbo] Patched `causal_conv1d_update` with Native CUDA C++ kernel ({patched_mods} modules, {patched_sub} submodules)!",
            flush=True,
        )
    return patched_any or _CONV1D_PATCHED
