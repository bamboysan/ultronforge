"""3-Tier Auto-Dispatching Fused Kernel Loader (Native CUDA C++ Extension -> Triton -> PyTorch Factored).

Automatically compiles and caches `csrc/ultron_x_fused.cu` via PyTorch JIT when running on a CUDA GPU
with `nvcc` available, falling back seamlessly to our Fused Triton Base-3 kernel and then to exact
Zero-Materialization PyTorch Factored GEMV on CPU/MPS/non-nvcc systems.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Optional

from ultronforge.kernels.triton_base3 import HAS_TRITON, base3_packed_gemv

CUDA_SRC_PATH = Path(__file__).parent / "csrc" / "ultron_x_fused.cu"
_CACHED_EXT: Any = False  # False = uninitialized, None = unavailable, module = loaded


def get_kernel_backend_status() -> dict[str, Any]:
    """Inspect available ULTRON-X kernel acceleration tiers in the active runtime."""
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False

    has_nvcc = bool(shutil.which("nvcc"))
    triton_ok = bool(HAS_TRITON and has_cuda)
    cuda_cpp_ready = bool(has_cuda and has_nvcc and CUDA_SRC_PATH.exists())
    active = "cuda_cpp_ext" if cuda_cpp_ready else ("triton_base3" if triton_ok else "pytorch_factored")
    return {
        "active_tier": active,
        "cuda_cpp_ext_ready": cuda_cpp_ready,
        "cuda_source_exists": CUDA_SRC_PATH.exists(),
        "triton_cuda_ready": triton_ok,
        "pytorch_factored_ready": True,
        "has_cuda": has_cuda,
        "has_nvcc": has_nvcc,
    }


def load_ultron_x_cuda_ext(*, verbose: bool = False) -> Optional[Any]:
    """JIT-compile and cache the native CUDA C++ ULTRON-X fused kernel extension when CUDA + nvcc exist."""
    global _CACHED_EXT
    if _CACHED_EXT is not False:
        return _CACHED_EXT

    status = get_kernel_backend_status()
    if not status["cuda_cpp_ext_ready"]:
        _CACHED_EXT = None
        return None

    try:
        from torch.utils.cpp_extension import load

        _CACHED_EXT = load(
            name="ultron_x_fused_cuda_ext",
            sources=[str(CUDA_SRC_PATH)],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=verbose,
        )
        return _CACHED_EXT
    except Exception:
        _CACHED_EXT = None
        return None


def _pytorch_sparse_outlier_gemv(x_e: Any, oidx: Any, oval: Any, out_features: int, in_features: int) -> Any:
    import torch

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


def fused_sparse_and_base3_gemv(
    y_accum: Any,
    x_orig: Any,
    *,
    oidx: Any,
    oval: Any,
    out_features: int,
    in_features: int,
    x_rot: Optional[Any] = None,
    planes_packed: Optional[list[Any]] = None,
    planes_scale: Optional[list[Any]] = None,
    group_size: int = 128,
    lut: Optional[Any] = None,
) -> Any:
    """3-Tier Fused Residual GEMV: `y_accum + x_orig @ S^T + x_rot @ T^T` with ZERO `(M, N)` materialization.

    Tier 1: Native CUDA C++ Extension (`ultron_x_fused.cu`) — single fused path on NVIDIA GPUs with `nvcc`.
    Tier 2: Fused Triton Base-3 LUT Kernel (`triton_base3.py`) + sparse gather-MAC.
    Tier 3: Exact Zero-Materialization PyTorch fallback (CPU / MPS / CUDA without compilers).
    """
    import torch

    p_list = planes_packed or []
    s_list = planes_scale or []

    # Tier 1: Native Compiled CUDA C++ Extension
    if y_accum.is_cuda:
        ext = load_ultron_x_cuda_ext()
        if ext is not None:
            xr = x_rot if x_rot is not None else torch.empty((0,), dtype=x_orig.dtype, device=x_orig.device)
            return ext.ultron_x_fused_sparse_base3_gemv(
                y_accum,
                x_orig,
                xr,
                oidx,
                oval,
                p_list,
                s_list,
                int(out_features),
                int(in_features),
                int(group_size),
            )

    # Tier 2 (Triton on CUDA) & Tier 3 (PyTorch Factored Fallback)
    y = y_accum
    if oidx.numel() > 0:
        y = y + _pytorch_sparse_outlier_gemv(x_orig, oidx, oval, out_features, in_features)
    if p_list and x_rot is not None:
        y = y + base3_packed_gemv(x_rot, p_list, s_list, out_features, group_size, lut=lut)
    return y
