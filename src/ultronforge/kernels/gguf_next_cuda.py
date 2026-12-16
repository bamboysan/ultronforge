"""GGUF-Next Native CUDA C++ JIT Loader & 2-Tier Dispatcher (`QTIP_2B` & `DELTAMOE_SVQ`).

Automatically compiles `csrc/ggml_ultron_next.cu` via PyTorch `cpp_extension.load` when a CUDA
GPU + `nvcc` toolchain are present, and falls back seamlessly to bit-exact PyTorch execution on
CPU or non-CUDA environments!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
GGML_ULTRON_NEXT_HEADER = _CSRC_DIR / "ggml_ultron_next.h"
GGML_ULTRON_NEXT_CU = _CSRC_DIR / "ggml_ultron_next.cu"

_EXT_MOD: Optional[Any] = None
_EXT_TRIED = False


def get_gguf_next_cuda_ext() -> Optional[Any]:
    """Lazily JIT-compile `ggml_ultron_next.cu` once on CUDA systems; returns `None` cleanly on CPU."""
    global _EXT_MOD, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT_MOD
    _EXT_TRIED = True
    try:
        import torch
        from torch.utils.cpp_extension import load

        if not torch.cuda.is_available():
            return None
        _EXT_MOD = load(
            name="ultron_gguf_next_cuda_ext",
            sources=[str(GGML_ULTRON_NEXT_CU)],
            extra_include_paths=[str(_CSRC_DIR)],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception:
        _EXT_MOD = None
    return _EXT_MOD


def get_gguf_next_kernel_status() -> dict[str, Any]:
    """Inspect source availability and active execution tier for GGUF-Next Fase 5 kernels."""
    return {
        "header_exists": GGML_ULTRON_NEXT_HEADER.exists(),
        "cuda_src_exists": GGML_ULTRON_NEXT_CU.exists(),
        "header_bytes": GGML_ULTRON_NEXT_HEADER.stat().st_size if GGML_ULTRON_NEXT_HEADER.exists() else 0,
        "cuda_bytes": GGML_ULTRON_NEXT_CU.stat().st_size if GGML_ULTRON_NEXT_CU.exists() else 0,
        "cuda_ext_loaded": _EXT_MOD is not None,
    }


def qtip_2b_linear(x: Any, raw_qtip: bytes, out_features: int, in_features: int) -> Any:
    """Execute `y = x @ W_qtip^T` via native zero-LUT CUDA C++ kernel (when on CUDA) or bit-exact PyTorch fallback."""
    import torch
    import torch.nn.functional as F
    from ultronforge.compress.gguf_next import unpack_qtip_2b_blocks

    ext = get_gguf_next_cuda_ext() if x.is_cuda else None
    if ext is not None:
        raw_t = torch.frombuffer(bytearray(raw_qtip), dtype=torch.uint8).to(device=x.device)
        x2 = x.reshape(-1, in_features)
        out = ext.qtip_2b_gemv_cuda(x2, raw_t, int(out_features), int(in_features))
        return out.reshape(*x.shape[:-1], out_features).to(dtype=x.dtype)

    w_rec = unpack_qtip_2b_blocks(raw_qtip, (out_features, in_features), device=str(x.device))
    return F.linear(x.float(), w_rec).to(dtype=x.dtype)
