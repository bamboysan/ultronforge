"""Dual NumPy / PyTorch tensor utility backend for local CPU & Colab L4 GPU parity."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch

    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False
    HAS_CUDA = False


def get_runtime_capabilities() -> dict[str, Any]:
    """Inspect local compute capabilities without throwing if GPU/torch is absent."""
    info: dict[str, Any] = {
        "has_torch": HAS_TORCH,
        "has_cuda": HAS_CUDA,
        "device_name": "CPU (NumPy Out-of-Core Engine)",
        "vram_gb": 0.0,
        "bf16_supported": False,
    }
    if HAS_TORCH and HAS_CUDA:
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def to_numpy_f32(arr: Any) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor into a contiguous float32 ndarray."""
    if HAS_TORCH and isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(arr, dtype=np.float32)


def cast_output_dtype(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """Cast float32 ndarray back to target storage dtype (NumPy-compatible)."""
    if dtype_name == "float16":
        return arr.astype(np.float16)
    # NumPy does not natively serialize bfloat16 without ml_dtypes/torch;
    # keep float16 for compact NumPy storage unless torch is used on GPU.
    if dtype_name == "bfloat16":
        return arr.astype(np.float16)
    return arr.astype(np.float32)


def safe_softmax(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax."""
    scaled = logits.astype(np.float64) / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=axis, keepdims=True)).astype(np.float32)


def safe_log_softmax(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable log-softmax."""
    scaled = logits.astype(np.float64) / max(temperature, 1e-6)
    max_val = np.max(scaled, axis=axis, keepdims=True)
    shifted = scaled - max_val
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return (shifted - lse).astype(np.float32)
