"""Lossless Outlier Smoothing & Orthogonal Rotation (Offline-Fusable SmoothQuant & QuaRot Hadamard)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _largest_pow2_divisor(n: int, max_block: int = 256) -> int:
    b = 1
    while b * 2 <= max_block and (n % (b * 2) == 0):
        b *= 2
    return b


def hadamard_matrix(n: int) -> np.ndarray:
    """Construct an exact normalized Sylvester Hadamard matrix H_n (H^T H = I) for power-of-2 `n`."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(n))).astype(np.float32)


def apply_block_hadamard(arr: np.ndarray, *, axis: int = -1, max_block: int = 128) -> np.ndarray:
    """Apply an exact orthogonal block-diagonal Hadamard transform along `axis` (self-inverse: Q^T Q = I).

    Because H is symmetric and orthogonal, applying it identically to weights (along input axis)
    and activations (along feature axis) preserves matrix multiplication `X W^T == (X Q)(W Q)^T`
    with zero precision loss while dispersing channel outliers prior to low-bit quantization.
    """
    x = np.asarray(arr, dtype=np.float32)
    x_moved = np.moveaxis(x, axis, -1)
    dim = x_moved.shape[-1]
    blk = _largest_pow2_divisor(dim, max_block=max_block)
    if blk <= 1:
        # Handle odd/non-power-of-2 dimensions cleanly via power-of-2 chunk + residual identity
        pow2 = 1 << (dim.bit_length() - 1)
        h = hadamard_matrix(min(pow2, max_block))
        bsz = h.shape[0]
        usable = (dim // bsz) * bsz
        out = x_moved.copy()
        prefix_shape = x_moved.shape[:-1]
        reshaped = x_moved[..., :usable].reshape(*prefix_shape, usable // bsz, bsz)
        out[..., :usable] = (reshaped @ h).reshape(*prefix_shape, usable)
        return np.moveaxis(out, -1, axis).astype(np.float32)

    h = hadamard_matrix(blk)
    prefix_shape = x_moved.shape[:-1]
    reshaped = x_moved.reshape(*prefix_shape, dim // blk, blk)
    rotated = (reshaped @ h).reshape(*prefix_shape, dim)
    return np.moveaxis(rotated, -1, axis).astype(np.float32)


@dataclass
class SmoothQuantResult:
    scales: np.ndarray  # shape: (in_features,)
    smoothed_weight: np.ndarray  # W * diag(s)
    inv_activation_scales: np.ndarray  # 1 / s (fused into preceding RMSNorm/LayerNorm!)
    outlier_reduction_ratio: float


def compute_offline_fusable_smoothquant(
    weight: np.ndarray,
    activation_abs_max: np.ndarray,
    *,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> SmoothQuantResult:
    """Offline-fusable SmoothQuant channel equalization (Xiao et al., ICML 2023).

    Migrates quantization difficulty from outlier activations into weights via:
        s_j = max(|X_j|)^alpha / max(|W_{:, j}|)^(1 - alpha)
    The inverse scale `1 / s` is fused directly into the preceding RMSNorm/LayerNorm weights,
    keeping the exported checkpoint 100% drop-in compatible with llama.cpp, vLLM, and transformers.
    """
    w = np.asarray(weight, dtype=np.float32)
    act_max = np.maximum(np.asarray(activation_abs_max, dtype=np.float32).reshape(-1), eps)
    if w.ndim != 2 or w.shape[1] != act_max.shape[0]:
        raise ValueError(f"Expected 2D weight matching activation dim, got {w.shape} vs {act_max.shape}")

    w_col_max = np.maximum(np.max(np.abs(w), axis=0), eps)
    scales = np.power(act_max, alpha) / np.power(w_col_max, 1.0 - alpha)
    scales = np.clip(scales, 1e-3, 1e3).astype(np.float32)
    inv_scales = (1.0 / scales).astype(np.float32)

    w_smooth = (w * scales[None, :]).astype(np.float32)
    # Measure peak-to-median outlier compression on the activation side after absorbing inv_scales
    orig_peak_ratio = float(np.max(act_max) / max(float(np.median(act_max)), eps))
    new_act_max = act_max * inv_scales
    new_peak_ratio = float(np.max(new_act_max) / max(float(np.median(new_act_max)), eps))
    reduction = orig_peak_ratio / max(new_peak_ratio, eps)

    return SmoothQuantResult(
        scales=scales,
        smoothed_weight=w_smooth,
        inv_activation_scales=inv_scales,
        outlier_reduction_ratio=round(reduction, 3),
    )
