"""Activation-Aware Low-Rank SVD (ASVD / SVD-LLM) matrix compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SVDCompressionResult:
    u_factor: np.ndarray  # shape: (m, r)
    v_factor: np.ndarray  # shape: (r, n)
    reconstructed: np.ndarray  # shape: (m, n)
    original_rank: int
    retained_rank: int
    energy_retained: float
    relative_frobenius_error: float
    original_params: int
    factorized_params: int

    @property
    def param_compression_ratio(self) -> float:
        return float(self.factorized_params / max(self.original_params, 1))


def compress_matrix_svd(
    weight: np.ndarray,
    *,
    rank_ratio: float = 0.75,
    min_energy: float = 0.92,
    activation_scales: Optional[np.ndarray] = None,
    alpha: float = 0.5,
) -> SVDCompressionResult:
    """Perform Truncated SVD or Activation-Aware SVD (ASVD) on a 2D linear projection matrix.

    When `activation_scales` (per-input-channel activation L2 norms) are supplied, columns are scaled
    by `S = diag(s^alpha)` prior to SVD so singular values prioritize high-activation input directions,
    minimizing output error `||W X - W_hat X||_F`, then inversely unscaled on `V^T`.
    """
    w = weight.astype(np.float32)
    if w.ndim != 2:
        raise ValueError(f"SVD requires a 2D matrix, got shape {w.shape}")

    m, n = w.shape
    max_rank = min(m, n)

    if activation_scales is not None:
        s = np.power(np.maximum(np.asarray(activation_scales, dtype=np.float32).reshape(-1), 1e-6), alpha)
        if s.shape[0] != n:
            raise ValueError(f"activation_scales length {s.shape[0]} != weight cols {n}")
        w_scaled = w * s[None, :]
    else:
        s = None
        w_scaled = w

    u, sigma, vt = np.linalg.svd(w_scaled, full_matrices=False)
    total_energy = float(np.sum(sigma**2))
    if total_energy <= 1e-12:
        r = max(1, int(round(max_rank * rank_ratio)))
        return SVDCompressionResult(
            u_factor=np.zeros((m, r), dtype=np.float32),
            v_factor=np.zeros((r, n), dtype=np.float32),
            reconstructed=np.zeros_like(w),
            original_rank=max_rank,
            retained_rank=r,
            energy_retained=1.0,
            relative_frobenius_error=0.0,
            original_params=m * n,
            factorized_params=r * (m + n),
        )

    cum_energy = np.cumsum(sigma**2) / total_energy
    target_r = max(1, int(round(max_rank * rank_ratio)))
    energy_r = int(np.searchsorted(cum_energy, min_energy)) + 1
    # Respect min_energy safeguard while never exceeding full rank
    r = min(max_rank, max(target_r, min(energy_r, int(round(max_rank * min(0.95, rank_ratio + 0.15))))))

    sqrt_s = np.sqrt(sigma[:r]).astype(np.float32)
    u_factor = (u[:, :r] * sqrt_s[None, :]).astype(np.float32)
    v_factor = (sqrt_s[:, None] * vt[:r, :]).astype(np.float32)
    if s is not None:
        v_factor = (v_factor / s[None, :]).astype(np.float32)

    reconstructed = (u_factor @ v_factor).astype(np.float32)
    orig_norm = float(np.linalg.norm(w))
    rel_err = float(np.linalg.norm(w - reconstructed) / max(orig_norm, 1e-8))
    energy_kept = float(cum_energy[r - 1])

    return SVDCompressionResult(
        u_factor=u_factor,
        v_factor=v_factor,
        reconstructed=reconstructed,
        original_rank=max_rank,
        retained_rank=r,
        energy_retained=energy_kept,
        relative_frobenius_error=rel_err,
        original_params=m * n,
        factorized_params=r * (m + n),
    )
