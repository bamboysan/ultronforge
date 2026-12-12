"""Mathematically verified model merging algorithms: Linear, SLERP, Task Arithmetic, TIES, DARE-TIES, DELLA, and MoE Router Init."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MergeTensorDiagnostics:
    """Per-tensor merge telemetry."""

    method: str
    sign_agreement_rate: float = 1.0
    delta_l2_norm: float = 0.0
    sparsity_after_trim: float = 0.0


def merge_linear(
    tensors: list[np.ndarray],
    weights: list[float],
    normalize: bool = True,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """Weighted linear combination of model tensors."""
    if len(tensors) != len(weights):
        raise ValueError("tensors and weights must have identical length.")
    w = np.asarray(weights, dtype=np.float64)
    if normalize:
        total = float(np.sum(w))
        if total <= 0:
            raise ValueError("Sum of merge weights must be > 0.")
        w = w / total

    acc = np.zeros_like(tensors[0], dtype=np.float32)
    for t, coeff in zip(tensors, w):
        acc += t.astype(np.float32) * np.float32(coeff)
    return acc, MergeTensorDiagnostics(method="linear")


def merge_slerp(
    t0: np.ndarray,
    t1: np.ndarray,
    t: float = 0.5,
    dot_threshold: float = 0.9995,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """Spherical Linear Interpolation (SLERP) preserving weight-space geometry and norms."""
    a = t0.astype(np.float32)
    b = t1.astype(np.float32)
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)

    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))
    if norm_a < 1e-8 or norm_b < 1e-8:
        out = (1.0 - t) * a + t * b
        return out.astype(np.float32), MergeTensorDiagnostics(method="slerp")

    a_unit = a_flat / norm_a
    b_unit = b_flat / norm_b
    dot = float(np.clip(np.dot(a_unit, b_unit), -1.0, 1.0))

    if abs(dot) > dot_threshold:
        out = (1.0 - t) * a + t * b
        return out.astype(np.float32), MergeTensorDiagnostics(method="slerp")

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta_t = theta_0 * t
    s0 = np.sin(theta_0 - theta_t) / sin_theta_0
    s1 = np.sin(theta_t) / sin_theta_0

    interp_unit = s0 * a_unit + s1 * b_unit
    target_norm = (1.0 - t) * norm_a + t * norm_b
    out = (interp_unit * target_norm).reshape(a.shape).astype(np.float32)
    delta_norm = float(np.linalg.norm(out - a))
    return out, MergeTensorDiagnostics(method="slerp", delta_l2_norm=delta_norm)


def merge_task_arithmetic(
    base: np.ndarray,
    donors: list[np.ndarray],
    weights: list[float],
    lambda_scale: float = 1.0,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """Task Arithmetic: theta_new = theta_base + lambda * sum(w_i * (theta_i - theta_base))."""
    base_f = base.astype(np.float32)
    delta_sum = np.zeros_like(base_f, dtype=np.float32)
    for donor, w in zip(donors, weights):
        delta_sum += (donor.astype(np.float32) - base_f) * np.float32(w)
    merged_delta = delta_sum * np.float32(lambda_scale)
    out = base_f + merged_delta
    return out, MergeTensorDiagnostics(
        method="task_arithmetic",
        delta_l2_norm=float(np.linalg.norm(merged_delta)),
    )


def _trim_top_k_magnitude(delta: np.ndarray, density: float) -> np.ndarray:
    """Keep only the top `density` fraction of elements by absolute magnitude."""
    if density >= 1.0 or delta.size == 0:
        return delta.copy()
    if density <= 0.0:
        return np.zeros_like(delta)

    flat = delta.reshape(-1)
    k = max(1, int(np.ceil(flat.size * density)))
    if k >= flat.size:
        return delta.copy()

    abs_flat = np.abs(flat)
    thresh = np.partition(abs_flat, flat.size - k)[flat.size - k]
    mask = abs_flat >= thresh
    out = np.where(mask, flat, 0.0).reshape(delta.shape)
    return out.astype(np.float32)


def _elect_and_disjoint_merge(
    deltas: list[np.ndarray],
    weights: list[float],
    normalize: bool = True,
) -> tuple[np.ndarray, float]:
    """TIES Steps 2 & 3: Sign election by weighted sum + disjoint mean over agreeing deltas."""
    weighted_sum = np.zeros_like(deltas[0], dtype=np.float32)
    for d, w in zip(deltas, weights):
        weighted_sum += d * np.float32(w)

    elected_sign = np.sign(weighted_sum)
    agree_num = np.zeros_like(deltas[0], dtype=np.float32)
    agree_weight_sum = np.zeros_like(deltas[0], dtype=np.float32)
    active_count = np.zeros_like(deltas[0], dtype=np.float32)
    agree_count = np.zeros_like(deltas[0], dtype=np.float32)

    for d, w in zip(deltas, weights):
        nz = d != 0
        agree = nz & (np.sign(d) == elected_sign)
        agree_num += np.where(agree, d * np.float32(w), 0.0)
        agree_weight_sum += np.where(agree, np.float32(w), 0.0)
        active_count += nz.astype(np.float32)
        agree_count += agree.astype(np.float32)

    if normalize:
        merged = np.where(agree_weight_sum > 0, agree_num / np.maximum(agree_weight_sum, 1e-8), 0.0)
    else:
        merged = agree_num

    total_active = float(np.sum(active_count))
    agreement_rate = float(np.sum(agree_count) / total_active) if total_active > 0 else 1.0
    return merged.astype(np.float32), agreement_rate


def merge_ties(
    base: np.ndarray,
    donors: list[np.ndarray],
    weights: list[float],
    densities: list[float],
    lambda_scale: float = 1.0,
    normalize: bool = True,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """TIES-Merging: Trim low-magnitude deltas -> Elect majority sign -> Disjoint Merge."""
    base_f = base.astype(np.float32)
    trimmed: list[np.ndarray] = []
    for donor, dens in zip(donors, densities):
        delta = donor.astype(np.float32) - base_f
        trimmed.append(_trim_top_k_magnitude(delta, dens))

    merged_delta, agreement = _elect_and_disjoint_merge(trimmed, weights, normalize=normalize)
    merged_delta *= np.float32(lambda_scale)
    sparsity = float(np.mean(merged_delta == 0))
    return (base_f + merged_delta).astype(np.float32), MergeTensorDiagnostics(
        method="ties",
        sign_agreement_rate=agreement,
        delta_l2_norm=float(np.linalg.norm(merged_delta)),
        sparsity_after_trim=sparsity,
    )


def merge_dare_ties(
    base: np.ndarray,
    donors: list[np.ndarray],
    weights: list[float],
    drop_rate: float = 0.25,
    density: float = 0.6,
    lambda_scale: float = 1.0,
    normalize: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """DARE-TIES: Drop And REscale task vectors randomly, then apply TIES conflict resolution."""
    base_f = base.astype(np.float32)
    rng = np.random.default_rng(seed)
    p = float(np.clip(drop_rate, 0.0, 0.95))
    keep_prob = 1.0 - p

    processed: list[np.ndarray] = []
    for donor in donors:
        delta = donor.astype(np.float32) - base_f
        if p > 0.0:
            mask = rng.random(delta.shape) < keep_prob
            delta = np.where(mask, delta / np.float32(keep_prob), 0.0).astype(np.float32)
        if density < 1.0:
            delta = _trim_top_k_magnitude(delta, density)
        processed.append(delta)

    merged_delta, agreement = _elect_and_disjoint_merge(processed, weights, normalize=normalize)
    merged_delta *= np.float32(lambda_scale)
    return (base_f + merged_delta).astype(np.float32), MergeTensorDiagnostics(
        method="dare_ties",
        sign_agreement_rate=agreement,
        delta_l2_norm=float(np.linalg.norm(merged_delta)),
        sparsity_after_trim=float(np.mean(merged_delta == 0)),
    )


def merge_della(
    base: np.ndarray,
    donors: list[np.ndarray],
    weights: list[float],
    drop_rate: float = 0.25,
    epsilon: float = 0.15,
    lambda_scale: float = 1.0,
    normalize: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, MergeTensorDiagnostics]:
    """DELLA-Merging (MAGPRUNE): Magnitude-adaptive dropout + unbiased rescaling + sign election.

    Larger task deltas receive lower drop probabilities `p - eps` while noisy low-magnitude
    deltas receive higher drop probabilities `p + eps`, outperforming uniform DARE on multi-task fusion.
    """
    base_f = base.astype(np.float32)
    rng = np.random.default_rng(seed)
    p_base = float(np.clip(drop_rate, 0.05, 0.9))
    eps = float(min(epsilon, p_base - 0.01, 0.98 - p_base)) if p_base > 0.02 else 0.0

    processed: list[np.ndarray] = []
    for donor in donors:
        delta = donor.astype(np.float32) - base_f
        flat = delta.reshape(-1)
        n = flat.size
        if n > 1 and p_base > 0.0:
            # Rank elements by ascending magnitude: rank 0 = smallest -> highest drop prob (p + eps)
            # rank n-1 = largest -> lowest drop prob (p - eps)
            order = np.argsort(np.abs(flat), kind="mergesort")
            ranks = np.empty(n, dtype=np.float32)
            ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
            # drop_prob = (p + eps) - 2*eps*rank
            p_elem = np.clip((p_base + eps) - (2.0 * eps * ranks), 0.01, 0.98)
            keep_prob = 1.0 - p_elem
            mask = rng.random(n) < keep_prob
            rescaled = np.where(mask, flat / keep_prob, 0.0).reshape(delta.shape)
            processed.append(rescaled.astype(np.float32))
        else:
            processed.append(delta)

    merged_delta, agreement = _elect_and_disjoint_merge(processed, weights, normalize=normalize)
    merged_delta *= np.float32(lambda_scale)
    return (base_f + merged_delta).astype(np.float32), MergeTensorDiagnostics(
        method="della",
        sign_agreement_rate=agreement,
        delta_l2_norm=float(np.linalg.norm(merged_delta)),
        sparsity_after_trim=float(np.mean(merged_delta == 0)),
    )


def build_moe_router_weights(
    num_experts: int,
    hidden_size: int,
    centroid_vectors: Optional[list[np.ndarray]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Initialize MoE gating router weights via semantic domain centroids or orthogonal init."""
    if centroid_vectors is not None and len(centroid_vectors) == num_experts:
        rows = []
        for vec in centroid_vectors:
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(v))
            rows.append(v / max(norm, 1e-8))
        return np.stack(rows, axis=0).astype(np.float32)

    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(num_experts, hidden_size)).astype(np.float32)
    # Orthogonalize rows via QR so initial experts get balanced, non-collapsing routing
    q, _ = np.linalg.qr(mat.T)
    router = q[:, :num_experts].T.astype(np.float32)
    return router * np.float32(0.05)
