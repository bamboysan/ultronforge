"""Layer/Tensor Sensitivity Profiler, Mixed-Precision Planner, and Token-Level KL Parity Quality Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ultronforge.core.backend import safe_softmax


@dataclass
class ParityMetrics:
    kl_forward: float
    kl_reverse: float
    jsd: float
    top1_agreement: float
    top5_overlap: float
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kl_forward": round(self.kl_forward, 6),
            "kl_reverse": round(self.kl_reverse, 6),
            "jsd": round(self.jsd, 6),
            "top1_agreement": round(self.top1_agreement, 4),
            "top5_overlap": round(self.top5_overlap, 4),
            "passed": self.passed,
            "reason": self.reason,
        }


def compute_logit_parity_metrics(
    orig_logits: np.ndarray,
    comp_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    max_kl: float = 0.03,
    min_top1_agreement: float = 0.92,
) -> ParityMetrics:
    """Measure exact token-level distribution fidelity between original and compressed models."""
    a = np.asarray(orig_logits, dtype=np.float32)
    b = np.asarray(comp_logits, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Logit shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]

    p = np.maximum(safe_softmax(a, axis=-1, temperature=temperature).astype(np.float64), 1e-12)
    q = np.maximum(safe_softmax(b, axis=-1, temperature=temperature).astype(np.float64), 1e-12)
    m = 0.5 * (p + q)

    kl_fwd = float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=-1)))
    kl_rev = float(np.mean(np.sum(q * (np.log(q) - np.log(p)), axis=-1)))
    jsd = float(
        0.5 * np.mean(np.sum(p * (np.log(p) - np.log(m)), axis=-1))
        + 0.5 * np.mean(np.sum(q * (np.log(q) - np.log(m)), axis=-1))
    )

    top1_agree = float(np.mean(np.argmax(a, axis=-1) == np.argmax(b, axis=-1)))
    k = min(5, a.shape[-1])
    top5_a = np.argpartition(a, a.shape[-1] - k, axis=-1)[:, -k:]
    top5_b = np.argpartition(b, b.shape[-1] - k, axis=-1)[:, -k:]
    overlaps = [len(set(ra.tolist()) & set(rb.tolist())) / float(k) for ra, rb in zip(top5_a, top5_b)]
    top5_ov = float(np.mean(overlaps))

    passed = (kl_fwd <= max_kl) and (top1_agree >= min_top1_agreement)
    if passed:
        reason = "Parity gate PASSED: compressed output distribution matches original within tolerance."
    else:
        fails = []
        if kl_fwd > max_kl:
            fails.append(f"KL-divergence {kl_fwd:.5f} > limit {max_kl}")
        if top1_agree < min_top1_agreement:
            fails.append(f"Top-1 agreement {top1_agree:.3f} < limit {min_top1_agreement}")
        reason = "Parity gate TRIGGERED ROLLBACK: " + "; ".join(fails)

    return ParityMetrics(
        kl_forward=kl_fwd,
        kl_reverse=kl_rev,
        jsd=jsd,
        top1_agreement=top1_agree,
        top5_overlap=top5_ov,
        passed=passed,
        reason=reason,
    )


def compute_tensor_sensitivity(
    weight: np.ndarray,
    activation_norms: Optional[np.ndarray] = None,
) -> float:
    """Score quantization sensitivity via excess kurtosis + dynamic range + activation Fisher proxy."""
    w = np.asarray(weight, dtype=np.float32).reshape(-1)
    if w.size < 4:
        return 0.0
    std = float(np.std(w))
    if std < 1e-8:
        return 0.0
    z = (w - float(np.mean(w))) / std
    kurtosis = float(np.mean(z**4))  # Gaussian ~ 3.0; heavy outlier tensors >> 10.0
    dyn_range = float(np.max(np.abs(w)) / max(std, 1e-8))
    score = np.log1p(max(0.0, kurtosis - 3.0)) + 0.35 * dyn_range
    if activation_norms is not None:
        act = np.asarray(activation_norms, dtype=np.float32).reshape(-1)
        act_ratio = float(np.max(act) / max(float(np.median(act)), 1e-6))
        score *= 1.0 + 0.15 * np.log1p(act_ratio)
    return round(float(score), 4)


@dataclass
class MixedPrecisionPlan:
    base_quant: str
    protected_quant: str
    ultra_protected_quant: str
    tensor_assignments: dict[str, str] = field(default_factory=dict)
    protected_count: int = 0
    total_tensors: int = 0

    def to_llama_quantize_flags(self) -> list[str]:
        """Generate clean `--output-tensor-type`, `--token-embedding-type`, and `--tensor-type` flags."""
        flags = [
            f"--output-tensor-type {self.protected_quant}",
            f"--token-embedding-type {self.protected_quant}",
        ]
        # Add targeted GGUF regex overrides for attention value/output & MoE gates
        if self.base_quant.upper() not in ("Q8_0", "Q6_K", "F16", "BF16"):
            flags.append(f'--tensor-type "attn_v\\.weight={self.protected_quant}"')
            flags.append(f'--tensor-type "ffn_gate_inp\\.weight={self.ultra_protected_quant}"')
        return flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_quant": self.base_quant,
            "protected_quant": self.protected_quant,
            "ultra_protected_quant": self.ultra_protected_quant,
            "protected_count": self.protected_count,
            "total_tensors": self.total_tensors,
            "llama_quantize_flags": self.to_llama_quantize_flags(),
        }


def build_mixed_precision_plan(
    sensitivity_map: dict[str, float],
    *,
    base_quant: str = "IQ4_XS",
    protected_quant: str = "Q6_K",
    ultra_protected_quant: str = "Q8_0",
    top_sensitive_fraction: float = 0.12,
) -> MixedPrecisionPlan:
    """Assign higher precision to structurally critical and outlier-sensitive tensors."""
    if not sensitivity_map:
        return MixedPrecisionPlan(base_quant=base_quant, protected_quant=protected_quant, ultra_protected_quant=ultra_protected_quant)

    ranked = sorted(sensitivity_map.items(), key=lambda kv: kv[1], reverse=True)
    top_k = max(1, int(round(len(ranked) * top_sensitive_fraction)))
    top_keys = {k for k, _ in ranked[:top_k]}

    assignments: dict[str, str] = {}
    protected_count = 0
    for key in sensitivity_map:
        low = key.lower()
        if any(tok in low for tok in ("embed_tokens", "lm_head", "mtp", ".gate.weight", "router")):
            assignments[key] = ultra_protected_quant
            protected_count += 1
        elif key in top_keys or ".layers.0." in low:
            assignments[key] = protected_quant
            protected_count += 1
        else:
            assignments[key] = base_quant

    return MixedPrecisionPlan(
        base_quant=base_quant,
        protected_quant=protected_quant,
        ultra_protected_quant=ultra_protected_quant,
        tensor_assignments=assignments,
        protected_count=protected_count,
        total_tensors=len(sensitivity_map),
    )
