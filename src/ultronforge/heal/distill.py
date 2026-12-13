"""Self-Healing QLoRA & Multi-Teacher Offline Top-K Logit Distillation (Low-VRAM Streaming)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ultronforge.core.backend import safe_log_softmax, safe_softmax


@dataclass
class TopKLogitCache:
    """Compact offline teacher probability cache: stores Top-K token IDs & log-probs per sequence position.

    Allows distilling from 2-10 huge specialist teachers sequentially on a single workstation or cloud GPU
    without ever keeping two teacher models in VRAM simultaneously!
    """

    teacher_id: str
    token_ids: np.ndarray  # int32, shape: (num_positions, k)
    log_probs: np.ndarray  # float16/float32, shape: (num_positions, k)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            teacher_id=np.array(self.teacher_id),
            token_ids=self.token_ids.astype(np.int32),
            log_probs=self.log_probs.astype(np.float16),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TopKLogitCache":
        data = np.load(path, allow_pickle=False)
        return cls(
            teacher_id=str(data["teacher_id"].item()),
            token_ids=data["token_ids"].astype(np.int32),
            log_probs=data["log_probs"].astype(np.float32),
        )

    @classmethod
    def from_dense_logits(
        cls,
        teacher_id: str,
        logits: np.ndarray,
        top_k: int = 64,
        temperature: float = 2.0,
    ) -> "TopKLogitCache":
        """Extract Top-K sparse log-probabilities from dense `(N, vocab)` logits."""
        n, vocab = logits.shape
        k = min(top_k, vocab)
        log_p = safe_log_softmax(logits, axis=-1, temperature=temperature)
        idx = np.argpartition(log_p, vocab - k, axis=-1)[:, vocab - k :]
        rows = np.arange(n)[:, None]
        vals = log_p[rows, idx]
        # Sort descending within top-k for clean inspection & deterministic fusion
        order = np.argsort(-vals, axis=-1)
        sorted_idx = idx[rows, order]
        sorted_vals = vals[rows, order]
        return cls(
            teacher_id=teacher_id,
            token_ids=sorted_idx.astype(np.int32),
            log_probs=sorted_vals.astype(np.float32),
        )


def fuse_teacher_topk_distributions(
    caches: list[TopKLogitCache],
    teacher_weights: list[float],
    *,
    confidence_weighted: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Fuse multiple teachers' sparse Top-K distributions per token position.

    When `confidence_weighted=True`, computes inverse-entropy dynamic gating per position so
    the sharpest specialist teacher (e.g., Coding teacher on code tokens, Math teacher on equations)
    automatically dominates the fused target distribution at that exact token!

    Returns:
      - fused_ids_per_pos: list of unique candidate token IDs per position
      - fused_probs_per_pos: list of normalized target probabilities per position
      - effective_teacher_weights: shape (num_positions, num_teachers)
    """
    if not caches:
        raise ValueError("At least one TopKLogitCache is required.")
    num_pos = caches[0].token_ids.shape[0]
    num_teachers = len(caches)
    base_w = np.asarray(teacher_weights, dtype=np.float64)
    base_w = base_w / max(float(np.sum(base_w)), 1e-8)

    # Compute per-position Shannon entropy H_m(t) = -sum p * log(p) for each teacher
    entropies = np.zeros((num_pos, num_teachers), dtype=np.float64)
    for t_idx, cache in enumerate(caches):
        lp = cache.log_probs.astype(np.float64)
        p = np.exp(lp)
        p = p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-12)
        entropies[:, t_idx] = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=-1)

    if confidence_weighted:
        # Sharp (low-entropy) teachers get higher dynamic trust weight
        inv_sharpness = np.exp(-entropies) * base_w[None, :]
        eff_w = inv_sharpness / np.maximum(np.sum(inv_sharpness, axis=-1, keepdims=True), 1e-12)
    else:
        eff_w = np.broadcast_to(base_w[None, :], (num_pos, num_teachers)).copy()

    fused_ids: list[np.ndarray] = []
    fused_probs: list[np.ndarray] = []
    for pos in range(num_pos):
        prob_map: dict[int, float] = {}
        for t_idx, cache in enumerate(caches):
            w_t = float(eff_w[pos, t_idx])
            ids = cache.token_ids[pos]
            probs = np.exp(cache.log_probs[pos].astype(np.float64))
            probs = probs / max(float(np.sum(probs)), 1e-12)
            for tok_id, pr in zip(ids, probs):
                tid = int(tok_id)
                prob_map[tid] = prob_map.get(tid, 0.0) + w_t * float(pr)

        sorted_items = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
        tok_arr = np.array([k for k, _ in sorted_items], dtype=np.int32)
        pr_arr = np.array([v for _, v in sorted_items], dtype=np.float32)
        pr_arr = pr_arr / max(float(np.sum(pr_arr)), 1e-12)
        fused_ids.append(tok_arr)
        fused_probs.append(pr_arr)

    return fused_ids, fused_probs, eff_w.astype(np.float32)


def compute_distillation_loss(
    student_logits: np.ndarray,
    fused_ids_per_pos: list[np.ndarray],
    fused_probs_per_pos: list[np.ndarray],
    ground_truth_ids: np.ndarray,
    *,
    loss_type: Literal["forward_kl", "reverse_kl", "jsd"] = "jsd",
    temperature: float = 2.0,
    alpha: float = 0.7,
) -> dict[str, float]:
    """Compute exact multi-teacher KD loss (Forward-KL / Reverse-KL / JSD) + Ground-Truth CE."""
    n = student_logits.shape[0]
    s_log_probs_t = safe_log_softmax(student_logits, axis=-1, temperature=temperature)
    s_probs_t = safe_softmax(student_logits, axis=-1, temperature=temperature)
    s_log_probs_1 = safe_log_softmax(student_logits, axis=-1, temperature=1.0)

    kd_losses: list[float] = []
    ce_losses: list[float] = []

    for i in range(n):
        ids = fused_ids_per_pos[i]
        p_t = np.maximum(fused_probs_per_pos[i].astype(np.float64), 1e-12)
        q_s = np.maximum(s_probs_t[i, ids].astype(np.float64), 1e-12)
        q_s = q_s / max(float(np.sum(q_s)), 1e-12)

        if loss_type == "forward_kl":
            div = float(np.sum(p_t * (np.log(p_t) - np.log(q_s))))
        elif loss_type == "reverse_kl":
            # Mode-seeking Reverse-KL prevents small students from smearing probability mass (MiniLLM)
            div = float(np.sum(q_s * (np.log(q_s) - np.log(p_t))))
        else:  # Generalized Jensen-Shannon Divergence (bounded, symmetric, stable!)
            m = 0.5 * (p_t + q_s)
            div = float(
                0.5 * np.sum(p_t * (np.log(p_t) - np.log(m)))
                + 0.5 * np.sum(q_s * (np.log(q_s) - np.log(m)))
            )

        kd_losses.append(div * (temperature**2))
        gt = int(ground_truth_ids[i])
        ce_losses.append(float(-s_log_probs_1[i, gt]))

    kd_mean = float(np.mean(kd_losses))
    ce_mean = float(np.mean(ce_losses))
    total = alpha * kd_mean + (1.0 - alpha) * ce_mean
    return {
        "total_loss": round(total, 6),
        "kd_loss": round(kd_mean, 6),
        "ce_loss": round(ce_mean, 6),
        "loss_type": loss_type,
    }
