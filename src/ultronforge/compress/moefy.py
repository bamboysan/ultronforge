"""Architectural MoE Transforms: Dense->Sparse MoE (MoEfication) & MoE Expert Similarity Compression."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ultronforge.core.backend import cast_output_dtype
from ultronforge.core.streaming import (
    CheckpointStats,
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
)

MLP_KEY_RE = re.compile(r"^(.*\.layers\.)(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")


@dataclass
class MoEfiedFFNLayer:
    expert_gates: list[np.ndarray]  # each: (expert_inter, hidden)
    expert_ups: list[np.ndarray]  # each: (expert_inter, hidden)
    expert_downs: list[np.ndarray]  # each: (hidden, expert_inter)
    router_weight: np.ndarray  # (num_experts, hidden)
    expert_sizes: list[int]


def _balanced_cosine_cluster(vectors: np.ndarray, num_clusters: int, *, iters: int = 8, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Partition N neuron vectors into `num_clusters` balanced groups via spherical K-means."""
    n, dim = vectors.shape
    k = min(num_clusters, n)
    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    unit = (vectors / norms).astype(np.float32)

    rng = np.random.default_rng(seed)
    # Deterministic K-means++ style spread initialization
    cent_idx = [int(rng.integers(0, n))]
    for _ in range(1, k):
        sims = unit @ unit[cent_idx].T
        max_sim = np.max(sims, axis=1)
        next_i = int(np.argmin(max_sim))
        cent_idx.append(next_i)
    centroids = unit[cent_idx].copy()

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = unit @ centroids.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                mean_v = np.mean(unit[mask], axis=0)
                centroids[c] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)

    # Re-balance into equal-sized slices so all experts share identical matrix shapes (required by standard MoE runtimes!)
    target_sz = n // k
    sims = unit @ centroids.T
    assigned = np.full(n, -1, dtype=np.int32)
    counts = np.zeros(k, dtype=np.int32)
    # Greedily assign highest-affinity neurons first while enforcing exact uniform expert width
    flat_order = np.argsort(-sims, axis=None)
    for flat_i in flat_order:
        neuron_i = int(flat_i // k)
        cluster_c = int(flat_i % k)
        if assigned[neuron_i] == -1 and counts[cluster_c] < target_sz:
            assigned[neuron_i] = cluster_c
            counts[cluster_c] += 1
    # Assign any remainder neurons to last experts
    for i in range(n):
        if assigned[i] == -1:
            c = int(np.argmin(counts))
            assigned[i] = c
            counts[c] += 1

    # Recompute exact normalized expert centroids for gating router
    for c in range(k):
        mask = assigned == c
        if np.any(mask):
            mean_v = np.mean(unit[mask], axis=0)
            centroids[c] = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)
    return assigned, centroids.astype(np.float32)


def moefy_ffn_weights(
    gate_proj: np.ndarray,
    up_proj: np.ndarray,
    down_proj: np.ndarray,
    *,
    num_experts: int = 8,
    seed: int = 42,
) -> MoEfiedFFNLayer:
    """Convert a single Dense SwiGLU FFN block into `num_experts` equal-width Sparse MoE experts.

    Mathematical guarantee: Because every intermediate neuron is assigned to exactly one expert
    without overlap, summing all experts with unit gating exactly reproduces the original Dense FFN!
    """
    g = np.asarray(gate_proj, dtype=np.float32)
    u = np.asarray(up_proj, dtype=np.float32)
    d = np.asarray(down_proj, dtype=np.float32)
    inter_size, hidden_size = g.shape
    if inter_size % num_experts != 0:
        # Pick largest divisor <= num_experts so tensor shapes remain uniform across experts
        valid_divisors = [e for e in range(num_experts, 1, -1) if inter_size % e == 0]
        num_experts = valid_divisors[0] if valid_divisors else 2

    # Cluster neurons using combined gate + up input-space direction
    combined = 0.5 * (g + u)
    labels, centroids = _balanced_cosine_cluster(combined, num_experts, seed=seed)

    e_gates, e_ups, e_downs, e_sizes = [], [], [], []
    for e in range(num_experts):
        idx = np.where(labels == e)[0]
        e_gates.append(g[idx, :].copy())
        e_ups.append(u[idx, :].copy())
        e_downs.append(d[:, idx].copy())
        e_sizes.append(int(idx.size))

    return MoEfiedFFNLayer(
        expert_gates=e_gates,
        expert_ups=e_ups,
        expert_downs=e_downs,
        router_weight=(centroids * np.float32(0.1)).astype(np.float32),
        expert_sizes=e_sizes,
    )


def moefy_checkpoint_streaming(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    num_experts: int = 8,
    active_experts: int = 2,
    dtype: str = "float16",
    seed: int = 42,
) -> dict[str, Any]:
    """Stream a Dense safetensors checkpoint into a Qwen2Moe/Mixtral-compatible Sparse MoE checkpoint."""
    ckpt = SafetensorsCheckpoint(input_dir)
    cfg = ckpt.load_config()
    writer = ShardedSafetensorsWriter(Path(output_dir))

    layer_mlps: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for key, arr in ckpt.iter_tensors():
        m = MLP_KEY_RE.match(key)
        if m is not None:
            pref, l_idx, proj = m.group(1), int(m.group(2)), m.group(3)
            layer_mlps.setdefault((pref, l_idx), {})[proj] = arr
        else:
            writer.add_tensor(key, cast_output_dtype(arr.astype(np.float32), dtype))

    actual_experts = num_experts
    moe_inter_size = 0
    for (pref, l_idx), projs in sorted(layer_mlps.items(), key=lambda x: x[0][1]):
        res = moefy_ffn_weights(
            projs["gate_proj"],
            projs["up_proj"],
            projs["down_proj"],
            num_experts=num_experts,
            seed=seed + l_idx,
        )
        actual_experts = len(res.expert_gates)
        moe_inter_size = res.expert_sizes[0]
        for e_idx in range(actual_experts):
            writer.add_tensor(
                f"{pref}{l_idx}.mlp.experts.{e_idx}.gate_proj.weight",
                cast_output_dtype(res.expert_gates[e_idx], dtype),
            )
            writer.add_tensor(
                f"{pref}{l_idx}.mlp.experts.{e_idx}.up_proj.weight",
                cast_output_dtype(res.expert_ups[e_idx], dtype),
            )
            writer.add_tensor(
                f"{pref}{l_idx}.mlp.experts.{e_idx}.down_proj.weight",
                cast_output_dtype(res.expert_downs[e_idx], dtype),
            )
        writer.add_tensor(
            f"{pref}{l_idx}.mlp.gate.weight",
            cast_output_dtype(res.router_weight, dtype),
        )

    cfg["num_experts"] = actual_experts
    cfg["num_local_experts"] = actual_experts
    cfg["num_experts_per_tok"] = min(active_experts, actual_experts)
    cfg["moe_intermediate_size"] = moe_inter_size
    cfg["ultron_moefied"] = True
    stats: CheckpointStats = writer.finalize(config=cfg, copy_auxiliary_from=ckpt.dir)
    return {
        "output_dir": str(output_dir),
        "num_experts": actual_experts,
        "num_experts_per_tok": cfg["num_experts_per_tok"],
        "moe_intermediate_size": moe_inter_size,
        "total_params": stats.total_params,
        "warning": "MoEfication partitions dense FFNs into sparse experts; run Parity Recovery distillation to restore full top-k routing accuracy.",
    }


def merge_redundant_moe_experts(
    experts: list[np.ndarray],
    *,
    target_num_experts: int,
    routing_frequencies: Optional[list[float]] = None,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Greedily merge the most cosine-similar expert pairs in an existing Sparse MoE layer."""
    current = [np.asarray(e, dtype=np.float32).copy() for e in experts]
    freqs = list(routing_frequencies) if routing_frequencies else [1.0] * len(current)
    merges: list[tuple[int, int]] = []

    while len(current) > max(1, target_num_experts):
        n = len(current)
        flats = [e.reshape(-1) for e in current]
        norms = [max(float(np.linalg.norm(f)), 1e-8) for f in flats]
        best_sim = -2.0
        best_pair = (0, 1)
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(flats[i], flats[j]) / (norms[i] * norms[j]))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        i, j = best_pair
        wi, wj = freqs[i], freqs[j]
        merged = (current[i] * wi + current[j] * wj) / max(wi + wj, 1e-8)
        current[i] = merged.astype(np.float32)
        freqs[i] = wi + wj
        current.pop(j)
        freqs.pop(j)
        merges.append((i, j))

    return current, merges
