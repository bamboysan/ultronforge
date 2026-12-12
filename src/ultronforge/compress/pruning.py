"""Surgical Pruning: ShortGPT Block Influence depth pruning, Wanda, Magnitude, and 2:4 Semi-Structured sparsity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ultronforge.core.backend import cast_output_dtype
from ultronforge.core.streaming import (
    CheckpointStats,
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
)

LAYER_RE = re.compile(r"^(.*\.layers\.)(\d+)(\..*)$")


@dataclass
class LayerImportance:
    layer_idx: int
    block_influence: float
    selected_for_drop: bool = False


def compute_block_influence(x_in: np.ndarray, x_out: np.ndarray) -> float:
    """ShortGPT Block Influence metric: BI_l = 1 - E[cos_sim(X_l, X_{l+1})].

    Lower BI means the layer barely changes hidden representations (redundant -> safe to prune).
    """
    a = x_in.astype(np.float32).reshape(-1, x_in.shape[-1])
    b = x_out.astype(np.float32).reshape(-1, x_out.shape[-1])
    dot = np.sum(a * b, axis=-1)
    denom = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
    cos_sim = np.clip(dot / denom, -1.0, 1.0)
    return float(1.0 - np.mean(cos_sim))


def estimate_layer_importance_from_weights(ckpt: SafetensorsCheckpoint) -> list[LayerImportance]:
    """Zero-calibration out-of-core proxy for layer importance using Frobenius & spectral energy."""
    num_layers = ckpt.infer_num_layers()
    if num_layers == 0:
        return []

    layer_energies = np.zeros(num_layers, dtype=np.float64)
    layer_counts = np.zeros(num_layers, dtype=np.int64)

    for key in ckpt.keys():
        m = LAYER_RE.match(key)
        if m is None:
            continue
        l_idx = int(m.group(2))
        if l_idx >= num_layers or "norm" in key:
            continue
        w = ckpt.get_tensor(key).astype(np.float32)
        rms = float(np.sqrt(np.mean(w * w)))
        layer_energies[l_idx] += rms
        layer_counts[l_idx] += 1

    mean_energies = layer_energies / np.maximum(layer_counts, 1)
    max_e = float(np.max(mean_energies)) if np.max(mean_energies) > 0 else 1.0
    normalized = mean_energies / max_e
    return [LayerImportance(layer_idx=i, block_influence=float(normalized[i])) for i in range(num_layers)]


def select_layers_to_drop(
    importances: list[LayerImportance],
    *,
    drop_layers: int = 0,
    drop_ratio: float = 0.0,
    protect_first_n: int = 2,
    protect_last_n: int = 2,
    explicit_drop_indices: Optional[list[int]] = None,
) -> list[int]:
    """Choose the lowest-importance transformer layers to drop while respecting protected edges."""
    n = len(importances)
    if n == 0:
        return []
    if explicit_drop_indices:
        valid = sorted({i for i in explicit_drop_indices if 0 <= i < n})
        return valid

    target = drop_layers if drop_layers > 0 else int(round(n * drop_ratio))
    if target <= 0:
        return []

    eligible = [
        imp for imp in importances if protect_first_n <= imp.layer_idx < (n - protect_last_n)
    ]
    eligible.sort(key=lambda imp: imp.block_influence)
    chosen = sorted(imp.layer_idx for imp in eligible[:target])
    return chosen


def prune_layers_streaming(
    input_dir: str | Path,
    output_dir: str | Path,
    drop_indices: list[int],
    dtype: str = "float16",
    max_shard_size_bytes: int = int(4.0 * 1024**3),
) -> CheckpointStats:
    """Drop specified transformer layers out-of-core and cleanly re-index remaining layers."""
    ckpt = SafetensorsCheckpoint(input_dir)
    drop_set = set(drop_indices)
    num_layers = ckpt.infer_num_layers()
    kept_layers = [i for i in range(num_layers) if i not in drop_set]
    remap = {old_i: new_i for new_i, old_i in enumerate(kept_layers)}

    writer = ShardedSafetensorsWriter(Path(output_dir), max_shard_size_bytes=max_shard_size_bytes)
    for key, arr in ckpt.iter_tensors():
        m = LAYER_RE.match(key)
        if m is not None:
            old_idx = int(m.group(2))
            if old_idx in drop_set:
                continue
            new_key = f"{m.group(1)}{remap[old_idx]}{m.group(3)}"
            writer.add_tensor(new_key, cast_output_dtype(arr.astype(np.float32), dtype))
        else:
            writer.add_tensor(key, cast_output_dtype(arr.astype(np.float32), dtype))

    cfg = ckpt.load_config()
    cfg["num_hidden_layers"] = len(kept_layers)
    cfg["ultron_pruned_layers"] = sorted(drop_set)
    return writer.finalize(config=cfg, copy_auxiliary_from=ckpt.dir)


def prune_magnitude(weight: np.ndarray, sparsity: float) -> tuple[np.ndarray, float]:
    """Classic unstructured magnitude pruning."""
    w = weight.astype(np.float32)
    if sparsity <= 0.0 or w.size == 0:
        return w.copy(), 0.0
    flat_abs = np.abs(w).reshape(-1)
    k = int(np.floor(flat_abs.size * sparsity))
    if k <= 0:
        return w.copy(), 0.0
    thresh = np.partition(flat_abs, min(k, flat_abs.size - 1))[min(k, flat_abs.size - 1)]
    pruned = np.where(np.abs(w) > thresh, w, 0.0).astype(np.float32)
    return pruned, float(np.mean(pruned == 0.0))


def prune_wanda(
    weight: np.ndarray,
    activation_norms: Optional[np.ndarray],
    sparsity: float,
) -> tuple[np.ndarray, float]:
    """Wanda (Weights AND Activations, Sun et al. ICLR 2024): per-output-row pruning by |W_ij| * ||X_j||_2."""
    w = weight.astype(np.float32)
    if sparsity <= 0.0 or w.ndim != 2:
        return prune_magnitude(w, sparsity)

    rows, cols = w.shape
    if activation_norms is None:
        # Zero-calibration column RMS fallback preserves cross-channel relative scaling
        col_scale = np.sqrt(np.mean(w * w, axis=0) + 1e-8)
    else:
        col_scale = np.asarray(activation_norms, dtype=np.float32).reshape(-1)
        if col_scale.shape[0] != cols:
            raise ValueError(f"activation_norms length {col_scale.shape[0]} != weight cols {cols}")

    metric = np.abs(w) * col_scale[None, :]
    n_prune = int(np.floor(cols * sparsity))
    if n_prune <= 0:
        return w.copy(), 0.0

    # Per-row threshold via partition
    part = np.partition(metric, n_prune - 1, axis=1)
    row_thresh = part[:, n_prune - 1 : n_prune]
    mask = metric > row_thresh
    pruned = np.where(mask, w, 0.0).astype(np.float32)
    return pruned, float(np.mean(pruned == 0.0))


def prune_semi_structured_2_4(
    weight: np.ndarray,
    activation_norms: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """NVIDIA Ada/L4 Tensor Core 2:4 semi-structured sparsity (2 non-zeros per contiguous block of 4)."""
    w = weight.astype(np.float32)
    if w.ndim != 2 or w.shape[1] < 4:
        return w.copy(), 0.0

    rows, cols = w.shape
    usable_cols = (cols // 4) * 4
    metric = np.abs(w[:, :usable_cols])
    if activation_norms is not None and len(activation_norms) >= usable_cols:
        metric = metric * np.asarray(activation_norms[:usable_cols], dtype=np.float32)[None, :]

    blocks = metric.reshape(rows, usable_cols // 4, 4)
    # Find indices of the 2 smallest elements in each 4-block
    order = np.argsort(blocks, axis=-1)
    keep_mask = np.ones_like(blocks, dtype=bool)
    row_idx = np.arange(rows)[:, None, None]
    blk_idx = np.arange(usable_cols // 4)[None, :, None]
    keep_mask[row_idx, blk_idx, order[:, :, :2]] = False

    out = w.copy()
    out[:, :usable_cols] = np.where(keep_mask.reshape(rows, usable_cols), w[:, :usable_cols], 0.0)
    return out.astype(np.float32), float(np.mean(out == 0.0))
