"""Multi-Token Prediction (MTP): Native MTP Preservation & External Lossless Speculative Draft Head Builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ultronforge.core.backend import cast_output_dtype
from ultronforge.core.streaming import ShardedSafetensorsWriter


def detect_mtp_tensors(tensor_keys: list[str]) -> list[str]:
    """Identify native Multi-Token Prediction (MTP) tensors (e.g. DeepSeek-V3 / modern MTP releases)."""
    return [k for k in tensor_keys if any(tag in k.lower() for tag in (".mtp.", "mtp_", "nextn_predict"))]


def build_speculative_mtp_draft_adapter(
    output_dir: str | Path,
    *,
    base_model_id: str,
    hidden_size: int,
    num_heads: int = 2,
    bottleneck_ratio: float = 0.25,
    dtype: str = "float16",
    seed: int = 42,
) -> dict[str, Any]:
    """Build a standalone Medusa/EAGLE-style Speculative MTP Draft Adapter without mutating base weights.

    Each draft head predicts hidden representations for `t + k` (`k = 1..num_heads`) via a residual
    bottleneck projection that shares the base model's frozen `lm_head`. Because base model weights
    remain 100% untouched, speculative verification guarantees mathematically lossless outputs!
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bottleneck = max(16, int(round(hidden_size * bottleneck_ratio)))

    writer = ShardedSafetensorsWriter(out)
    for h_idx in range(num_heads):
        # Zero-initialized up-projection -> starts as exact identity residual mapping h_{t+k} = h_t + MLP(h_t)
        w_down = rng.normal(0.0, 0.02, size=(bottleneck, hidden_size)).astype(np.float32)
        w_up = np.zeros((hidden_size, bottleneck), dtype=np.float32)
        norm_w = np.ones((hidden_size,), dtype=np.float32)
        writer.add_tensor(f"mtp_draft.heads.{h_idx}.norm.weight", cast_output_dtype(norm_w, dtype))
        writer.add_tensor(f"mtp_draft.heads.{h_idx}.down_proj.weight", cast_output_dtype(w_down, dtype))
        writer.add_tensor(f"mtp_draft.heads.{h_idx}.up_proj.weight", cast_output_dtype(w_up, dtype))

    draft_cfg = {
        "adapter_type": "ultron_speculative_mtp_draft",
        "base_model": base_model_id,
        "hidden_size": hidden_size,
        "bottleneck_size": bottleneck,
        "num_mtp_heads": num_heads,
        "shares_base_lm_head": True,
        "lossless_verification_compatible": True,
        "dtype": dtype,
    }
    stats = writer.finalize(config=draft_cfg)
    (out / "mtp_adapter_config.json").write_text(json.dumps(draft_cfg, indent=2), encoding="utf-8")
    return {
        "adapter_dir": str(out),
        "num_mtp_heads": num_heads,
        "draft_params": stats.total_params,
        "draft_mb": stats.total_mb,
        "lossless_speculative": True,
    }
