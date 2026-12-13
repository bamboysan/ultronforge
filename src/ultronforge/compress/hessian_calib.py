"""1-Pass Streaming Activation-Hessian Diagonal Calibrator (`H_jj = E[X_j^2]`).

Collects exact per-input-channel second-order activation variance across all linear & MoE layers
in a single no-grad forward pass over a balanced multi-domain calibration corpus (Math, Code,
Reasoning, JSON, Multilingual). Enables true Optimal Brain Quantization / AWQ salience ranking:
    I_ij = |R_ij| * sqrt(H_jj)
with <5 MB total storage footprint saved cleanly to `activation_hessian.safetensors`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

from ultronforge.compress.calibration import BALANCED_CALIBRATION_CORPUS


def collect_activation_hessian_pt(
    model: Any,
    input_batches: Iterable[Any],
    *,
    max_batches: Optional[int] = 32,
) -> dict[str, Any]:
    """Attach streaming pre-hooks to all `nn.Linear` & MoE modules and compute `E[X_j^2]` per weight key."""
    import torch
    import torch.nn as nn

    sum_sq: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def _make_hook(weight_key: str):
        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            if x.ndim < 2 or not x.is_floating_point():
                return
            flat = x.reshape(-1, x.shape[-1]).float()
            sq = (flat ** 2).sum(dim=0).cpu()
            n_tok = int(flat.shape[0])
            if weight_key not in sum_sq:
                sum_sq[weight_key] = sq
                counts[weight_key] = n_tok
            else:
                sum_sq[weight_key] += sq
                counts[weight_key] += n_tok

        return _pre_hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_pre_hook(_make_hook(f"{name}.weight")))
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            hooks.append(mod.register_forward_pre_hook(_make_hook(f"{name}.gate_up_proj")))

    try:
        model.eval()
        with torch.no_grad():
            for idx, batch in enumerate(input_batches):
                if max_batches is not None and idx >= max_batches:
                    break
                if isinstance(batch, dict):
                    model(**batch)
                elif isinstance(batch, (tuple, list)):
                    model(*batch)
                else:
                    model(batch)
    finally:
        for h in hooks:
            h.remove()

    return {k: (sum_sq[k] / float(max(counts[k], 1))).contiguous() for k in sum_sq}


def save_activation_hessian(hessians: dict[str, Any], path: str | Path) -> Path:
    """Persist collected Hessian diagonals to a compact `.safetensors` file."""
    from safetensors.torch import save_file

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.float().cpu().contiguous() for k, v in hessians.items()}, str(out))
    return out


def load_activation_hessian(path: str | Path) -> dict[str, Any]:
    """Load saved per-layer Hessian diagonals from `.safetensors`."""
    from safetensors import safe_open

    res: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            res[k] = f.get_tensor(k).float()
    return res


def collect_hf_activation_hessian(
    model: Any,
    tokenizer: Any,
    *,
    corpus: Optional[Iterable[str]] = None,
    max_samples: int = 24,
    max_seq_len: int = 256,
    save_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """High-level helper to calibrate real activation Hessian diagonals on any HF causal/multimodal LLM."""
    import torch

    dev = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    texts = list(corpus or BALANCED_CALIBRATION_CORPUS)[:max_samples]
    batches = []
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)
        enc.pop("token_type_ids", None)
        batches.append({k: v.to(dev) for k, v in enc.items()})

    hessians = collect_activation_hessian_pt(model, batches, max_batches=max_samples)
    if save_path is not None:
        save_activation_hessian(hessians, save_path)
    return hessians
