"""vLLM Quantization Plugin Bridge for ULTRON-X HSR-Codec v4.0.

Enables seamless registration of ULTRON-X compressed checkpoints (`ultron_x_manifest.json` +
`config.json["ultron_x_codec"]`) inside `vLLM` production servers while routing decode GEMVs
directly through UltronForge's Zero-Materialization Factored MoE and Fused Triton Base-3 kernels.

Gracefully degrades when `vllm` is not installed so config inspection, PyTorch fallback execution,
and launch-command generation work cleanly in any environment.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ultronforge.compress.ultron_x_runtime import _block_hadamard_runtime, _build_base3_lut_runtime
from ultronforge.kernels.factored_moe import _sparse_outlier_gemv, factored_moe_experts_forward
from ultronforge.kernels.triton_base3 import base3_packed_gemv


def is_vllm_available() -> bool:
    """Return True when the `vllm` package is importable in the active Python environment."""
    return importlib.util.find_spec("vllm") is not None


@dataclass
class UltronXQuantConfig:
    """vLLM-compatible QuantizationConfig descriptor for ULTRON-X checkpoints."""

    version: str = "4.0"
    mode: str = "ULTRON_X_SUB10GB"
    group_size: int = 128
    salience: str = "activation_hessian"
    expert_cache_fraction: float = 1.0

    @classmethod
    def get_name(cls) -> str:
        return "ultron_x"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[str]:
        return ["bfloat16", "float16", "float32"]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75  # Turing / Ampere / Ada / Hopper / Blackwell

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["ultron_x_manifest.json", "config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "UltronXQuantConfig":
        sub = config.get("ultron_x_codec", config)
        return cls(
            version=str(sub.get("version", "4.0")),
            mode=str(sub.get("mode", "ULTRON_X_SUB10GB")),
            group_size=int(sub.get("group_size", 128)),
            salience=str(sub.get("salience", "spectral_leverage_kurtosis")),
            expert_cache_fraction=float(sub.get("expert_cache_fraction", 1.0)),
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str | Path) -> "UltronXQuantConfig":
        ckpt = Path(checkpoint_dir)
        cfg_file = ckpt / "config.json"
        if not cfg_file.exists():
            return cls()
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        return cls.from_config(raw)

    def get_quant_method(self, layer: Any, prefix: str = "") -> Any:
        name = f"{layer.__class__.__name__} {prefix}".lower()
        if "moe" in name or "expert" in name:
            return UltronXMoEMethod(self)
        return UltronXLinearMethod(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_method": self.get_name(),
            "version": self.version,
            "mode": self.mode,
            "group_size": self.group_size,
            "salience": self.salience,
            "expert_cache_fraction": self.expert_cache_fraction,
        }


class UltronXLinearMethod:
    """Zero-Materialization ULTRON-X Linear execution kernel compatible with vLLM LinearMethodBase."""

    def __init__(self, quant_config: UltronXQuantConfig) -> None:
        self.quant_config = quant_config
        self._lut_cache: dict[str, Any] = {}

    def _get_lut(self, device: Any) -> Any:
        key = str(device)
        if key not in self._lut_cache:
            self._lut_cache[key] = _build_base3_lut_runtime(device)
        return self._lut_cache[key]

    def apply(
        self,
        layer_tensors: dict[str, Any],
        x: Any,
        *,
        out_features: int,
        in_features: int,
        hadamard_block: int = 128,
        group_size: Optional[int] = None,
        bias: Optional[Any] = None,
    ) -> Any:
        """Compute `x @ W^T + bias` directly from packed ULTRON-X dense tensors with ZERO `(M, N)` materialization."""
        import torch
        import torch.nn.functional as F

        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, in_features)
        dt = x2d.dtype
        dev = x2d.device
        g = int(group_size or self.quant_config.group_size)
        y = torch.zeros((x2d.shape[0], out_features), dtype=dt, device=dev)

        # 1. Factored low-rank core: (x @ V^T) @ U^T
        u = layer_tensors.get("core_u")
        v = layer_tensors.get("core_v")
        if u is not None and v is not None and u.numel() > 0 and v.numel() > 0:
            y = y + F.linear(F.linear(x2d, v.to(device=dev, dtype=dt)), u.to(device=dev, dtype=dt))

        # 2. Sparse FP16 salient outlier residual (Post-Residual Exact Error Cancellation)
        oidx = layer_tensors.get("outlier_idx")
        oval = layer_tensors.get("outlier_val")
        if oidx is not None and oval is not None and oidx.numel() > 0:
            y = y + _sparse_outlier_gemv(x2d, oidx.to(dev), oval.to(dev), out_features, in_features)

        # 3. Fused Base-3 Hadamard Ternary Residual (Triton on CUDA / PyTorch fallback on CPU)
        p_list = layer_tensors.get("planes_packed") or []
        s_list = layer_tensors.get("planes_scale") or []
        if p_list:
            x_rot = _block_hadamard_runtime(x2d.float(), max_block=hadamard_block).to(dt)
            lut = self._get_lut(dev)
            y = y + base3_packed_gemv(
                x_rot,
                [p.to(dev) for p in p_list],
                [s.to(dev) for s in s_list],
                out_features,
                g,
                lut=lut,
            )

        if bias is not None:
            y = y + bias.to(device=dev, dtype=dt)
        return y.reshape(*orig_shape, out_features)


class UltronXMoEMethod:
    """Zero-Materialization ULTRON-X MoE execution bridge compatible with vLLM FusedMoEMethodBase."""

    def __init__(self, quant_config: UltronXQuantConfig) -> None:
        self.quant_config = quant_config
        self._lut_cache: dict[str, Any] = {}

    def _get_lut(self, device: Any) -> Any:
        key = str(device)
        if key not in self._lut_cache:
            self._lut_cache[key] = _build_base3_lut_runtime(device)
        return self._lut_cache[key]

    def apply(
        self,
        hidden_states: Any,
        top_k_index: Any,
        top_k_weights: Any,
        *,
        num_experts: int,
        act_fn: Any,
        gu_pack: dict[str, Any],
        dn_pack: dict[str, Any],
    ) -> Any:
        lut = self._get_lut(hidden_states.device)
        return factored_moe_experts_forward(
            hidden_states,
            top_k_index,
            top_k_weights,
            num_experts=num_experts,
            act_fn=act_fn,
            gu_mean=gu_pack["mean_fp16"],
            gu_u=gu_pack["shared_u"],
            gu_v=gu_pack["shared_v"],
            gu_cores_q=gu_pack["cores_q"],
            gu_cores_sc=gu_pack["cores_sc"],
            gu_oidx=gu_pack["outlier_idx"],
            gu_oval=gu_pack["outlier_val"],
            gu_planes_p=gu_pack["planes_packed"],
            gu_planes_s=gu_pack["planes_scale"],
            gu_meta=gu_pack["meta"],
            dn_mean=dn_pack["mean_fp16"],
            dn_u=dn_pack["shared_u"],
            dn_v=dn_pack["shared_v"],
            dn_cores_q=dn_pack["cores_q"],
            dn_cores_sc=dn_pack["cores_sc"],
            dn_oidx=dn_pack["outlier_idx"],
            dn_oval=dn_pack["outlier_val"],
            dn_planes_p=dn_pack["planes_packed"],
            dn_planes_s=dn_pack["planes_scale"],
            dn_meta=dn_pack["meta"],
            hadamard_fn=_block_hadamard_runtime,
            lut=lut,
        )


def register_ultron_x_vllm_plugin() -> dict[str, Any]:
    """Register `ultron_x` inside vLLM's quantization registry if `vllm` is installed."""
    if not is_vllm_available():
        return {
            "registered": False,
            "method": UltronXQuantConfig.get_name(),
            "reason": "vllm_not_installed",
            "fallback": "ultronforge serve <checkpoint> (native PyTorch + Triton OpenAI/Ollama API)",
        }
    try:
        from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS  # type: ignore[import-not-found]

        QUANTIZATION_METHODS[UltronXQuantConfig.get_name()] = UltronXQuantConfig
        return {"registered": True, "method": UltronXQuantConfig.get_name()}
    except Exception as exc:
        return {"registered": False, "method": UltronXQuantConfig.get_name(), "reason": str(exc)}


def get_vllm_launch_command(
    model_path: str,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    gpu_memory_utilization: float = 0.90,
) -> str:
    """Return a clean production command for launching an ULTRON-X model via vLLM plugin registration."""
    return (
        f'python -c "from ultronforge.serve.vllm_plugin import register_ultron_x_vllm_plugin; '
        f"register_ultron_x_vllm_plugin(); import runpy, sys; "
        f"sys.argv=['vllm','serve','{model_path}','--quantization','ultron_x',"
        f"'--host','{host}','--port','{port}','--gpu-memory-utilization','{gpu_memory_utilization}']; "
        f'runpy.run_module(\'vllm.entrypoints.openai.api_server\', run_name=\'__main__\')"'
    )
