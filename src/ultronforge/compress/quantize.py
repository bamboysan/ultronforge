"""Complete GPU & GGUF Quantization Catalog, Group-wise SQNR Analyzer, and Mixed-Precision Pipeline Builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ultronforge.core.streaming import SafetensorsCheckpoint

GPU_QUANT_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "FP8_E4M3", "bits": 8.2, "tier": "ultra_fidelity", "desc": "FP8 E4M3 (~2x smaller than BF16; vLLM / SGLang / TensorRT-LLM)"},
    {"id": "FP8_E5M2", "bits": 8.2, "tier": "ultra_fidelity", "desc": "FP8 E5M2 with wider exponent range"},
    {"id": "BNB_INT8", "bits": 8.4, "tier": "ultra_fidelity", "desc": "BitsAndBytes LLM.int8() 8-bit safetensors checkpoint"},
    {"id": "AWQ_INT4", "bits": 4.5, "tier": "balanced_parity", "desc": "Activation-Aware Weight Quantization 4-bit (requires autoawq)"},
    {"id": "GPTQ_INT4", "bits": 4.5, "tier": "balanced_parity", "desc": "Second-order Hessian GPTQ 4-bit (requires gptqmodel / auto-gptq)"},
    {"id": "HQQ_4BIT", "bits": 4.4, "tier": "balanced_parity", "desc": "Half-Quadratic Quantization 4-bit safetensors"},
    {"id": "BNB_NF4", "bits": 4.4, "tier": "balanced_parity", "desc": "BitsAndBytes NormalFloat4 double-quantized checkpoint"},
    {"id": "HQQ_3BIT", "bits": 3.4, "tier": "max_compression", "desc": "Half-Quadratic Quantization 3-bit safetensors"},
    {"id": "HQQ_2BIT", "bits": 2.4, "tier": "max_compression", "desc": "Half-Quadratic Quantization 2-bit safetensors"},
)

GGUF_QUANT_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "ULTRON_GGUF_DYNAMIC", "bits": 2.85, "tier": "balanced_parity", "desc": "Custom-budget Dynamic GGUF (AGD + KL-Knapsack TARGET_SIZE_GB / TARGET_BPW + imatrix + optional BRECQ/JSD)"},
    {"id": "UF-Q4_K_XL", "bits": 4.75, "tier": "balanced_parity", "desc": "UltronForge Dynamic 4-bit XL (~4.75 bpw; auto-scaled mixed-precision, Output Q8_0, Attn V/O Q6_K, FFN Q4_K)"},
    {"id": "UF-Q3_K_XL", "bits": 3.75, "tier": "balanced_parity", "desc": "UltronForge Dynamic 3-bit XL (~3.75 bpw; Output/Embed Q6_K, Attn V/O Q5_K, Q/K & ShExp Q4_K, mHC/Router Q8_0)"},
    {"id": "UF-IQ4_XS", "bits": 4.35, "tier": "balanced_parity", "desc": "UltronForge Dynamic IQ4_XS (~4.35 bpw; fast non-linear 4-bit bulk, Attn V/O & Output Q6_K, mHC/Router Q8_0)"},
    {"id": "UF-Q5_K_XL", "bits": 5.75, "tier": "ultra_fidelity", "desc": "UltronForge Dynamic 5-bit XL (~5.75 bpw; Output/Embed/Attn V-O Q8_0, Attn Q/K & ShExp Q6_K, FFN Q5_K)"},
    {"id": "UF-Q6_K_XL", "bits": 6.75, "tier": "ultra_fidelity", "desc": "UltronForge Dynamic 6-bit XL (~6.75 bpw; all Attention/Output/Embed/ShExp/PLE Q8_0, FFN Q6_K)"},
    {"id": "UF-Q8_K_XL", "bits": 8.55, "tier": "ultra_fidelity", "desc": "UltronForge Dynamic 8-bit XL (~8.55 bpw; micro-critical mHC/DeltaNet/PLE F16, all matrices Q8_0)"},
    {"id": "UF-Q2_K_XL", "bits": 2.85, "tier": "max_compression", "desc": "UltronForge Dynamic 2-bit XL (~2.85 bpw; imatrix-safe K-quant bulk, Output Q6_K, Attn/ShExp Q4_K, Router Q8_0)"},
    {"id": "UF-IQ2_XXS", "bits": 2.25, "tier": "max_compression", "desc": "UltronForge Dynamic 2-bit XXS (~2.25 bpw; max compression with Router/mHC Q8_0, Attn >= IQ4_XS, PLE IQ4_NL)"},
    {"id": "BF16", "bits": 16.0, "tier": "ultra_fidelity", "desc": "16-bit BFloat16 GGUF reference"},
    {"id": "F16", "bits": 16.0, "tier": "ultra_fidelity", "desc": "16-bit Float16 GGUF reference"},
    {"id": "Q8_0", "bits": 8.5, "tier": "ultra_fidelity", "desc": "8-bit Q8_0 GGUF (~8.5 bpw)"},
    {"id": "Q6_K", "bits": 6.56, "tier": "ultra_fidelity", "desc": "6-bit K-Quant GGUF (~6.56 bpw)"},
    {"id": "Q5_K_M", "bits": 5.69, "tier": "balanced_parity", "desc": "5-bit Medium K-Quant GGUF (~5.69 bpw)"},
    {"id": "Q5_K_S", "bits": 5.54, "tier": "balanced_parity", "desc": "5-bit Small K-Quant GGUF (~5.54 bpw)"},
    {"id": "Q4_K_M", "bits": 4.85, "tier": "balanced_parity", "desc": "4-bit Medium K-Quant GGUF (~4.85 bpw)"},
    {"id": "Q4_K_S", "bits": 4.58, "tier": "balanced_parity", "desc": "4-bit Small K-Quant GGUF (~4.58 bpw)"},
    {"id": "IQ4_NL", "bits": 4.50, "tier": "balanced_parity", "desc": "4-bit Non-Linear Quant GGUF (QK=32, ~4.50 bpw)"},
    {"id": "IQ4_XS", "bits": 4.25, "tier": "balanced_parity", "desc": "4-bit Extra-Small Importance Quant GGUF (~4.25 bpw)"},
    {"id": "Q3_K_M", "bits": 3.91, "tier": "max_compression", "desc": "3-bit Medium K-Quant GGUF (~3.91 bpw)"},
    {"id": "IQ3_M", "bits": 3.66, "tier": "max_compression", "desc": "3-bit Medium Importance Quant GGUF (~3.66 bpw)"},
    {"id": "Q3_K_S", "bits": 3.50, "tier": "max_compression", "desc": "3-bit Small K-Quant GGUF (~3.50 bpw)"},
    {"id": "IQ3_XS", "bits": 3.30, "tier": "max_compression", "desc": "3-bit Extra-Small Importance Quant GGUF (~3.30 bpw)"},
    {"id": "Q2_K", "bits": 3.00, "tier": "max_compression", "desc": "2-bit K-Quant GGUF (~3.00 bpw)"},
    {"id": "IQ2_M", "bits": 2.70, "tier": "max_compression", "desc": "2-bit Medium Importance Quant GGUF (~2.70 bpw, uses imatrix)"},
    {"id": "IQ2_XS", "bits": 2.31, "tier": "max_compression", "desc": "2-bit Extra-Small Importance Quant GGUF (~2.31 bpw, uses imatrix)"},
    {"id": "IQ2_XXS", "bits": 2.06, "tier": "max_compression", "desc": "2-bit XXS Importance Quant GGUF (~2.06 bpw, uses imatrix)"},
    {"id": "IQ1_M", "bits": 1.75, "tier": "max_compression", "desc": "1.75 bpw Importance Quant GGUF (uses imatrix)"},
    {"id": "IQ1_S", "bits": 1.56, "tier": "max_compression", "desc": "1.56 bpw Importance Quant GGUF (uses imatrix)"},
)


def get_full_quantization_catalog() -> dict[str, list[dict[str, Any]]]:
    return {"gpu_quants": list(GPU_QUANT_CATALOG), "gguf_quants": list(GGUF_QUANT_CATALOG)}


@dataclass
class TensorQuantReport:
    key: str
    bits: int
    group_size: int
    sqnr_db: float
    mse: float
    max_abs_error: float
    fp16_bytes: int
    quantized_bytes: int

    @property
    def compression_ratio(self) -> float:
        return round(self.fp16_bytes / max(self.quantized_bytes, 1), 2)


def quantize_groupwise_symmetric(
    weight: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[np.ndarray, float, float, float, int]:
    """Symmetric group-wise quantization & dequantization returning (dequant, sqnr_db, mse, max_err, q_bytes)."""
    w = weight.astype(np.float32)
    flat = w.reshape(-1)
    n = flat.size
    qmax = max(1, (1 << (bits - 1)) - 1)

    pad = (-n) % group_size
    padded = np.pad(flat, (0, pad), mode="constant") if pad > 0 else flat
    groups = padded.reshape(-1, group_size)

    scales = np.maximum(np.max(np.abs(groups), axis=1, keepdims=True) / float(qmax), 1e-8)
    q_vals = np.clip(np.round(groups / scales), -qmax, qmax)
    dequant = (q_vals * scales).reshape(-1)[:n].reshape(w.shape).astype(np.float32)

    err = w - dequant
    mse = float(np.mean(err * err))
    sig_power = float(np.mean(w * w))
    sqnr_db = float(10.0 * np.log10(max(sig_power, 1e-12) / max(mse, 1e-12)))
    max_err = float(np.max(np.abs(err))) if n > 0 else 0.0
    q_bytes = int(np.ceil((n * bits) / 8.0)) + groups.shape[0] * 2
    return dequant, sqnr_db, mse, max_err, q_bytes


def profile_checkpoint_quantization(
    checkpoint_dir: str | Path,
    *,
    bits: int = 4,
    group_size: int = 128,
) -> dict[str, Any]:
    """Profile quantization sensitivity across all 2D linear layers in a checkpoint out-of-core."""
    ckpt = SafetensorsCheckpoint(checkpoint_dir)
    reports: list[TensorQuantReport] = []
    total_fp16 = 0
    total_q = 0

    for key, arr in ckpt.iter_tensors():
        if arr.ndim != 2 or arr.size < 64:
            continue
        _, sqnr, mse, max_err, q_bytes = quantize_groupwise_symmetric(
            arr, bits=bits, group_size=min(group_size, arr.size)
        )
        fp16_b = int(arr.size * 2)
        total_fp16 += fp16_b
        total_q += q_bytes
        reports.append(
            TensorQuantReport(
                key=key,
                bits=bits,
                group_size=group_size,
                sqnr_db=round(sqnr, 2),
                mse=round(mse, 8),
                max_abs_error=round(max_err, 6),
                fp16_bytes=fp16_b,
                quantized_bytes=q_bytes,
            )
        )

    reports.sort(key=lambda r: r.sqnr_db)
    mean_sqnr = float(np.mean([r.sqnr_db for r in reports])) if reports else 0.0
    return {
        "bits": bits,
        "group_size": group_size,
        "num_linear_tensors": len(reports),
        "mean_sqnr_db": round(mean_sqnr, 2),
        "estimated_fp16_mb": round(total_fp16 / (1024**2), 3),
        "estimated_quantized_mb": round(total_q / (1024**2), 3),
        "compression_ratio": round(total_fp16 / max(total_q, 1), 2),
        "most_sensitive_layers": [
            {"key": r.key, "sqnr_db": r.sqnr_db, "max_abs_error": r.max_abs_error}
            for r in reports[:5]
        ],
    }


def build_gguf_pipeline_commands(
    model_dir: str,
    output_dir: str,
    quants: list[str],
    *,
    use_imatrix: bool = True,
    intermediate_type: str = "bf16",
    mixed_precision_plan: Optional[Any] = None,
    protect_output_type: str = "Q6_K",
    protect_embed_type: str = "Q6_K",
    llama_cpp_dir: str = "./llama.cpp",
    calib_file: str = "./ultron_calib.txt",
) -> list[str]:
    """Generate llama.cpp conversion, balanced imatrix calibration, and mixed-precision quantization commands."""
    inter_gguf = f"{output_dir}/model-{intermediate_type}.gguf"
    imatrix_path = f"{output_dir}/imatrix.dat"
    cmds = [
        f"mkdir -p {output_dir}",
        f"python {llama_cpp_dir}/convert_hf_to_gguf.py {model_dir} --outfile {inter_gguf} --outtype {intermediate_type}",
    ]
    if use_imatrix:
        cmds.append(
            f"{llama_cpp_dir}/build/bin/llama-imatrix -m {inter_gguf} -f {calib_file} "
            f"-o {imatrix_path} --chunks 64 -ngl 99"
        )
    for q in quants:
        qu = q.upper()
        if qu in ("F16", "BF16"):
            cmds.append(
                f"python {llama_cpp_dir}/convert_hf_to_gguf.py {model_dir} --outfile {output_dir}/model-{qu}.gguf --outtype {qu.lower()}"
            )
            continue
        q_out = f"{output_dir}/model-{qu}.gguf"
        extra_flags: list[str] = []
        if mixed_precision_plan is not None:
            extra_flags.extend(mixed_precision_plan.to_llama_quantize_flags())
        elif qu not in ("Q8_0", "Q6_K"):
            extra_flags.append(f"--output-tensor-type {protect_output_type}")
            extra_flags.append(f"--token-embedding-type {protect_embed_type}")
        flag_str = " ".join(extra_flags)
        imat_str = f"--imatrix {imatrix_path}" if use_imatrix else ""
        cmds.append(
            f"{llama_cpp_dir}/build/bin/llama-quantize {imat_str} {flag_str} {inter_gguf} {q_out} {qu}".replace("  ", " ")
        )
    return cmds


def generate_ollama_modelfile(
    gguf_filename: str,
    *,
    raw_cfg: Optional[dict[str, Any]] = None,
    tokenizer_cfg: Optional[dict[str, Any]] = None,
    generation_cfg: Optional[dict[str, Any]] = None,
    default_ctx: int = 32768,
) -> str:
    """Generate a ready-to-import Ollama `Modelfile` alongside any produced `.gguf` artifact.

    Preserves embedded GGUF `tokenizer.chat_template` natively for modern thinking/tool architectures
    (Qwen3/3.5/3.8/4, DeepSeek-R1, Gemma-3/4, Llama-3/4, Kimi, GLM, or any template containing `<think>`/`tools`)
    so Ollama keeps `.Thinking` and `.Tools` intact. Emits a fallback `TEMPLATE` only for legacy models
    lacking a modern embedded template, and populates `PARAMETER` directives from `generation_config.json`.
    """
    cfg = raw_cfg or {}
    gen = generation_cfg or {}
    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(text_cfg.get("model_type", cfg.get("model_type", ""))).lower()
    eos_tok = str((tokenizer_cfg or {}).get("eos_token", "") or "")
    chat_tmpl = str((tokenizer_cfg or {}).get("chat_template", "") or "")
    tmpl_low = chat_tmpl.lower()

    max_pos = int(text_cfg.get("max_position_embeddings", default_ctx) or default_ctx)
    num_ctx = min(max(2048, int(default_ctx)), max(2048, max_pos))

    # Preserve embedded GGUF template whenever the checkpoint uses modern thinking/tool templates or architectures!
    tmpl_is_modern = any(
        tok in tmpl_low
        for tok in ("<think>", "</think>", "<thought>", "</thought>", "enable_thinking", "tools", "tool_call")
    )
    arch_is_modern = any(
        fam in model_type
        for fam in (
            "qwen3", "qwen4", "qwq", "deepseek", "gemma3", "gemma4",
            "llama3", "llama4", "kimi", "glm4", "mistral3",
        )
    )
    preserve_embedded_template = bool(tmpl_is_modern or arch_is_modern)

    # Resolve official sampling PARAMETER directives (generation_config.json first, then architecture defaults)
    param_lines: list[str] = [f"PARAMETER num_ctx {num_ctx}"]
    has_gen_sampling = any(
        gen.get(k) is not None
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")
    )
    if has_gen_sampling:
        if gen.get("temperature") is not None:
            param_lines.append(f"PARAMETER temperature {float(gen['temperature'])}")
        if gen.get("top_p") is not None:
            param_lines.append(f"PARAMETER top_p {float(gen['top_p'])}")
        if gen.get("top_k") is not None:
            param_lines.append(f"PARAMETER top_k {int(gen['top_k'])}")
        if gen.get("min_p") is not None:
            param_lines.append(f"PARAMETER min_p {float(gen['min_p'])}")
        if gen.get("repetition_penalty") is not None:
            param_lines.append(f"PARAMETER repeat_penalty {float(gen['repetition_penalty'])}")
        if gen.get("presence_penalty") is not None:
            param_lines.append(f"PARAMETER presence_penalty {float(gen['presence_penalty'])}")
    elif any(fam in model_type for fam in ("qwen3", "qwen4", "qwq")):
        param_lines.extend(
            [
                "PARAMETER temperature 1.0",
                "PARAMETER top_p 0.95",
                "PARAMETER top_k 20",
                "PARAMETER min_p 0.0",
                "PARAMETER repeat_penalty 1.0",
            ]
        )
    elif "deepseek" in model_type:
        param_lines.extend(
            [
                "PARAMETER temperature 0.6",
                "PARAMETER top_p 0.95",
                "PARAMETER repeat_penalty 1.0",
            ]
        )
    else:
        param_lines.extend(
            [
                "PARAMETER temperature 0.7",
                "PARAMETER top_p 0.9",
            ]
        )

    lines = [
        "# Auto-generated by UltronForge (100% Native Ollama / llama.cpp)",
        f"FROM ./{gguf_filename}",
        *param_lines,
    ]

    if preserve_embedded_template:
        lines.append(
            "# TEMPLATE intentionally omitted so Ollama uses the embedded GGUF tokenizer.chat_template natively "
            "(preserves .Thinking and .Tools)."
        )
        lines.append("")
        return "\n".join(lines)

    # Legacy fallback TEMPLATE only when no modern embedded template is detected
    if "<|im_start|>" in chat_tmpl or eos_tok == "<|im_end|>" or any(k in model_type for k in ("qwen", "yi", "internlm")):
        template_block = (
            'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}\n'
            '{{- range .Messages }}\n'
            '{{- if eq .Role "user" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n'
            '{{- else if eq .Role "assistant" }}<|im_start|>assistant\n{{ .Content }}<|im_end|>\n'
            '{{- end }}\n{{- end }}<|im_start|>assistant\n"""'
        )
        stops = ['PARAMETER stop "<|im_end|>"', 'PARAMETER stop "<|im_start|>"']
    elif "<|start_header_id|>" in chat_tmpl or eos_tok == "<|eot_id|>" or "llama" in model_type:
        template_block = (
            'TEMPLATE """{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{- end }}'
            '{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>{{- end }}'
            '<|start_header_id|>assistant<|end_header_id|>\n\n"""'
        )
        stops = ['PARAMETER stop "<|eot_id|>"', 'PARAMETER stop "<|end_of_text|>"']
    elif "gemma" in model_type or "<start_of_turn>" in chat_tmpl:
        template_block = (
            'TEMPLATE """{{- range .Messages }}<start_of_turn>{{ if eq .Role "assistant" }}model{{ else }}user{{ end }}\n'
            '{{ .Content }}<end_of_turn>\n{{- end }}<start_of_turn>model\n"""'
        )
        stops = ['PARAMETER stop "<end_of_turn>"', 'PARAMETER stop "<eos>"']
    else:
        template_block = (
            'TEMPLATE """{{- if .System }}System: {{ .System }}\n\n{{- end }}'
            '{{- range .Messages }}{{ .Role }}: {{ .Content }}\n{{- end }}assistant: """'
        )
        stops = ['PARAMETER stop "</s>"']

    lines.extend([*stops, template_block, ""])
    return "\n".join(lines)
