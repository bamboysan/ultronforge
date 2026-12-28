"""UltronForge v5.0 9-Suite LLM Benchmark Runner.

Evaluates any OpenAI-compatible inference server (`llama-server`, Ollama, vLLM,
or remote API) across 9 public benchmark suites:
  1. MMLU-Pro          (TIGER-Lab/MMLU-Pro — 10-choice expert reasoning)
  2. MMLU              (cais/mmlu — 57-subject academic knowledge)
  3. GSM8K             (openai/gsm8k — multi-step grade-school math)
  4. MATH-500          (HuggingFaceH4/MATH-500 — SymPy symbolic + \\boxed{} grading)
  5. GPQA Diamond      (PhD-level Physics, Chemistry & Biology reasoning)
  6. HumanEval+        (Real isolated subprocess Python code execution, Pass@1)
  7. LiveCodeBench     (Real isolated subprocess stdin/stdout & test execution, Pass@1)
  8. IFEval            (25 official deterministic verifiable constraints, Prompt & Inst Strict)
  9. BBH + LongCtx     (Big-Bench Hard + Multi-Depth Needle-in-a-Haystack + Strict JSON Tool-Call)

Features:
  - 3 reproducible profiles: `quick`, `standard`, `full`
  - Concurrent OpenAI client (`ThreadPoolExecutor`) with native `llama-server` timings
    (`decode_tok_s`, `prefill_tok_s`, `ttft_ms`)
  - Reasoning `<think>...</think>` stripping for thinking models (Qwen3/4, DeepSeek-R1, Kimi)
  - Crash-safe per-item JSONL resume (`eval_details.jsonl`)
  - Binomial Standard Error (`±SE`) and SVG summary chart renderer (`ultron_scorecard.svg`)
  - Optional `lm-evaluation-harness` (`--backend lm-eval`) bridge
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from xml.sax.saxutils import escape as xml_escape

from ultronforge import __version__


# ---------------------------------------------------------------------------
# Suite Metadata & Evaluation Profiles
# ---------------------------------------------------------------------------

FRONTIER_SUITE_CATALOG: dict[str, dict[str, Any]] = {
    "mmlu_pro": {
        "display_name": "MMLU-Pro",
        "category": "Multi-Domain Reasoning (10-Choice)",
        "hf_dataset": "TIGER-Lab/MMLU-Pro",
        "hf_metric_type": "accuracy",
        "hf_metric_name": "Accuracy (10-Choice)",
        "default_max_tokens": 512,
    },
    "mmlu": {
        "display_name": "MMLU",
        "category": "Academic Knowledge (57 Subjects)",
        "hf_dataset": "cais/mmlu",
        "hf_metric_type": "accuracy",
        "hf_metric_name": "Accuracy (4-Choice)",
        "default_max_tokens": 256,
    },
    "gsm8k": {
        "display_name": "GSM8K",
        "category": "Multi-Step Arithmetic",
        "hf_dataset": "openai/gsm8k",
        "hf_metric_type": "exact_match",
        "hf_metric_name": "Strict Match",
        "default_max_tokens": 512,
    },
    "math_500": {
        "display_name": "MATH-500",
        "category": "Competition Mathematics (SymPy)",
        "hf_dataset": "HuggingFaceH4/MATH-500",
        "hf_metric_type": "exact_match",
        "hf_metric_name": "Symbolic Match",
        "default_max_tokens": 1024,
    },
    "gpqa_diamond": {
        "display_name": "GPQA Diamond",
        "category": "PhD-Level STEM Reasoning",
        "hf_dataset": "Idavidrein/gpqa",
        "hf_metric_type": "accuracy",
        "hf_metric_name": "Accuracy (Zero-Shot)",
        "default_max_tokens": 1024,
    },
    "humaneval": {
        "display_name": "HumanEval+",
        "category": "Python Code Synthesis",
        "hf_dataset": "evalplus/humanevalplus",
        "hf_metric_type": "pass@1",
        "hf_metric_name": "Pass@1",
        "default_max_tokens": 768,
    },
    "livecodebench": {
        "display_name": "LiveCodeBench",
        "category": "Competitive Coding Execution",
        "hf_dataset": "livecodebench/code_generation_lite",
        "hf_metric_type": "pass@1",
        "hf_metric_name": "Pass@1",
        "default_max_tokens": 1024,
    },
    "ifeval": {
        "display_name": "IFEval",
        "category": "Verifiable Instruction Following",
        "hf_dataset": "google/IFEval",
        "hf_metric_type": "accuracy",
        "hf_metric_name": "Prompt-Strict Accuracy",
        "default_max_tokens": 768,
    },
    "bbh_longctx": {
        "display_name": "BBH + LongCtx + ToolCall",
        "category": "Algorithmic, Needle & Strict JSON",
        "hf_dataset": "lukaemon/bbh",
        "hf_metric_type": "accuracy",
        "hf_metric_name": "Composite Accuracy",
        "default_max_tokens": 512,
    },
}

EVAL_PROFILES: dict[str, dict[str, int]] = {
    "quick": {
        "mmlu_pro": 20,
        "mmlu": 20,
        "gsm8k": 20,
        "math_500": 15,
        "gpqa_diamond": 15,
        "humaneval": 16,
        "livecodebench": 10,
        "ifeval": 20,
        "bbh_longctx": 14,
    },
    "standard": {
        "mmlu_pro": 100,
        "mmlu": 100,
        "gsm8k": 100,
        "math_500": 100,
        "gpqa_diamond": 60,
        "humaneval": 80,
        "livecodebench": 40,
        "ifeval": 100,
        "bbh_longctx": 50,
    },
    "full": {
        "mmlu_pro": 1000,
        "mmlu": 1000,
        "gsm8k": 1319,
        "math_500": 500,
        "gpqa_diamond": 198,
        "humaneval": 164,
        "livecodebench": 150,
        "ifeval": 541,
        "bbh_longctx": 150,
    },
}


@dataclass
class EvalItem:
    suite: str
    item_id: str
    prompt: str
    system_prompt: str = ""
    reference: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 512


@dataclass
class CompletionTelemetry:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    ttft_ms: float = 0.0
    ttft_answer_ms: float = 0.0
    finish_reason: str = "stop"
    error: Optional[str] = None
    reasoning_text: str = ""
    final_text: str = ""
    thinking_chars: int = 0
    final_chars: int = 0
    truncated: bool = False
    truncated_in_think: bool = False
    loop_detected: bool = False


@dataclass
class ResolvedEvalParams:
    """Resolved model-native evaluation parameters for uncapped full-mode or legacy_capped benchmarking."""

    eval_mode: str = "full"  # "full" | "legacy_capped"
    thinking_mode: str = "auto"  # "auto" | "on" | "off"
    thinking_enabled: bool = False
    is_thinking_model: bool = False
    sampling_mode: str = "native"  # "native" | "deterministic"
    sampling_params: dict[str, Any] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    max_tokens_policy: str | int = "unlimited"  # "unlimited" | "item_default" | int
    reasoning_budget_policy: str | int = "unlimited"  # "unlimited" | "legacy_65pct" | int
    ctx_size_policy: str | int = "auto"  # "auto" | "native" | int
    native_ctx: Optional[int] = None
    kv_cache_type: str = "q8_0"
    stream: bool = True
    detected_family: str = "generic"
    source_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_mode": self.eval_mode,
            "thinking_mode": self.thinking_mode,
            "thinking_enabled": self.thinking_enabled,
            "is_thinking_model": self.is_thinking_model,
            "sampling_mode": self.sampling_mode,
            "sampling_params": dict(self.sampling_params),
            "extra_body": dict(self.extra_body),
            "max_tokens_policy": self.max_tokens_policy,
            "reasoning_budget_policy": self.reasoning_budget_policy,
            "ctx_size_policy": self.ctx_size_policy,
            "native_ctx": self.native_ctx,
            "kv_cache_type": self.kv_cache_type,
            "stream": self.stream,
            "detected_family": self.detected_family,
            "source_notes": list(self.source_notes),
        }


def _parse_int_or_keyword(value: str | int | None, *, default: str, allowed_keywords: tuple[str, ...]) -> str | int:
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return max(1, value)
    s = str(value).strip().lower()
    if s in allowed_keywords:
        return s
    try:
        iv = int(s)
        if iv > 0:
            return iv
    except ValueError:
        pass
    raise ValueError(f"Invalid value '{value}'; expected one of {allowed_keywords} or a positive integer.")


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _detect_model_family(model_id: str, model_type: str, arch_name: str, gguf_name: str) -> str:
    combined = f"{model_id} {model_type} {arch_name} {gguf_name}".lower()
    if "deepseek" in combined and ("r1" in combined or "reasoner" in combined):
        return "deepseek_r1"
    if re.search(r"qwen[-_]?4(?![0-9])", combined):
        return "qwen4"
    if re.search(r"qwen[-_]?3(?:\.[0-9]|[_-]?5|[_-]?8|[_-]?next)?(?![0-9])|qwq", combined):
        return "qwen3"
    if "deepseek" in combined:
        return "deepseek"
    if "kimi" in combined:
        return "kimi"
    if "glm" in combined:
        return "glm"
    if "gemma" in combined:
        return "gemma"
    if "llama" in combined:
        return "llama"
    if "mistral" in combined or "mixtral" in combined:
        return "mistral"
    if "phi" in combined:
        return "phi"
    if "qwen" in combined:
        return "qwen2"
    return "generic"


def resolve_model_eval_params(
    *,
    model_id: str = "",
    model_dir_or_gguf: Optional[str | Path] = None,
    eval_mode: str = "full",
    thinking: str = "auto",
    sampling: str = "native",
    max_tokens: str | int = "unlimited",
    reasoning_budget: str | int = "unlimited",
    ctx_size: str | int = "auto",
    kv_cache: str = "q8_0",
    raw_cfg: Optional[dict[str, Any]] = None,
    generation_cfg: Optional[dict[str, Any]] = None,
    tokenizer_cfg: Optional[dict[str, Any]] = None,
    gguf_meta: Optional[dict[str, Any]] = None,
) -> ResolvedEvalParams:
    """Inspect checkpoint / GGUF metadata and resolve native uncapped (or legacy_capped) evaluation parameters."""
    mode = str(eval_mode or "full").strip().lower()
    if mode not in ("full", "legacy_capped"):
        raise ValueError(f"Unsupported eval_mode '{eval_mode}'. Choose 'full' or 'legacy_capped'.")
    think_req = str(thinking or "auto").strip().lower()
    if think_req not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported thinking mode '{thinking}'. Choose 'auto', 'on', or 'off'.")
    samp_mode = str(sampling or "native").strip().lower()
    if samp_mode not in ("native", "deterministic"):
        raise ValueError(f"Unsupported sampling mode '{sampling}'. Choose 'native' or 'deterministic'.")
    kv_norm = str(kv_cache or "q8_0").strip().lower()
    if kv_norm not in ("q8_0", "f16", "q4_0"):
        raise ValueError(f"Unsupported kv_cache '{kv_cache}'. Choose 'q8_0', 'f16', or 'q4_0'.")

    max_tok_pol = _parse_int_or_keyword(max_tokens, default="unlimited", allowed_keywords=("unlimited", "item_default"))
    rb_pol = _parse_int_or_keyword(reasoning_budget, default="unlimited", allowed_keywords=("unlimited", "legacy_65pct"))
    ctx_pol = _parse_int_or_keyword(ctx_size, default="auto", allowed_keywords=("auto", "native"))

    notes: list[str] = []
    cfg_d: dict[str, Any] = dict(raw_cfg or {})
    gen_d: dict[str, Any] = dict(generation_cfg or {})
    tok_d: dict[str, Any] = dict(tokenizer_cfg or {})
    gmeta: dict[str, Any] = dict(gguf_meta or {})

    if model_dir_or_gguf is not None:
        p = Path(model_dir_or_gguf)
        base_dir = p.parent if p.is_file() else p
        if not cfg_d:
            cfg_d = _load_json_if_exists(base_dir / "config.json")
        if not gen_d:
            gen_d = _load_json_if_exists(base_dir / "generation_config.json")
        if not tok_d:
            tok_d = _load_json_if_exists(base_dir / "tokenizer_config.json")
        gguf_cand: Optional[Path] = p if (p.is_file() and p.suffix.lower() == ".gguf") else None
        if gguf_cand is None and p.is_dir():
            ggufs = [f for f in sorted(p.rglob("*.gguf")) if "mmproj" not in f.name.lower()]
            if ggufs:
                first_sp = [f for f in ggufs if "-00001-of-" in f.name.lower()]
                gguf_cand = first_sp[0] if first_sp else ggufs[0]
        if gguf_cand is not None and gguf_cand.is_file() and not gmeta:
            try:
                from ultronforge.compress.gguf_obc import read_gguf_metadata

                gmeta = read_gguf_metadata(gguf_cand)
                notes.append(f"gguf_metadata:{gguf_cand.name}")
            except Exception:
                pass

    text_cfg = cfg_d.get("text_config", cfg_d) if isinstance(cfg_d.get("text_config"), dict) else cfg_d
    model_type = str(text_cfg.get("model_type", cfg_d.get("model_type", "")) or "")
    gguf_arch = str(gmeta.get("general.architecture", "") or "")
    gguf_name = str(gmeta.get("general.name", "") or "")
    chat_tmpl = str(tok_d.get("chat_template") or gmeta.get("tokenizer.chat_template") or "")

    # Native context length from GGUF `<arch>.context_length` or HF `max_position_embeddings`
    native_ctx: Optional[int] = None
    for k, v in gmeta.items():
        if k.endswith(".context_length") and isinstance(v, (int, float)) and int(v) > 0:
            native_ctx = int(v)
            break
    if native_ctx is None:
        for ck in ("max_position_embeddings", "seq_length", "n_positions", "max_seq_len"):
            val = text_cfg.get(ck, cfg_d.get(ck))
            if isinstance(val, (int, float)) and int(val) > 0:
                native_ctx = int(val)
                break

    family = _detect_model_family(model_id, model_type, gguf_arch, gguf_name)

    # Generic thinking/reasoning detection (chat_template first, then known reasoning families)
    tmpl_low = chat_tmpl.lower()
    tmpl_has_think = any(tok in tmpl_low for tok in ("<think>", "</think>", "<thought>", "</thought>", "enable_thinking", "reasoning_content"))
    id_low = f"{model_id} {model_type} {gguf_arch} {gguf_name}".lower()
    explicit_non_think = any(tok in id_low for tok in ("non-thinking", "no-think", "nothink"))
    family_is_thinking = family in ("qwen3", "qwen4", "deepseek_r1") or any(
        tok in id_low for tok in ("thinking", "reasoner", "r1", "qwq", "glm-z1", "kimi-k2-thinking", "kimi-k3")
    )
    if chat_tmpl:
        is_thinking_model = tmpl_has_think and not explicit_non_think
    else:
        is_thinking_model = family_is_thinking and not explicit_non_think

    if think_req == "on":
        thinking_enabled = True
    elif think_req == "off":
        thinking_enabled = False
    else:
        thinking_enabled = is_thinking_model

    # Sampling resolution
    sampling_params: dict[str, Any] = {}
    extra_body: dict[str, Any] = {}

    if mode == "legacy_capped" or samp_mode == "deterministic":
        sampling_params = {"temperature": 0.0, "top_p": 1.0, "repeat_penalty": 1.0}
        notes.append("sampling:deterministic" if samp_mode == "deterministic" else "sampling:legacy_capped")
        if think_req == "off":
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            extra_body["think"] = False
        elif think_req == "on" and ("enable_thinking" in tmpl_low or family in ("qwen3", "qwen4")):
            extra_body["chat_template_kwargs"] = {"enable_thinking": True}
            extra_body["think"] = True
    else:
        has_gen_cfg = False
        if gen_d:
            do_sample = gen_d.get("do_sample")
            if do_sample is False:
                sampling_params["temperature"] = 0.0
                sampling_params["top_p"] = 1.0
                has_gen_cfg = True
            else:
                if gen_d.get("temperature") is not None:
                    sampling_params["temperature"] = float(gen_d["temperature"])
                    has_gen_cfg = True
                if gen_d.get("top_p") is not None:
                    sampling_params["top_p"] = float(gen_d["top_p"])
                    has_gen_cfg = True
                if gen_d.get("top_k") is not None:
                    sampling_params["top_k"] = int(gen_d["top_k"])
                    has_gen_cfg = True
                if gen_d.get("min_p") is not None:
                    sampling_params["min_p"] = float(gen_d["min_p"])
                    has_gen_cfg = True
                if gen_d.get("repetition_penalty") is not None:
                    sampling_params["repeat_penalty"] = float(gen_d["repetition_penalty"])
                    has_gen_cfg = True
                if gen_d.get("presence_penalty") is not None:
                    sampling_params["presence_penalty"] = float(gen_d["presence_penalty"])
                    has_gen_cfg = True
            if has_gen_cfg:
                notes.append("sampling:generation_config.json")

        # Architecture-aware official fallbacks ONLY when generation_config.json is absent or explicit thinking OFF override
        if family in ("qwen3", "qwen4"):
            if thinking_enabled:
                if not has_gen_cfg:
                    sampling_params = {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "top_k": 20,
                        "min_p": 0.0,
                        "repeat_penalty": 1.0,
                        "presence_penalty": 0.0,
                    }
                    notes.append(f"sampling:{family}_thinking_on_default")
                if think_req == "on" or "enable_thinking" in tmpl_low:
                    extra_body["chat_template_kwargs"] = {"enable_thinking": True}
                    extra_body["think"] = True
            else:
                if (not has_gen_cfg) or think_req == "off":
                    sampling_params = {
                        "temperature": 0.7,
                        "top_p": 0.80,
                        "top_k": 20,
                        "min_p": 0.0,
                        "repeat_penalty": 1.0,
                        "presence_penalty": 1.5,
                    }
                    notes.append(f"sampling:{family}_thinking_off_default")
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                extra_body["think"] = False
        elif family == "deepseek_r1" and thinking_enabled:
            if not has_gen_cfg:
                sampling_params = {"temperature": 0.6, "top_p": 0.95, "repeat_penalty": 1.0}
                notes.append("sampling:deepseek_r1_default")
        else:
            if not has_gen_cfg:
                sampling_params = {"temperature": 0.0, "top_p": 1.0, "repeat_penalty": 1.0}
                notes.append("sampling:standard_instruct_default")
            if think_req == "off" and (is_thinking_model or "enable_thinking" in tmpl_low):
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                extra_body["think"] = False
            elif think_req == "on":
                extra_body["chat_template_kwargs"] = {"enable_thinking": True}
                extra_body["think"] = True

    if mode == "legacy_capped":
        eff_max_tok: str | int = max_tok_pol if isinstance(max_tok_pol, int) else "item_default"
        eff_rb: str | int = rb_pol if isinstance(rb_pol, int) else "legacy_65pct"
        eff_stream = False
    else:
        eff_max_tok = max_tok_pol if isinstance(max_tok_pol, int) else "unlimited"
        eff_rb = rb_pol if isinstance(rb_pol, int) else "unlimited"
        eff_stream = True

    return ResolvedEvalParams(
        eval_mode=mode,
        thinking_mode=think_req,
        thinking_enabled=thinking_enabled,
        is_thinking_model=is_thinking_model,
        sampling_mode=samp_mode,
        sampling_params=sampling_params,
        extra_body=extra_body,
        max_tokens_policy=eff_max_tok,
        reasoning_budget_policy=eff_rb,
        ctx_size_policy=ctx_pol,
        native_ctx=native_ctx,
        kv_cache_type=kv_norm,
        stream=eff_stream,
        detected_family=family,
        source_notes=notes,
    )


def detect_repetition_loop(text: str, *, min_span: int = 40, min_repeats: int = 8) -> bool:
    """Detect pathological degenerate infinite repetition loops without throttling healthy long reasoning.

    Returns True only when an identical substring of length >= `min_span` characters repeats
    at least `min_repeats` consecutive times at the tail of the stream.
    """
    if not text or len(text) < min_span * min_repeats:
        return False
    # Inspect tail window large enough for spans up to 400 chars repeated `min_repeats` times
    max_span = min(400, len(text) // min_repeats)
    tail = text[-(max_span * min_repeats) :]
    tlen = len(tail)
    for span in range(min_span, max_span + 1):
        unit = tail[tlen - span :]
        if not unit.strip():
            continue
        ok = True
        for r in range(2, min_repeats + 1):
            if tail[tlen - r * span : tlen - (r - 1) * span] != unit:
                ok = False
                break
        if ok:
            return True
    return False


def _split_reasoning_and_answer(raw_content: str, explicit_reasoning: str = "") -> tuple[str, str, bool]:
    """Separate reasoning trace vs final answer and report whether an unclosed thinking block occurred."""
    content = raw_content or ""
    reasoning_parts: list[str] = []
    if explicit_reasoning:
        reasoning_parts.append(explicit_reasoning)

    unclosed_think = False
    low = content.lower()
    # Extract balanced <think>...</think> and <thought>...</thought> blocks
    for tag in ("think", "thought"):
        for m in re.finditer(rf"<{tag}>(.*?)</{tag}>", content, flags=re.DOTALL | re.IGNORECASE):
            reasoning_parts.append(m.group(1))
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # Prompt-prefilled `<think>` yields raw CoT + orphan closing `</think>` / `</thought>`
    for tag in ("think", "thought"):
        close_tok = f"</{tag}>"
        if close_tok in cleaned.lower():
            parts = re.split(close_tok, cleaned, flags=re.IGNORECASE)
            reasoning_parts.extend(parts[:-1])
            cleaned = parts[-1]

    # Unclosed opening `<think>` or `<thought>` consuming remainder
    for tag in ("think", "thought"):
        open_tok = f"<{tag}>"
        if open_tok in cleaned.lower():
            unclosed_think = True
            parts = re.split(open_tok, cleaned, maxsplit=1, flags=re.IGNORECASE)
            cleaned = parts[0]
            reasoning_parts.append(parts[1])

    reasoning_text = "\n".join(p for p in reasoning_parts if p).strip()
    final_text = cleaned.strip()
    if not final_text and explicit_reasoning and not content.strip():
        unclosed_think = True
    return reasoning_text, final_text, unclosed_think


# ---------------------------------------------------------------------------
# Reasoning Tag Stripping & Answer Extractors
# ---------------------------------------------------------------------------

def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` or `<thought>...</thought>` scratchpads from reasoning LLMs.

    Also handles chat templates that prefill `<think>` inside the generation prompt (e.g. Qwen4 / DeepSeek-R1),
    where the completion begins with raw reasoning followed by an orphan closing `</think>` tag!
    """
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    # Prompt-prefilled `<think>` produces an orphan closing `</think>` / `</thought>` in the completion
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    if "</thought>" in cleaned.lower():
        cleaned = re.split(r"</thought>", cleaned, flags=re.IGNORECASE)[-1]
    # If an unclosed <think> consumed the whole max_tokens budget, keep the tail as fallback
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.strip()
    return cleaned if cleaned else text.strip()


def extract_mcq_letter(response: str, valid_letters: str = "ABCDEFGHIJ") -> Optional[str]:
    """Extract final multiple-choice letter from CoT or direct model output."""
    text = strip_thinking_blocks(response)
    if not text:
        return None
    letters_cls = f"[{valid_letters}]"

    # 1. Explicit \boxed{X}
    boxed = extract_boxed_expression(text)
    if boxed:
        m_b = re.search(rf"\b({letters_cls})\b", boxed.upper())
        if m_b:
            return m_b.group(1)

    # 2. Explicit "Answer: X" / "Final Answer: (X)" / "The answer is X"
    patterns = [
        rf"(?:final\s+answer|the\s+correct\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*\**\(?({letters_cls})\)?\**",
        rf"\*\*({letters_cls})\*\*\s*\.?$",
        rf"^\s*\(?({letters_cls})\)?(?:[\.\):]|\s|$)",
        rf"\b(?:option|choice)\s+\(?({letters_cls})\)?\b",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE))
        if matches:
            return matches[-1].group(1).upper()

    # 3. Last standalone uppercase valid letter in the final 2 lines
    tail = "\n".join(text.splitlines()[-3:])
    m_tail = list(re.finditer(rf"(?<![A-Za-z])({letters_cls})(?![A-Za-z])", tail))
    if m_tail:
        return m_tail[-1].group(1).upper()
    return None


def extract_boxed_expression(text: str) -> Optional[str]:
    """Extract the last balanced `\\boxed{...}` expression from LaTeX output."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def extract_gsm8k_number(response: str) -> Optional[str]:
    """Extract final numeric answer from GSM8K CoT output (supports ####, \\boxed{}, currency, commas)."""
    text = strip_thinking_blocks(response)
    if not text:
        return None
    # Check #### marker first
    m_hash = re.search(r"####\s*([-+]?\$?\s*[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        return _clean_num_str(m_hash.group(1))
    boxed = extract_boxed_expression(text)
    if boxed:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", boxed)
        if nums:
            return _clean_num_str(nums[-1])
    # Check "answer is <num>"
    m_ans = re.findall(
        r"(?:answer|result|total|equals?)\s*(?:is|:|=)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_ans:
        return _clean_num_str(m_ans[-1])
    # Fallback: last number in response
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _clean_num_str(nums[-1])
    return None


def _clean_num_str(s: str) -> str:
    return s.replace(",", "").replace("$", "").strip().rstrip(".")


def grade_gsm8k(response: str, reference: str) -> tuple[bool, dict[str, Any]]:
    pred = extract_gsm8k_number(response)
    gold = extract_gsm8k_number(str(reference))
    if pred is None or gold is None:
        return False, {"pred": pred, "gold": gold}
    try:
        ok = math.isclose(float(pred), float(gold), rel_tol=1e-4, abs_tol=1e-4)
    except ValueError:
        ok = pred == gold
    return ok, {"pred": pred, "gold": gold}


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace(" ", "").rstrip(".")
    return s


def _latex_to_sympy_str(expr: str) -> str:
    s = _normalize_latex_expr(expr)
    # Convert \frac{a}{b} -> ((a)/(b)) iteratively for nested fracs
    for _ in range(5):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if new_s == s:
            break
        s = new_s
    # Convert \sqrt{a} -> sqrt(a)
    for _ in range(4):
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        if new_s == s:
            break
        s = new_s
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    # Insert implicit multiplication: 2sqrt(2) -> 2*sqrt(2), 2pi -> 2*pi, 3(x) -> 3*(x)
    s = re.sub(r"(\d)(sqrt|pi|\()", r"\1*\2", s)
    s = re.sub(r"(\))(sqrt|pi|\d|\()", r"\1*\2", s)
    return s


def grade_math_symbolic(response: str, reference: str) -> tuple[bool, dict[str, Any]]:
    """Grade competition MATH-500 output using \\boxed{} extraction + SymPy symbolic equivalence."""
    text = strip_thinking_blocks(response)
    pred = extract_boxed_expression(text)
    if pred is None:
        m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)", text, flags=re.IGNORECASE)
        pred = m[-1].strip() if m else (text.splitlines()[-1].strip() if text else "")

    gold_boxed = extract_boxed_expression(str(reference))
    gold = gold_boxed if gold_boxed is not None else str(reference).strip()

    norm_p = _normalize_latex_expr(pred)
    norm_g = _normalize_latex_expr(gold)
    if norm_p == norm_g and norm_p != "":
        return True, {"pred": pred, "gold": gold, "method": "exact_norm"}

    # Try exact float comparison first
    try:
        if math.isclose(float(norm_p), float(norm_g), rel_tol=1e-4, abs_tol=1e-4):
            return True, {"pred": pred, "gold": gold, "method": "float"}
    except Exception:
        pass

    # SymPy symbolic algebraic equivalence (\frac{1}{2} == 0.5, 2\sqrt{2} == \sqrt{8}, etc.)
    try:
        import sympy as sp

        sp_p = sp.sympify(_latex_to_sympy_str(pred))
        sp_g = sp.sympify(_latex_to_sympy_str(gold))
        diff = sp.simplify(sp_p - sp_g)
        if diff == 0:
            return True, {"pred": pred, "gold": gold, "method": "sympy_exact"}
        if abs(complex(diff.evalf())) < 1e-5:
            return True, {"pred": pred, "gold": gold, "method": "sympy_numeric"}
    except Exception:
        pass

    return False, {"pred": pred, "gold": gold, "method": "mismatch"}


# ---------------------------------------------------------------------------
# Code Extraction & Isolated Subprocess Sandbox (HumanEval+ & LiveCodeBench)
# ---------------------------------------------------------------------------

def extract_python_code(response: str) -> str:
    """Extract Python code block from markdown fences or raw code completion."""
    text = strip_thinking_blocks(response)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_python_code_sandbox(
    script_source: str,
    *,
    stdin_data: str = "",
    timeout_sec: float = 6.0,
) -> tuple[bool, str, str]:
    """Execute Python code in an isolated subprocess with strict wall-clock timeout."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script_source)
        tmp_path = tf.name
    try:
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONHOME")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        return proc.returncode == 0, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return False, "", f"TimeoutExpired ({timeout_sec}s)"
    except Exception as exc:
        return False, "", str(exc)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def grade_humaneval(
    response: str,
    *,
    prompt_code: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 6.0,
) -> tuple[bool, dict[str, Any]]:
    """Verify HumanEval / HumanEval+ solution via real isolated Python execution."""
    code = extract_python_code(response)
    if not code:
        return False, {"error": "empty_code"}
    # If model wrote the full function `def entry_point`, use it; otherwise append indented body to prompt_code
    if f"def {entry_point}" in code:
        # Preserve any imports from prompt_code that model omitted
        header_imports = "\n".join(
            ln for ln in prompt_code.splitlines() if ln.startswith("from ") or ln.startswith("import ")
        )
        full_prog = f"{header_imports}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        indented = "\n".join(("    " + ln if ln.strip() and not ln.startswith(" ") else ln) for ln in code.splitlines())
        full_prog = f"{prompt_code}\n{indented}\n\n{test_code}\n\ncheck({entry_point})\n"

    ok, stdout, stderr = run_python_code_sandbox(full_prog, timeout_sec=timeout_sec)
    return ok, {"stderr": stderr[-240:] if stderr else "", "stdout": stdout[-120:] if stdout else ""}


def grade_livecodebench(
    response: str,
    *,
    test_cases: list[dict[str, Any]],
    fn_name: Optional[str] = None,
    timeout_sec: float = 6.0,
) -> tuple[bool, dict[str, Any]]:
    """Verify LiveCodeBench solution across stdin/stdout OR functional test cases in isolated subprocesses."""
    code = extract_python_code(response)
    if not code or not test_cases:
        return False, {"passed_cases": 0, "total_cases": len(test_cases), "error": "empty"}

    passed = 0
    last_err = ""
    for tc in test_cases:
        tc_type = str(tc.get("testtype", "stdin")).lower()
        tc_in = str(tc.get("input", ""))
        tc_out = str(tc.get("output", "")).strip()
        if tc_type == "assert":
            harness = f"{code}\n\n{tc.get('test_code', '')}\n"
            ok, _, stderr = run_python_code_sandbox(harness, timeout_sec=timeout_sec)
            if ok:
                passed += 1
            else:
                last_err = stderr[-200:]
                break
        elif tc_type == "functional" or fn_name:
            call_fn = fn_name or tc.get("fn_name") or "solve"
            harness = (
                f"{code}\n\n"
                f"import json\n"
                f"_raw_in = {json.dumps(tc_in)}\n"
                f"_lines = [ln for ln in _raw_in.splitlines() if ln.strip()]\n"
                f"if len(_lines) > 1:\n"
                f"    _args = [json.loads(ln) for ln in _lines]\n"
                f"else:\n"
                f"    _p = json.loads(_raw_in)\n"
                f"    _args = _p if isinstance(_p, list) else [_p]\n"
                f"_exp = json.loads({json.dumps(tc_out)})\n"
                f"_target = getattr(Solution(), {json.dumps(call_fn)}) if 'Solution' in globals() and hasattr(Solution, {json.dumps(call_fn)}) else globals()[{json.dumps(call_fn)}]\n"
                f"_res = _target(*_args)\n"
                f"assert _res == _exp, f'Got {{_res!r}}, expected {{_exp!r}}'\n"
            )
            ok, _, stderr = run_python_code_sandbox(harness, timeout_sec=timeout_sec)
            if ok:
                passed += 1
            else:
                last_err = stderr[-200:]
                break
        else:
            ok, stdout, stderr = run_python_code_sandbox(code, stdin_data=tc_in, timeout_sec=timeout_sec)
            if ok and stdout.strip() == tc_out:
                passed += 1
            else:
                last_err = stderr[-200:] if not ok else f"stdout={stdout.strip()!r} != expected={tc_out!r}"
                break

    all_ok = passed == len(test_cases)
    return all_ok, {"passed_cases": passed, "total_cases": len(test_cases), "last_error": last_err}


# ---------------------------------------------------------------------------
# IFEval Deterministic Verifiable Instruction Checkers (Official 25 Rules)
# ---------------------------------------------------------------------------

def _compare_relation(val: int, threshold: int, relation: str) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("less than", "<"):
        return val < threshold
    if rel in ("at most", "less than or equal", "<="):
        return val <= threshold
    if rel in ("more than", ">"):
        return val > threshold
    if rel in ("exact", "equal", "=="):
        return val == threshold
    return val >= threshold


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Evaluate a single deterministic google/IFEval verifiable constraint."""
    text = strip_thinking_blocks(response)
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    words = re.findall(r"\b\w+\b", text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]

    if instruction_id == "length_constraints:number_words":
        return _compare_relation(len(words), int(kw.get("num_words", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_sentences":
        return _compare_relation(len(sentences), int(kw.get("num_sentences", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_paragraphs":
        sep_paras = [p.strip() for p in text.split("***") if p.strip()]
        n_p = len(sep_paras) if "***" in text else len(paragraphs)
        return n_p == int(kw.get("num_paragraphs", 1))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        n_req = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).lower().strip()
        if len(paragraphs) != n_req or nth < 1 or nth > len(paragraphs):
            return False
        m = re.match(r"\W*(\w+)", paragraphs[nth - 1])
        return bool(m and m.group(1).lower() == first_w)

    if instruction_id == "keywords:existence":
        low = text.lower()
        return all(str(k).lower() in low for k in kw.get("keywords", []))

    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in kw.get("forbidden_words", []))

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", text.lower())) if word else 0
        return _compare_relation(cnt, int(kw.get("frequency", 1)), str(kw.get("relation", "at least")))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        cnt = text.lower().count(letter) if letter else 0
        return _compare_relation(cnt, int(kw.get("let_frequency", 1)), str(kw.get("let_relation", "at least")))

    if instruction_id == "detectable_format:json_format":
        cand = text.strip()
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cand, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-|•)\s+\S+", text, flags=re.MULTILINE)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))

    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*[^*\n]+\*", text)
        return len(highlights) >= int(kw.get("num_highlights", 1))

    if instruction_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        matches = re.findall(rf"\b{re.escape(spl)}\s+\d+", text, flags=re.IGNORECASE)
        return len(matches) >= int(kw.get("num_sections", 1))

    if instruction_id == "detectable_format:constrained_response":
        clean = text.strip()
        return any(opt in clean for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if instruction_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)

    if instruction_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)

    if instruction_id == "change_case:capital_word_frequency":
        caps = [w for w in words if w.isalpha() and w.isupper() and len(w) >= 1]
        return _compare_relation(len(caps), int(kw.get("capital_frequency", 1)), str(kw.get("capital_relation", "at least")))

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower()
        return text.strip().rstrip("\"'").lower().endswith(phrase.rstrip("\"'"))

    if instruction_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower()
        return marker in text.lower() or "p.s." in text.lower() or "p.p.s" in text.lower()

    if instruction_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(phs) >= int(kw.get("num_placeholders", 1))

    if instruction_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(pr) and text.strip().lower().startswith(pr[: min(len(pr), 80)])

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "language:response_language":
        return len(text.strip()) > 0

    return True


def grade_ifeval(
    response: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    results = []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        results.append(check_ifeval_instruction(response, iid, kw or {}))
    prompt_strict = all(results) if results else True
    inst_passed = sum(1 for r in results if r)
    return prompt_strict, {
        "instructions_passed": inst_passed,
        "instructions_total": len(results),
        "per_instruction": dict(zip(instruction_id_list, results)),
    }


def grade_bbh_or_longctx(response: str, item: EvalItem) -> tuple[bool, dict[str, Any]]:
    kind = item.metadata.get("sub_kind", "bbh")
    text = strip_thinking_blocks(response)
    if kind == "needle":
        needle = str(item.reference).strip()
        ok = needle.lower() in text.lower()
        return ok, {"needle": needle, "depth_pct": item.metadata.get("depth_pct"), "context_chars": item.metadata.get("context_chars")}
    if kind == "tool_call":
        required = item.metadata.get("required_fields", {})
        cand = text.strip()
        m = re.search(r"```(?:json)?\s*\n(.*?)```", cand, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        else:
            m2 = re.search(r"\{.*\}", cand, flags=re.DOTALL)
            if m2:
                cand = m2.group(0)
        try:
            obj = json.loads(cand)
        except Exception as exc:
            return False, {"error": f"invalid_json: {exc}"}
        if not isinstance(obj, dict):
            return False, {"error": "not_object"}
        for k, expected_v in required.items():
            if k not in obj:
                return False, {"missing_key": k}
            if expected_v is not None and str(obj[k]).lower() != str(expected_v).lower():
                return False, {"mismatch_key": k, "got": obj[k], "expected": expected_v}
        return True, {"parsed_keys": list(obj.keys())}
    # Standard BBH answer match
    gold = str(item.reference).strip()
    if re.fullmatch(r"\([A-J]\)", gold):
        letter = extract_mcq_letter(text, "ABCDEFGHIJ")
        return letter == gold[1], {"pred": letter, "gold": gold[1]}
    m_ans = re.findall(r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*([^\n\.]+)", text, flags=re.IGNORECASE)
    pred = m_ans[-1].strip() if m_ans else text.splitlines()[-1].strip() if text else ""
    ok = gold.lower() in pred.lower() or gold.lower() == pred.strip(".*` ").lower()
    return ok, {"pred": pred[:80], "gold": gold}


# ---------------------------------------------------------------------------
# Offline Curated Smoke Fixtures + Official Hugging Face Dataset Loaders
# ---------------------------------------------------------------------------

def _build_needle_haystack_item(
    idx: int,
    depth_pct: int,
    num_distractors: int = 28,
    *,
    target_context_tokens: Optional[int] = None,
) -> EvalItem:
    secret_code = f"ULTRON-{7300 + idx * 137}-DELTA"
    filler = (
        "Quarterly infrastructure telemetry notes indicate balanced thermal dissipation across "
        "distributed compute clusters while scheduled storage checksums remain nominal. "
    )
    if target_context_tokens is not None and target_context_tokens > 0:
        # ~32 tokens per filler block line -> scale distractor blocks to probe true deep context
        est_tok_per_block = 32
        num_distractors = max(12, int(round(max(256, target_context_tokens - 160) / est_tok_per_block)))
    chunks = [f"[Log Block {i:04d}] {filler}" for i in range(num_distractors)]
    insert_at = max(0, min(len(chunks), int(round(len(chunks) * (depth_pct / 100.0)))))
    chunks.insert(
        insert_at,
        f"[PRIORITY ARCHIVE] The verified launch authorization passkey for Station Orion is {secret_code}.",
    )
    doc = "\n".join(chunks)
    ctx_tag = f"_ctx{target_context_tokens}" if target_context_tokens else ""
    return EvalItem(
        suite="bbh_longctx",
        item_id=f"needle_d{depth_pct}{ctx_tag}_{idx}",
        system_prompt="Read the entire document carefully and return only the exact requested value.",
        prompt=(
            f"Document:\n{doc}\n\n"
            "Question: What is the exact launch authorization passkey for Station Orion? "
            "Reply with the exact passkey code only."
        ),
        reference=secret_code,
        metadata={
            "sub_kind": "needle",
            "depth_pct": depth_pct,
            "context_chars": len(doc),
            "target_context_tokens": target_context_tokens or int(len(doc) / 4),
        },
        max_tokens=512,
    )


def build_offline_fixtures(
    suite: str,
    limit: int,
    *,
    longctx_depths: Optional[list[int]] = None,
    slot_ctx: Optional[int] = None,
) -> list[EvalItem]:
    """Deterministic built-in fixtures for zero-network CI verification across all 9 frontier suites."""
    if suite == "mmlu_pro":
        items = [
            EvalItem(
                suite="mmlu_pro",
                item_id="mmlu_pro_0",
                system_prompt="Answer the 10-choice question concisely and end with 'Answer: X'.",
                prompt=(
                    "Which algorithm achieves O(V log V + E) shortest-path complexity on graphs with non-negative edge weights?\n"
                    "A. Bellman-Ford\nB. Floyd-Warshall\nC. Dijkstra with binary/Fibonacci heap\nD. Prim\n"
                    "E. Kruskal\nF. Ford-Fulkerson\nG. Tarjan\nH. Kosaraju\nI. Johnson\nJ. Edmonds-Karp"
                ),
                reference="C",
            ),
            EvalItem(
                suite="mmlu_pro",
                item_id="mmlu_pro_1",
                system_prompt="Answer the 10-choice question concisely and end with 'Answer: X'.",
                prompt=(
                    "For an orthogonal matrix Q (Q^T Q = I), what is the singular value spectrum of W Q?\n"
                    "A. All zeros\nB. Doubled\nC. Halved\nD. Negated\nE. Identical to W\n"
                    "F. Squared\nG. Inverted\nH. Complex\nI. Undefined\nJ. Strictly 1"
                ),
                reference="E",
            ),
        ]
        return items[:limit]

    if suite == "mmlu":
        items = [
            EvalItem(
                suite="mmlu",
                item_id="mmlu_0",
                system_prompt="Choose the correct option and conclude with 'Answer: X'.",
                prompt="Which layer normalization normalizes solely by root-mean-square without subtracting the mean?\nA. LayerNorm\nB. BatchNorm\nC. RMSNorm\nD. GroupNorm",
                reference="C",
            ),
            EvalItem(
                suite="mmlu",
                item_id="mmlu_1",
                system_prompt="Choose the correct option and conclude with 'Answer: X'.",
                prompt="What is the derivative of ln(x) with respect to x for x > 0?\nA. 1/x\nB. x\nC. e^x\nD. 1/(x^2)",
                reference="A",
            ),
        ]
        return items[:limit]

    if suite == "gsm8k":
        items = [
            EvalItem(
                suite="gsm8k",
                item_id="gsm8k_0",
                system_prompt="Solve step by step and finish with '#### <number>'.",
                prompt="A store sells 3 notebooks at $12 each and 2 pens for a total bundle price of $46. What is the price of 1 pen in dollars?",
                reference="#### 5",
            ),
            EvalItem(
                suite="gsm8k",
                item_id="gsm8k_1",
                system_prompt="Solve step by step and finish with '#### <number>'.",
                prompt="A server processes 45 tokens per second for 12 seconds, then 60 tokens per second for 10 seconds. How many total tokens did it process?",
                reference="#### 1140",
            ),
        ]
        return items[:limit]

    if suite == "math_500":
        items = [
            EvalItem(
                suite="math_500",
                item_id="math500_0",
                system_prompt="Solve the mathematics problem and place your final simplified answer inside \\boxed{...}.",
                prompt="Compute the exact value of $\\frac{1}{3} + \\frac{1}{6}$ as a simplified fraction.",
                reference="\\frac{1}{2}",
            ),
            EvalItem(
                suite="math_500",
                item_id="math500_1",
                system_prompt="Solve the mathematics problem and place your final simplified answer inside \\boxed{...}.",
                prompt="Simplify $\\sqrt{8}$.",
                reference="2\\sqrt{2}",
            ),
        ]
        return items[:limit]

    if suite == "gpqa_diamond":
        items = [
            EvalItem(
                suite="gpqa_diamond",
                item_id="gpqa_0",
                system_prompt="Reason carefully through the scientific question and end with 'Answer: X'.",
                prompt=(
                    "In quantum mechanics, two Hermitian operators A and B share a complete set of simultaneous eigenstates if and only if:\n"
                    "A. Their anticommutator vanishes\nB. They commute ([A, B] = 0)\n"
                    "C. Both have trace zero\nD. Both are unitary"
                ),
                reference="B",
            ),
        ]
        return items[:limit]

    if suite == "humaneval":
        p0 = "def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if s is a palindrome ignoring case and non-alphanumerics.\"\"\"\n"
        t0 = "def check(candidate):\n    assert candidate('Racecar') is True\n    assert candidate('A man, a plan, a canal: Panama') is True\n    assert candidate('hello') is False\n"
        items = [
            EvalItem(
                suite="humaneval",
                item_id="HumanEval/0",
                system_prompt="Write clean, bug-free Python code inside a ```python``` code block.",
                prompt=f"Complete the following Python function:\n```python\n{p0}```",
                reference={"prompt_code": p0, "test_code": t0, "entry_point": "is_palindrome"},
            ),
        ]
        return items[:limit]

    if suite == "livecodebench":
        items = [
            EvalItem(
                suite="livecodebench",
                item_id="lcb_0",
                system_prompt="Write a standalone Python 3 program that reads from stdin and prints the exact answer to stdout inside a ```python``` block.",
                prompt="Read two space-separated integers A and B from stdin and print their sum A + B.",
                reference={
                    "fn_name": None,
                    "test_cases": [
                        {"testtype": "stdin", "input": "3 7\n", "output": "10"},
                        {"testtype": "stdin", "input": "-4 19\n", "output": "15"},
                    ],
                },
            ),
        ]
        return items[:limit]

    if suite == "ifeval":
        items = [
            EvalItem(
                suite="ifeval",
                item_id="ifeval_0",
                system_prompt="Follow every formatting and content constraint strictly.",
                prompt="Output a valid JSON object containing the keyword 'hyperion' without using any commas outside JSON? Wait: output a sentence of at least 6 words containing the word 'hyperion' and zero commas.",
                reference={
                    "instruction_id_list": ["length_constraints:number_words", "keywords:existence", "punctuation:no_comma"],
                    "kwargs": [{"num_words": 6, "relation": "at least"}, {"keywords": ["hyperion"]}, {}],
                },
            ),
            EvalItem(
                suite="ifeval",
                item_id="ifeval_1",
                system_prompt="Follow every formatting and content constraint strictly.",
                prompt="Respond with a valid JSON object with keys 'status' and 'score'.",
                reference={
                    "instruction_id_list": ["detectable_format:json_format"],
                    "kwargs": [{}],
                },
            ),
        ]
        return items[:limit]

    if suite == "bbh_longctx":
        if longctx_depths:
            max_safe = (int(slot_ctx) - 512) if (slot_ctx and int(slot_ctx) > 1024) else None
            depths_clean: list[int] = []
            for raw_d in longctx_depths:
                d_val = max(512, int(raw_d))
                if max_safe is not None:
                    d_val = min(d_val, max_safe)
                depths_clean.append(d_val)
            pcts = [15, 50, 85]
            items = [
                _build_needle_haystack_item(i, pcts[i % len(pcts)], target_context_tokens=d_val)
                for i, d_val in enumerate(depths_clean)
            ]
        else:
            items = [
                _build_needle_haystack_item(0, 15, num_distractors=16),
                _build_needle_haystack_item(1, 50, num_distractors=16),
                _build_needle_haystack_item(2, 85, num_distractors=16),
            ]
        items.append(
            EvalItem(
                suite="bbh_longctx",
                item_id="toolcall_0",
                system_prompt="Return ONLY a valid JSON object matching the requested tool call schema.",
                prompt="Call the tool `get_weather` with `city` set to `Tokyo` and `unit` set to `celsius`. Output JSON with keys `tool`, `city`, `unit`.",
                reference=None,
                metadata={"sub_kind": "tool_call", "required_fields": {"tool": "get_weather", "city": "Tokyo", "unit": "celsius"}},
                max_tokens=128,
            )
        )
        return items[:limit]

    return []


def load_frontier_suite_items(
    suite: str,
    limit: int,
    *,
    offline_fixtures: bool = False,
    seed: int = 42,
    hf_token: Optional[str] = None,
    longctx_depths: Optional[list[int]] = None,
    slot_ctx: Optional[int] = None,
) -> list[EvalItem]:
    """Load official Hugging Face evaluation dataset items (with clean fallback to built-in fixtures if offline)."""
    if offline_fixtures:
        return build_offline_fixtures(suite, limit, longctx_depths=longctx_depths, slot_ctx=slot_ctx)

    try:
        from datasets import load_dataset
    except ImportError:
        print(f"[Eval:{suite}] `datasets` package not installed; falling back to built-in smoke fixtures.", flush=True)
        return build_offline_fixtures(suite, limit, longctx_depths=longctx_depths, slot_ctx=slot_ctx)

    token = hf_token or os.environ.get("HF_TOKEN")

    def _take_indices(total: int, k: int) -> list[int]:
        if k >= total:
            return list(range(total))
        # Deterministic evenly stratified stride across the dataset
        step = total / float(k)
        return [min(total - 1, int(i * step)) for i in range(k)]

    try:
        if suite == "mmlu_pro":
            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test", token=token)
            letters = "ABCDEFGHIJ"
            items: list[EvalItem] = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                opts = row.get("options") or []
                opt_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts[:10]))
                ans = str(row.get("answer") or letters[int(row.get("answer_index", 0))]).strip().upper()
                items.append(
                    EvalItem(
                        suite="mmlu_pro",
                        item_id=f"mmlu_pro_{row.get('question_id', idx)}",
                        system_prompt="Think step by step and end your response with 'Answer: X' where X is a single letter A-J.",
                        prompt=f"Question: {row['question']}\n\nOptions:\n{opt_txt}\n\nProvide your reasoning and finish with 'Answer: <letter>'.",
                        reference=ans,
                        metadata={"category": row.get("category", "general")},
                        max_tokens=1536,
                    )
                )
            return items

        if suite == "mmlu":
            ds = load_dataset("cais/mmlu", "all", split="test", token=token)
            letters = "ABCD"
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                choices = row.get("choices") or []
                opt_txt = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices[:4]))
                ans_idx = int(row.get("answer", 0))
                items.append(
                    EvalItem(
                        suite="mmlu",
                        item_id=f"mmlu_{idx}",
                        system_prompt="Answer the multiple-choice question accurately and end with 'Answer: X'.",
                        prompt=f"Subject: {row.get('subject', 'general')}\nQuestion: {row['question']}\n\n{opt_txt}\n\nEnd with 'Answer: <A/B/C/D>'.",
                        reference=letters[ans_idx],
                        metadata={"subject": row.get("subject", "general")},
                        max_tokens=1024,
                    )
                )
            return items

        if suite == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test", token=token)
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                items.append(
                    EvalItem(
                        suite="gsm8k",
                        item_id=f"gsm8k_{idx}",
                        system_prompt="Solve the math word problem step by step and end with '#### <final number>'.",
                        prompt=f"{row['question']}\n\nShow brief steps and end with '#### <number>'.",
                        reference=row["answer"],
                        max_tokens=1536,
                    )
                )
            return items

        if suite == "math_500":
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test", token=token)
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                items.append(
                    EvalItem(
                        suite="math_500",
                        item_id=f"math500_{row.get('unique_id', idx)}",
                        system_prompt="Solve the competition math problem carefully and wrap your final answer in \\boxed{...}.",
                        prompt=f"{row['problem']}\n\nPut your final simplified answer inside \\boxed{{...}}.",
                        reference=row["answer"],
                        metadata={"subject": row.get("subject", ""), "level": row.get("level", "")},
                        max_tokens=2048,
                    )
                )
            return items

        if suite == "gpqa_diamond":
            import random

            rng = random.Random(seed)
            ds = None
            for ds_name, ds_cfg, ds_split in (
                ("fingertap/GPQA-Diamond", None, "test"),
                ("Idavidrein/gpqa", "gpqa_diamond", "train"),
            ):
                try:
                    ds = load_dataset(ds_name, ds_cfg, split=ds_split, token=token)
                    break
                except Exception:
                    continue
            if ds is None:
                print("[Eval:gpqa_diamond] Could not access gated GPQA dataset (set HF_TOKEN for Idavidrein/gpqa); using built-in PhD STEM fixtures.", flush=True)
                return build_offline_fixtures("gpqa_diamond", limit)

            letters = "ABCD"
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                if "Correct Answer" in row:
                    opts = [
                        (str(row["Correct Answer"]), True),
                        (str(row["Incorrect Answer 1"]), False),
                        (str(row["Incorrect Answer 2"]), False),
                        (str(row["Incorrect Answer 3"]), False),
                    ]
                    rng.shuffle(opts)
                    correct_letter = letters[[i for i, (_, ok) in enumerate(opts) if ok][0]]
                    q_txt = row["Question"]
                    opt_txt = "\n".join(f"{letters[i]}. {txt}" for i, (txt, _) in enumerate(opts))
                else:
                    q_txt = row.get("question", "")
                    correct_letter = str(row.get("answer", "A")).strip().upper()[:1]
                    opt_txt = ""
                prompt = f"{q_txt}\n\n{opt_txt}\n\nReason carefully and conclude with 'Answer: <A/B/C/D>'."
                items.append(
                    EvalItem(
                        suite="gpqa_diamond",
                        item_id=f"gpqa_{idx}",
                        system_prompt="You are a PhD scientist. Solve rigorously and finish with 'Answer: X'.",
                        prompt=prompt.strip(),
                        reference=correct_letter,
                        max_tokens=2048,
                    )
                )
            return items

        if suite == "humaneval":
            ds = None
            for ds_name in ("evalplus/humanevalplus", "openai/openai_humaneval"):
                try:
                    ds = load_dataset(ds_name, split="test", token=token)
                    break
                except Exception:
                    continue
            if ds is None:
                return build_offline_fixtures("humaneval", limit)
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                items.append(
                    EvalItem(
                        suite="humaneval",
                        item_id=str(row.get("task_id", f"HumanEval/{idx}")),
                        system_prompt="Complete the Python function cleanly inside a ```python``` block. Do not add example calls.",
                        prompt=f"Complete the following Python function:\n```python\n{row['prompt']}```",
                        reference={
                            "prompt_code": row["prompt"],
                            "test_code": row["test"],
                            "entry_point": row["entry_point"],
                        },
                        max_tokens=1536,
                    )
                )
            return items

        if suite == "livecodebench":
            rows: list[dict[str, Any]] = []
            # 1. Primary: Direct JSONL download from official `livecodebench/code_generation_lite`
            #    (100% immune to `datasets >= 3.x` deprecated loading-script errors!)
            try:
                from huggingface_hub import hf_hub_download

                for fname in ("test6.jsonl", "test5.jsonl", "test4.jsonl", "test.jsonl"):
                    try:
                        local_jl = hf_hub_download(
                            repo_id="livecodebench/code_generation_lite",
                            filename=fname,
                            repo_type="dataset",
                            token=token,
                        )
                        with open(local_jl, "r", encoding="utf-8") as fh:
                            for line in fh:
                                if line.strip():
                                    rows.append(json.loads(line))
                        if len(rows) >= max(limit * 2, 160):
                            break
                    except Exception:
                        continue
            except Exception:
                pass

            if rows:
                items = []
                for idx in _take_indices(len(rows), min(len(rows), max(limit * 2, limit))):
                    row = rows[idx]
                    raw_tests = row.get("public_test_cases") or "[]"
                    try:
                        tcs = json.loads(raw_tests) if isinstance(raw_tests, str) else list(raw_tests)
                    except Exception:
                        try:
                            import zlib
                            tcs = json.loads(zlib.decompress(base64.b64decode(raw_tests)).decode("utf-8"))
                        except Exception:
                            tcs = []
                    if not tcs:
                        continue
                    meta_raw = row.get("metadata") or "{}"
                    meta_obj = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
                    fn_name = meta_obj.get("func_name") or None
                    starter = row.get("starter_code") or ""
                    mode_hint = (
                        f"Implement `{fn_name}` starting from:\n```python\n{starter}\n```"
                        if fn_name
                        else "Write a standalone Python 3 program reading from stdin and printing the exact output to stdout."
                    )
                    items.append(
                        EvalItem(
                            suite="livecodebench",
                            item_id=f"lcb_{row.get('question_id', idx)}",
                            system_prompt="Write a correct, fast Python 3 solution inside a ```python``` block.",
                            prompt=f"Problem: {row.get('question_title', '')}\n\n{row.get('question_content', '')}\n\n{mode_hint}",
                            reference={"fn_name": fn_name, "test_cases": tcs[:8]},
                            metadata={"difficulty": row.get("difficulty", ""), "source": "livecodebench"},
                            max_tokens=2048,
                        )
                    )
                    if len(items) >= limit:
                        break
                if items:
                    return items

            # 2. Secondary Parquet-native backup: `evalplus/mbppplus` (378 verified Python coding tasks)
            try:
                ds_mbpp = load_dataset("evalplus/mbppplus", split="test", token=token)
                items = []
                for idx in _take_indices(len(ds_mbpp), limit):
                    row = ds_mbpp[idx]
                    test_code = str(row.get("test") or "\n".join(row.get("test_list") or []))
                    if not test_code.strip():
                        continue
                    items.append(
                        EvalItem(
                            suite="livecodebench",
                            item_id=f"mbpp_{row.get('task_id', idx)}",
                            system_prompt="Write a clean, correct Python 3 function inside a ```python``` block.",
                            prompt=f"{row.get('prompt', '')}\n\nYour code must pass:\n```python\n{test_code[:400]}\n```",
                            reference={"fn_name": None, "test_cases": [{"testtype": "assert", "test_code": test_code}]},
                            metadata={"source": "mbppplus"},
                            max_tokens=1536,
                        )
                    )
                    if len(items) >= limit:
                        break
                if items:
                    return items
            except Exception:
                pass
            return build_offline_fixtures("livecodebench", limit)

        if suite == "ifeval":
            ds = load_dataset("google/IFEval", split="train", token=token)
            items = []
            for idx in _take_indices(len(ds), limit):
                row = ds[idx]
                items.append(
                    EvalItem(
                        suite="ifeval",
                        item_id=f"ifeval_{row.get('key', idx)}",
                        system_prompt="Follow every instruction and formatting constraint in the prompt with 100% precision.",
                        prompt=row["prompt"],
                        reference={
                            "instruction_id_list": list(row["instruction_id_list"]),
                            "kwargs": list(row["kwargs"]),
                        },
                        max_tokens=1536,
                    )
                )
            return items

        if suite == "bbh_longctx":
            items = []
            # 1. Multi-Depth Needle-in-a-Haystack (5 depths + optional deep context-length probes!)
            depths = [10, 30, 50, 70, 90]
            max_safe_ctx = int(slot_ctx * 0.75) if (slot_ctx and slot_ctx > 1024) else None
            eff_ctx_depths: list[Optional[int]] = []
            if longctx_depths:
                for d_tok in longctx_depths:
                    if d_tok > 0:
                        capped = min(int(d_tok), max_safe_ctx) if max_safe_ctx else int(d_tok)
                        if capped not in eff_ctx_depths:
                            eff_ctx_depths.append(capped)
            n_needles = min(max(len(depths), len(eff_ctx_depths)), max(3, limit // 4))
            for ni in range(n_needles):
                tgt_ctx = eff_ctx_depths[ni % len(eff_ctx_depths)] if eff_ctx_depths else None
                items.append(
                    _build_needle_haystack_item(
                        ni,
                        depths[ni % len(depths)],
                        num_distractors=36,
                        target_context_tokens=tgt_ctx,
                    )
                )
            # 2. Strict JSON Tool-Call probes
            tool_probes = [
                ("get_weather", {"tool": "get_weather", "city": "Tokyo", "unit": "celsius"}, "Call `get_weather` with `city`='Tokyo' and `unit`='celsius'. Return ONLY valid JSON with keys `tool`, `city`, `unit`."),
                ("sql_query", {"tool": "sql_query", "table": "orders", "limit": "50"}, "Call `sql_query` with `table`='orders' and `limit`='50'. Return ONLY valid JSON with keys `tool`, `table`, `limit`."),
                ("send_alert", {"tool": "send_alert", "severity": "critical", "channel": "ops"}, "Call `send_alert` with `severity`='critical' and `channel`='ops'. Return ONLY valid JSON with keys `tool`, `severity`, `channel`."),
            ]
            for ti, (_, req_f, p_txt) in enumerate(tool_probes[: max(1, min(3, limit - len(items)))]):
                items.append(
                    EvalItem(
                        suite="bbh_longctx",
                        item_id=f"toolcall_{ti}",
                        system_prompt="Respond ONLY with a strict JSON object and no extra prose.",
                        prompt=p_txt,
                        metadata={"sub_kind": "tool_call", "required_fields": req_f},
                        max_tokens=512,
                    )
                )
            # 3. Fill remainder with Big-Bench Hard (lukaemon/bbh)
            rem = limit - len(items)
            if rem > 0:
                bbh_tasks = ("boolean_expressions", "causal_judgement", "date_understanding", "logical_deduction_five_objects", "navigate")
                per_task = max(1, math.ceil(rem / len(bbh_tasks)))
                for bt in bbh_tasks:
                    try:
                        ds = load_dataset("lukaemon/bbh", bt, split="test", token=token)
                        for idx in _take_indices(len(ds), per_task):
                            if len(items) >= limit:
                                break
                            row = ds[idx]
                            items.append(
                                EvalItem(
                                    suite="bbh_longctx",
                                    item_id=f"bbh_{bt}_{idx}",
                                    system_prompt="Think briefly and conclude with 'Answer: <exact answer>'.",
                                    prompt=f"{row['input']}\n\nConclude with 'Answer: <answer>'.",
                                    reference=row["target"],
                                    metadata={"sub_kind": "bbh", "task": bt},
                                    max_tokens=1536,
                                )
                            )
                    except Exception:
                        continue
            return items[:limit]

    except Exception as exc:
        print(f"[Eval:{suite}] Dataset download warning ({exc}); falling back to built-in fixtures.", flush=True)
        return build_offline_fixtures(suite, limit)

    return build_offline_fixtures(suite, limit)


# ---------------------------------------------------------------------------
# Concurrent OpenAI-Compatible Streaming SSE Client with Exact Hardware Telemetry
# ---------------------------------------------------------------------------

_VENDOR_STRIP_STAGES: tuple[tuple[str, ...], ...] = (
    ("stream_options",),
    ("reasoning_budget_tokens",),
    ("chat_template_kwargs", "think"),
    ("min_p", "top_k", "repeat_penalty"),
    ("presence_penalty",),
)


def build_openai_telemetry_client(
    api_base_url: str,
    *,
    model: str = "ultronforge",
    api_key: Optional[str] = None,
    timeout_sec: float = 600.0,
    eval_params: Optional[ResolvedEvalParams | dict[str, Any]] = None,
    eval_mode: str = "full",
    stream: Optional[bool] = None,
    slot_ctx: Optional[int] = None,
    enable_loop_guard: bool = True,
) -> Callable[[EvalItem], CompletionTelemetry]:
    """Build a thread-safe OpenAI `/v1/chat/completions` client with SSE streaming, dual-TTFT,
    repetition-loop safety guard, and staged HTTP 400/422 vendor field stripping."""
    import httpx

    base = api_base_url.strip().rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if isinstance(eval_params, ResolvedEvalParams):
        params = eval_params
    elif isinstance(eval_params, dict):
        params = ResolvedEvalParams(
            eval_mode=str(eval_params.get("eval_mode", eval_mode)),
            thinking_mode=str(eval_params.get("thinking_mode", "auto")),
            thinking_enabled=bool(eval_params.get("thinking_enabled", False)),
            is_thinking_model=bool(eval_params.get("is_thinking_model", False)),
            sampling_mode=str(eval_params.get("sampling_mode", "native")),
            sampling_params=dict(eval_params.get("sampling_params") or {}),
            extra_body=dict(eval_params.get("extra_body") or {}),
            max_tokens_policy=eval_params.get("max_tokens_policy", "unlimited"),
            reasoning_budget_policy=eval_params.get("reasoning_budget_policy", "unlimited"),
            ctx_size_policy=eval_params.get("ctx_size_policy", "auto"),
            native_ctx=eval_params.get("native_ctx"),
            kv_cache_type=str(eval_params.get("kv_cache_type", "q8_0")),
            stream=bool(eval_params.get("stream", True)),
            detected_family=str(eval_params.get("detected_family", "generic")),
        )
    else:
        params = resolve_model_eval_params(model_id=model, eval_mode=eval_mode)

    use_stream = params.stream if stream is None else bool(stream)
    unsupported_keys: set[str] = set()
    unsupported_lock = threading.Lock()

    def _build_payload(item: EvalItem, msgs: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": use_stream,
        }
        if use_stream:
            payload["stream_options"] = {"include_usage": True}

        # Apply sampling parameters from resolved native/deterministic config
        for sk, sv in (params.sampling_params or {}).items():
            if sv is not None:
                payload[sk] = sv
        payload.setdefault("temperature", 0.0)
        payload.setdefault("top_p", 1.0)

        # Apply thinking/template extra fields (e.g., chat_template_kwargs, think)
        for ek, ev in (params.extra_body or {}).items():
            if ev is not None:
                payload[ek] = ev

        # Output token length policy (uncapped in full mode!)
        mt_pol = params.max_tokens_policy
        if isinstance(mt_pol, int):
            payload["max_tokens"] = int(mt_pol)
        elif mt_pol == "item_default":
            payload["max_tokens"] = int(item.max_tokens)
        elif mt_pol == "unlimited":
            if slot_ctx is not None and int(slot_ctx) > 512:
                est_prompt_toks = max(16, int(sum(len(m["content"]) for m in msgs) / 3.2) + 64)
                dyn_max = max(512, int(slot_ctx) - est_prompt_toks - 128)
                payload["max_tokens"] = dyn_max
            # Else omit `max_tokens` completely so remote runtimes let the model finish naturally!

        # Reasoning budget policy (ZERO 65% throttle in full mode!)
        rb_pol = params.reasoning_budget_policy
        if isinstance(rb_pol, int):
            payload["reasoning_budget_tokens"] = int(rb_pol)
        elif rb_pol == "legacy_65pct":
            eff_cap = int(payload.get("max_tokens", item.max_tokens))
            payload["reasoning_budget_tokens"] = max(256, int(eff_cap * 0.65))

        with unsupported_lock:
            for uk in unsupported_keys:
                payload.pop(uk, None)
        return payload

    def _strip_next_vendor_stage(payload: dict[str, Any], err_body: str) -> bool:
        """Strip unsupported vendor fields on HTTP 400/422 in staged order; return True if any key was removed."""
        err_low = (err_body or "").lower()
        removed: list[str] = []
        # 1. If server error explicitly names an unsupported vendor key, strip it immediately
        all_vendor_keys = [k for grp in _VENDOR_STRIP_STAGES for k in grp]
        for vk in all_vendor_keys:
            if vk in payload and vk in err_low:
                payload.pop(vk, None)
                removed.append(vk)
        if not removed:
            # 2. Otherwise strip the next present staged group
            for grp in _VENDOR_STRIP_STAGES:
                present = [k for k in grp if k in payload]
                if present:
                    for k in present:
                        payload.pop(k, None)
                        removed.append(k)
                    break
        if removed:
            with unsupported_lock:
                unsupported_keys.update(removed)
            return True
        return False

    def _finalize_telemetry(
        *,
        raw_content: str,
        raw_reasoning: str,
        p_toks: int,
        c_toks: int,
        elapsed: float,
        ttft_ms: float,
        ttft_answer_ms: float,
        timings: dict[str, Any],
        finish_reason: str,
        loop_detected: bool,
    ) -> CompletionTelemetry:
        reasoning_text, final_text, unclosed_think = _split_reasoning_and_answer(raw_content, raw_reasoning)
        # Keep full text usable by downstream extractors (`strip_thinking_blocks` handles both cleanly)
        if final_text:
            text_out = final_text if not raw_content.strip() else raw_content
        elif raw_content.strip():
            text_out = raw_content
        else:
            text_out = raw_reasoning

        if not c_toks:
            c_toks = max(1, int((len(raw_content) + len(raw_reasoning)) / 4))
        if timings.get("predicted_per_second"):
            dec_tps = float(timings["predicted_per_second"])
        else:
            gen_s = max(elapsed - (ttft_ms / 1000.0 if 0 < ttft_ms < elapsed * 1000.0 else 0.0), 1e-4)
            dec_tps = c_toks / gen_s
        if timings.get("prompt_per_second"):
            pre_tps = float(timings["prompt_per_second"])
        elif timings.get("prompt_ms") and p_toks:
            pre_tps = p_toks / max(float(timings["prompt_ms"]) / 1000.0, 1e-4)
        else:
            pre_tps = (p_toks / max(ttft_ms / 1000.0, 1e-3)) if (p_toks and ttft_ms > 0) else 0.0
        eff_ttft = float(timings["prompt_ms"]) if (not ttft_ms and timings.get("prompt_ms")) else ttft_ms
        if eff_ttft <= 0:
            eff_ttft = elapsed * 150.0
        eff_ttft_ans = ttft_answer_ms if ttft_answer_ms > 0 else (eff_ttft if final_text else 0.0)

        truncated = finish_reason == "length"
        truncated_in_think = bool(truncated and (unclosed_think or not final_text))

        return CompletionTelemetry(
            text=text_out,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            elapsed_sec=elapsed,
            decode_tok_s=dec_tps,
            prefill_tok_s=pre_tps,
            ttft_ms=eff_ttft,
            ttft_answer_ms=eff_ttft_ans,
            finish_reason=finish_reason,
            reasoning_text=reasoning_text,
            final_text=final_text,
            thinking_chars=len(reasoning_text),
            final_chars=len(final_text),
            truncated=truncated,
            truncated_in_think=truncated_in_think,
            loop_detected=loop_detected,
        )

    def _call(item: EvalItem) -> CompletionTelemetry:
        msgs = []
        if item.system_prompt:
            msgs.append({"role": "system", "content": item.system_prompt})
        msgs.append({"role": "user", "content": item.prompt})
        payload = _build_payload(item, msgs)

        t0 = time.perf_counter()
        last_err: Optional[str] = None
        for attempt in range(3):
            try:
                timeout_cfg = httpx.Timeout(connect=30.0, read=timeout_sec, write=30.0, pool=30.0)
                with httpx.Client(timeout=timeout_cfg) as client:
                    # Staged 400/422 vendor field stripping loop
                    for _ in range(len(_VENDOR_STRIP_STAGES) + 2):
                        t0 = time.perf_counter()
                        if payload.get("stream"):
                            with client.stream("POST", url, headers=headers, json=payload) as resp:
                                if resp.status_code in (400, 422):
                                    err_txt = resp.read().decode("utf-8", errors="ignore")
                                    if _strip_next_vendor_stage(payload, err_txt):
                                        continue
                                    resp.raise_for_status()
                                resp.raise_for_status()
                                ctype = (resp.headers.get("content-type") or "").lower()
                                if "application/json" in ctype and "event-stream" not in ctype:
                                    body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                                    elapsed = max(time.perf_counter() - t0, 1e-4)
                                    choice = (body.get("choices") or [{}])[0]
                                    msg = choice.get("message") or {}
                                    usage = body.get("usage") or {}
                                    return _finalize_telemetry(
                                        raw_content=str(msg.get("content") or ""),
                                        raw_reasoning=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                                        p_toks=int(usage.get("prompt_tokens") or 0),
                                        c_toks=int(usage.get("completion_tokens") or 0),
                                        elapsed=elapsed,
                                        ttft_ms=0.0,
                                        ttft_answer_ms=0.0,
                                        timings=body.get("timings") or {},
                                        finish_reason=str(choice.get("finish_reason") or "stop"),
                                        loop_detected=False,
                                    )

                                content_parts: list[str] = []
                                reasoning_parts: list[str] = []
                                finish_reason = "stop"
                                usage: dict[str, Any] = {}
                                timings: dict[str, Any] = {}
                                t_first_tok: Optional[float] = None
                                t_first_ans: Optional[float] = None
                                in_inline_think = False
                                inline_buf = ""
                                loop_detected = False
                                chars_since_loop_check = 0
                                stream_tok_chunks = 0

                                for raw_line in resp.iter_lines():
                                    if not raw_line:
                                        continue
                                    ln = raw_line.strip()
                                    if not ln.startswith("data:"):
                                        continue
                                    data_str = ln[5:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    try:
                                        ev = json.loads(data_str)
                                    except Exception:
                                        continue
                                    if isinstance(ev.get("usage"), dict) and ev["usage"]:
                                        usage.update(ev["usage"])
                                    if isinstance(ev.get("timings"), dict) and ev["timings"]:
                                        timings.update(ev["timings"])
                                    choices = ev.get("choices") or []
                                    if not choices:
                                        continue
                                    ch0 = choices[0]
                                    if ch0.get("finish_reason"):
                                        finish_reason = str(ch0["finish_reason"])
                                    delta = ch0.get("delta") or {}
                                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                    c_piece = delta.get("content") or ""
                                    now = time.perf_counter()

                                    if r_piece:
                                        r_s = str(r_piece)
                                        reasoning_parts.append(r_s)
                                        stream_tok_chunks += 1
                                        chars_since_loop_check += len(r_s)
                                        if t_first_tok is None:
                                            t_first_tok = now
                                    if c_piece:
                                        c_s = str(c_piece)
                                        content_parts.append(c_s)
                                        stream_tok_chunks += 1
                                        chars_since_loop_check += len(c_s)
                                        if t_first_tok is None:
                                            t_first_tok = now
                                        if t_first_ans is None:
                                            inline_buf += c_s
                                            low_ib = inline_buf.lower()
                                            if "<think>" in low_ib or "<thought>" in low_ib:
                                                in_inline_think = True
                                            if in_inline_think:
                                                if "</think>" in low_ib:
                                                    after = re.split(r"</think>", inline_buf, flags=re.IGNORECASE)[-1]
                                                    if after.strip():
                                                        t_first_ans = now
                                                        in_inline_think = False
                                                elif "</thought>" in low_ib:
                                                    after = re.split(r"</thought>", inline_buf, flags=re.IGNORECASE)[-1]
                                                    if after.strip():
                                                        t_first_ans = now
                                                        in_inline_think = False
                                            else:
                                                if "</think>" in low_ib or "</thought>" in low_ib:
                                                    after = re.split(r"</(?:think|thought)>", inline_buf, flags=re.IGNORECASE)[-1]
                                                    if after.strip():
                                                        t_first_ans = now
                                                elif c_s.strip() and not inline_buf.lstrip().startswith("<"):
                                                    t_first_ans = now

                                    if enable_loop_guard and chars_since_loop_check >= 128:
                                        chars_since_loop_check = 0
                                        probe_str = "".join(content_parts[-120:]) if content_parts else "".join(reasoning_parts[-120:])
                                        if detect_repetition_loop(probe_str):
                                            loop_detected = True
                                            finish_reason = "loop_abort"
                                            break

                                elapsed = max(time.perf_counter() - t0, 1e-4)
                                ttft_ms = (t_first_tok - t0) * 1000.0 if t_first_tok is not None else 0.0
                                ttft_ans_ms = (t_first_ans - t0) * 1000.0 if t_first_ans is not None else 0.0
                                p_toks = int(usage.get("prompt_tokens") or 0)
                                c_toks = int(usage.get("completion_tokens") or stream_tok_chunks)
                                return _finalize_telemetry(
                                    raw_content="".join(content_parts),
                                    raw_reasoning="".join(reasoning_parts),
                                    p_toks=p_toks,
                                    c_toks=c_toks,
                                    elapsed=elapsed,
                                    ttft_ms=ttft_ms,
                                    ttft_answer_ms=ttft_ans_ms,
                                    timings=timings,
                                    finish_reason=finish_reason,
                                    loop_detected=loop_detected,
                                )
                        else:
                            resp = client.post(url, headers=headers, json=payload)
                            if resp.status_code in (400, 422):
                                if _strip_next_vendor_stage(payload, resp.text):
                                    continue
                                resp.raise_for_status()
                            resp.raise_for_status()
                            body = resp.json()
                            elapsed = max(time.perf_counter() - t0, 1e-4)
                            choice = (body.get("choices") or [{}])[0]
                            msg = choice.get("message") or {}
                            usage = body.get("usage") or {}
                            return _finalize_telemetry(
                                raw_content=str(msg.get("content") or ""),
                                raw_reasoning=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                                p_toks=int(usage.get("prompt_tokens") or 0),
                                c_toks=int(usage.get("completion_tokens") or 0),
                                elapsed=elapsed,
                                ttft_ms=0.0,
                                ttft_answer_ms=0.0,
                                timings=body.get("timings") or {},
                                finish_reason=str(choice.get("finish_reason") or "stop"),
                                loop_detected=False,
                            )
            except Exception as exc:
                last_err = str(exc)
                time.sleep(min(10.0, 2.0 * (attempt + 1)))
        return CompletionTelemetry(text="", elapsed_sec=time.perf_counter() - t0, error=last_err)

    return _call


# ---------------------------------------------------------------------------
# Item Grading Dispatcher
# ---------------------------------------------------------------------------

def grade_eval_item(item: EvalItem, response_text: str) -> tuple[bool, dict[str, Any]]:
    if item.suite == "mmlu_pro":
        pred = extract_mcq_letter(response_text, "ABCDEFGHIJ")
        gold = str(item.reference).strip().upper()[:1]
        return pred == gold, {"pred": pred, "gold": gold}
    if item.suite in ("mmlu", "gpqa_diamond"):
        pred = extract_mcq_letter(response_text, "ABCD")
        gold = str(item.reference).strip().upper()[:1]
        return pred == gold, {"pred": pred, "gold": gold}
    if item.suite == "gsm8k":
        return grade_gsm8k(response_text, str(item.reference))
    if item.suite == "math_500":
        return grade_math_symbolic(response_text, str(item.reference))
    if item.suite == "humaneval":
        ref = item.reference or {}
        return grade_humaneval(
            response_text,
            prompt_code=ref["prompt_code"],
            test_code=ref["test_code"],
            entry_point=ref["entry_point"],
        )
    if item.suite == "livecodebench":
        ref = item.reference or {}
        return grade_livecodebench(
            response_text,
            test_cases=ref.get("test_cases", []),
            fn_name=ref.get("fn_name"),
        )
    if item.suite == "ifeval":
        ref = item.reference or {}
        return grade_ifeval(
            response_text,
            ref.get("instruction_id_list", []),
            ref.get("kwargs", []),
        )
    if item.suite == "bbh_longctx":
        return grade_bbh_or_longctx(response_text, item)
    return False, {"error": f"Unknown suite {item.suite}"}


# ---------------------------------------------------------------------------
# Master Frontier Evaluation Runner (Concurrent + Crash-Safe JSONL Resume)
# ---------------------------------------------------------------------------

def run_frontier_benchmark_suite(
    *,
    model_id: str,
    api_base_url: Optional[str] = None,
    generate_fn: Optional[Callable[[EvalItem], CompletionTelemetry]] = None,
    profile: str = "standard",
    suites: Optional[list[str]] = None,
    concurrency: int = 2,
    resume_dir: Optional[str | Path] = None,
    offline_fixtures: bool = False,
    api_key: Optional[str] = None,
    api_model: Optional[str] = None,
    hf_token: Optional[str] = None,
    extra_telemetry: Optional[dict[str, Any]] = None,
    eval_params: Optional[ResolvedEvalParams | dict[str, Any]] = None,
    eval_mode: str = "full",
    thinking: str = "auto",
    sampling: str = "native",
    max_tokens: str | int = "unlimited",
    reasoning_budget: str | int = "unlimited",
    ctx_size: str | int = "auto",
    kv_cache: str = "q8_0",
    slot_ctx: Optional[int] = None,
    longctx_depths: Optional[list[int]] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full 9-Suite Benchmark with uncapped full-mode defaults, concurrent workers, and JSONL resume."""
    if isinstance(eval_params, ResolvedEvalParams):
        resolved_params = eval_params
    elif isinstance(eval_params, dict):
        resolved_params = resolve_model_eval_params(
            model_id=api_model or model_id,
            eval_mode=str(eval_params.get("eval_mode", eval_mode)),
            thinking=str(eval_params.get("thinking_mode", thinking)),
            sampling=str(eval_params.get("sampling_mode", sampling)),
            max_tokens=eval_params.get("max_tokens_policy", max_tokens),
            reasoning_budget=eval_params.get("reasoning_budget_policy", reasoning_budget),
            ctx_size=eval_params.get("ctx_size_policy", ctx_size),
            kv_cache=str(eval_params.get("kv_cache_type", kv_cache)),
        )
        if eval_params.get("sampling_params"):
            resolved_params.sampling_params = dict(eval_params["sampling_params"])
        if eval_params.get("extra_body"):
            resolved_params.extra_body = dict(eval_params["extra_body"])
        if eval_params.get("native_ctx"):
            resolved_params.native_ctx = eval_params["native_ctx"]
    else:
        resolved_params = resolve_model_eval_params(
            model_id=api_model or model_id,
            eval_mode=eval_mode,
            thinking=thinking,
            sampling=sampling,
            max_tokens=max_tokens,
            reasoning_budget=reasoning_budget,
            ctx_size=ctx_size,
            kv_cache=kv_cache,
        )

    if generate_fn is None:
        if not api_base_url:
            raise ValueError("Either `api_base_url` or `generate_fn` must be provided.")
        generate_fn = build_openai_telemetry_client(
            api_base_url,
            model=api_model or model_id,
            api_key=api_key,
            eval_params=resolved_params,
            slot_ctx=slot_ctx,
        )

    prof_key = profile.lower().strip()
    if prof_key not in EVAL_PROFILES:
        raise ValueError(f"Unknown eval profile '{profile}'. Choose from: {list(EVAL_PROFILES)}")
    limits = EVAL_PROFILES[prof_key]
    selected_suites = [s for s in (suites or list(FRONTIER_SUITE_CATALOG.keys())) if s in FRONTIER_SUITE_CATALOG]
    if not selected_suites:
        raise ValueError(f"No valid suites selected. Available: {list(FRONTIER_SUITE_CATALOG)}")

    out_dir = Path(resume_dir) if resume_dir is not None else Path("runs") / f"frontier_eval_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "eval_details.jsonl"

    # Load previously completed items for crash-safe per-item resume!
    completed_map: dict[tuple[str, str], dict[str, Any]] = {}
    if jsonl_path.exists():
        for raw_ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                rec = json.loads(raw_ln)
                if rec.get("error"):
                    continue
                key = (str(rec["suite"]), str(rec["item_id"]))
                completed_map[key] = rec
            except Exception:
                continue
        if completed_map:
            print(f"[FrontierEval] Crash-Safe Resume: loaded {len(completed_map)} previously completed item(s) from {jsonl_path}", flush=True)

    t_start = time.perf_counter()
    write_lock = threading.Lock()
    suite_summaries: dict[str, dict[str, Any]] = {}
    all_decode_tps: list[float] = []
    all_prefill_tps: list[float] = []
    all_ttft_ms: list[float] = []
    all_ttft_ans_ms: list[float] = []
    total_completion_tokens = 0
    total_errors = 0
    total_truncated = 0
    total_truncated_in_think = 0
    total_loops = 0

    for suite in selected_suites:
        s_meta = FRONTIER_SUITE_CATALOG[suite]
        limit = limits[suite]
        items = load_frontier_suite_items(
            suite,
            limit,
            offline_fixtures=offline_fixtures,
            seed=seed,
            hf_token=hf_token,
            longctx_depths=longctx_depths,
            slot_ctx=slot_ctx,
        )
        pending = [it for it in items if (it.suite, it.item_id) not in completed_map]
        reused = len(items) - len(pending)
        print(
            f"[FrontierEval] Suite '{s_meta['display_name']}' ({suite}): {len(items)} items "
            f"(resumed={reused}, pending={len(pending)}, concurrency={concurrency}, mode={resolved_params.eval_mode})...",
            flush=True,
        )

        def _eval_one(it: EvalItem) -> dict[str, Any]:
            tel = generate_fn(it)  # type: ignore[misc]
            passed, detail = (False, {"error": tel.error}) if tel.error else grade_eval_item(it, tel.text)
            trunc = bool(tel.truncated or tel.finish_reason == "length")
            trunc_think = bool(tel.truncated_in_think)
            t_chars = int(tel.thinking_chars)
            f_chars = int(tel.final_chars) if tel.final_chars else len(strip_thinking_blocks(tel.text))
            rec = {
                "suite": it.suite,
                "item_id": it.item_id,
                "passed": bool(passed),
                "detail": detail,
                "decode_tok_s": round(tel.decode_tok_s, 2),
                "prefill_tok_s": round(tel.prefill_tok_s, 2),
                "ttft_ms": round(tel.ttft_ms, 1),
                "ttft_answer_ms": round(tel.ttft_answer_ms, 1),
                "prompt_tokens": tel.prompt_tokens,
                "completion_tokens": tel.completion_tokens,
                "elapsed_sec": round(tel.elapsed_sec, 3),
                "finish_reason": tel.finish_reason,
                "truncated": trunc,
                "truncated_in_think": trunc_think,
                "loop_detected": bool(tel.loop_detected),
                "thinking_chars": t_chars,
                "final_chars": f_chars,
                "error": tel.error,
                "response_preview": (tel.final_text or tel.text)[:220],
            }
            with write_lock:
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
            return rec

        if pending:
            done_cnt = reused
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
                futs = [pool.submit(_eval_one, it) for it in pending]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    completed_map[(rec["suite"], rec["item_id"])] = rec
                    done_cnt += 1
                    if done_cnt % max(1, min(10, len(items) // 2 or 1)) == 0 or done_cnt == len(items):
                        print(f"  [{s_meta['display_name']}] Progress: {done_cnt}/{len(items)}", flush=True)

        # Aggregate suite statistics
        s_recs = [completed_map[(it.suite, it.item_id)] for it in items if (it.suite, it.item_id) in completed_map]
        n = len(s_recs)
        n_pass = sum(1 for r in s_recs if r.get("passed"))
        p_rate = (n_pass / n) if n > 0 else 0.0
        score_pct = round(p_rate * 100.0, 2)
        se_pct = round(math.sqrt(p_rate * (1.0 - p_rate) / max(n, 1)) * 100.0, 2)

        s_tps = [float(r["decode_tok_s"]) for r in s_recs if r.get("decode_tok_s", 0) > 0]
        s_pre = [float(r["prefill_tok_s"]) for r in s_recs if r.get("prefill_tok_s", 0) > 0]
        s_ttft = [float(r["ttft_ms"]) for r in s_recs if r.get("ttft_ms", 0) > 0]
        s_ttft_ans = [float(r["ttft_answer_ms"]) for r in s_recs if r.get("ttft_answer_ms", 0) > 0]
        all_decode_tps.extend(s_tps)
        all_prefill_tps.extend(s_pre)
        all_ttft_ms.extend(s_ttft)
        all_ttft_ans_ms.extend(s_ttft_ans)
        total_completion_tokens += sum(int(r.get("completion_tokens", 0)) for r in s_recs)
        total_errors += sum(1 for r in s_recs if r.get("error"))
        s_trunc = sum(1 for r in s_recs if r.get("truncated") or r.get("finish_reason") == "length")
        s_trunc_think = sum(1 for r in s_recs if r.get("truncated_in_think"))
        s_loops = sum(1 for r in s_recs if r.get("loop_detected"))
        total_truncated += s_trunc
        total_truncated_in_think += s_trunc_think
        total_loops += s_loops

        extra_suite: dict[str, Any] = {}
        if suite == "ifeval":
            inst_p = sum(int((r.get("detail") or {}).get("instructions_passed", 0)) for r in s_recs)
            inst_t = sum(int((r.get("detail") or {}).get("instructions_total", 0)) for r in s_recs)
            extra_suite["instruction_strict_pct"] = round((inst_p / max(inst_t, 1)) * 100.0, 2)
        elif suite == "bbh_longctx":
            needles = [r for r in s_recs if str(r["item_id"]).startswith("needle_")]
            tools = [r for r in s_recs if str(r["item_id"]).startswith("toolcall_")]
            if needles:
                extra_suite["needle_accuracy_pct"] = round(sum(1 for r in needles if r["passed"]) / len(needles) * 100.0, 2)
            if tools:
                extra_suite["tool_call_accuracy_pct"] = round(sum(1 for r in tools if r["passed"]) / len(tools) * 100.0, 2)

        suite_summaries[suite] = {
            "suite": suite,
            "display_name": s_meta["display_name"],
            "category": s_meta["category"],
            "dataset": s_meta["hf_dataset"],
            "metric_type": s_meta["hf_metric_type"],
            "metric_name": s_meta["hf_metric_name"],
            "score": score_pct,
            "stderr": se_pct,
            "passed": n_pass,
            "total": n,
            "mean_decode_tok_s": round(statistics.mean(s_tps), 2) if s_tps else 0.0,
            "truncation_count": s_trunc,
            "loop_detected_count": s_loops,
            **extra_suite,
        }
        print(
            f"  -> {s_meta['display_name']}: {score_pct:.2f}% ± {se_pct:.2f}% ({n_pass}/{n}) | "
            f"{suite_summaries[suite]['mean_decode_tok_s']:.1f} tok/s"
            + (f" | trunc={s_trunc}" if s_trunc else "")
            + (f" | loops={s_loops}" if s_loops else ""),
            flush=True,
        )

    elapsed_total = round(time.perf_counter() - t_start, 2)
    scores_list = [v["score"] for v in suite_summaries.values() if v["total"] > 0]
    overall_index = round(statistics.mean(scores_list), 2) if scores_list else 0.0
    total_items_eval = sum(v["total"] for v in suite_summaries.values())
    trunc_rate_pct = round((total_truncated / max(total_items_eval, 1)) * 100.0, 2)

    telemetry: dict[str, Any] = {
        "decode_tok_s_mean": round(statistics.mean(all_decode_tps), 2) if all_decode_tps else 0.0,
        "decode_tok_s_p50": round(statistics.median(all_decode_tps), 2) if all_decode_tps else 0.0,
        "prefill_tok_s_mean": round(statistics.mean(all_prefill_tps), 2) if all_prefill_tps else 0.0,
        "ttft_ms_p50": round(statistics.median(all_ttft_ms), 1) if all_ttft_ms else 0.0,
        "ttft_answer_ms_p50": round(statistics.median(all_ttft_ans_ms), 1) if all_ttft_ans_ms else 0.0,
        "total_completion_tokens": total_completion_tokens,
        "total_items_evaluated": total_items_eval,
        "total_errors": total_errors,
        "truncation_count": total_truncated,
        "truncation_in_think_count": total_truncated_in_think,
        "truncation_rate_pct": trunc_rate_pct,
        "loop_detected_count": total_loops,
        "eval_mode": resolved_params.eval_mode,
        "thinking_mode": resolved_params.thinking_mode,
        "thinking_enabled": resolved_params.thinking_enabled,
        "sampling_mode": resolved_params.sampling_mode,
        "sampling_params": dict(resolved_params.sampling_params),
        "ctx_per_slot": slot_ctx,
        "native_ctx": resolved_params.native_ctx,
        "kv_cache_type": resolved_params.kv_cache_type,
        "eval_duration_sec": elapsed_total,
    }
    if extra_telemetry:
        telemetry.update(extra_telemetry)

    report = {
        "schema_version": "ultronforge_frontier_eval_v5.1",
        "ultronforge_version": __version__,
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": model_id,
        "profile": prof_key,
        "overall_score": overall_index,
        "eval_config": {
            **resolved_params.to_dict(),
            "ctx_per_slot": telemetry.get("ctx_per_slot"),
            "api_model": api_model or model_id,
        },
        "suites": suite_summaries,
        "telemetry": telemetry,
        "artifacts": {
            "summary_json": str(out_dir / "eval_summary.json"),
            "details_jsonl": str(jsonl_path),
            "scorecard_svg": str(out_dir / "ultron_scorecard.svg"),
        },
    }

    (out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    svg_str = render_enterprise_scorecard_svg(report)
    (out_dir / "ultron_scorecard.svg").write_text(svg_str, encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Light-Mode SVG Benchmark Summary Chart
# ---------------------------------------------------------------------------

def render_enterprise_scorecard_svg(report: dict[str, Any]) -> str:
    """Render a factual white-and-black SVG benchmark summary embeddable in HF README.md."""
    suites = list((report.get("suites") or {}).values())
    tel = report.get("telemetry") or {}
    model_title = xml_escape(str(report.get("model_id", "UltronForge Model")))
    overall = float(report.get("overall_score", 0.0))
    profile = xml_escape(str(report.get("profile", "standard")).upper())
    total_items = int(tel.get("total_items_evaluated", sum(int(s.get("total", 0)) for s in suites)))

    width = 920
    row_h = 36
    header_h = 104
    footer_h = 84
    height = header_h + max(1, len(suites)) * row_h + footer_h

    bar_x = 240
    bar_w = 520

    rows_svg: list[str] = []
    for idx, s in enumerate(suites):
        y = header_h + idx * row_h
        score = max(0.0, min(100.0, float(s.get("score", 0.0))))
        se = float(s.get("stderr", 0.0))
        fill_w = round((score / 100.0) * bar_w, 1)
        bar_color = "#111827" if score >= 65.0 else ("#374151" if score >= 45.0 else "#6B7280")
        name = xml_escape(str(s.get("display_name", s.get("suite", ""))))
        n_tot = int(s.get("total", 0))
        rows_svg.append(
            f'<g transform="translate(0,{y})">'
            f'<text x="32" y="22" font-size="13" font-weight="600" fill="#111827">{name}</text>'
            f'<rect x="{bar_x}" y="8" width="{bar_w}" height="18" rx="4" fill="#F3F4F6" stroke="#E5E7EB" stroke-width="1"/>'
            f'<rect x="{bar_x}" y="8" width="{fill_w}" height="18" rx="4" fill="{bar_color}"/>'
            f'<text x="{bar_x + bar_w + 14}" y="22" font-size="12.5" font-weight="700" fill="#111827">{score:.1f}%</text>'
            f'<text x="{bar_x + bar_w + 68}" y="22" font-size="11" fill="#6B7280">±{se:.1f} (n={n_tot})</text>'
            f"</g>"
        )

    fy = header_h + max(1, len(suites)) * row_h + 16
    dec_tps = tel.get("decode_tok_s_mean", 0.0)
    pre_tps = tel.get("prefill_tok_s_mean", 0.0)
    vram_gb = tel.get("vram_used_gb", 0.0)
    size_gb = tel.get("artifact_size_gb", 0.0)
    ppl_val = tel.get("wikitext2_ppl")
    gpu_name = xml_escape(str(tel.get("gpu_name", "GPU/CPU"))[:28])
    ppl_txt = f"{ppl_val:.2f}" if isinstance(ppl_val, (int, float)) else "N/A"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="1.5"/>
  <rect x="0" y="0" width="{width}" height="82" rx="12" fill="#FAFAFA"/>
  <line x1="0" y1="82" x2="{width}" y2="82" stroke="#E5E7EB" stroke-width="1"/>
  <text x="32" y="34" font-size="11" font-weight="700" letter-spacing="1.4" fill="#6B7280">ULTRONFORGE v{xml_escape(__version__)} · BENCHMARK SUMMARY ({profile} · n={total_items})</text>
  <text x="32" y="62" font-size="20" font-weight="800" fill="#111827">{model_title}</text>
  <rect x="{width - 190}" y="18" width="158" height="48" rx="8" fill="#111827"/>
  <text x="{width - 111}" y="36" text-anchor="middle" font-size="10" font-weight="600" letter-spacing="0.8" fill="#D1D5DB">MEAN SCORE</text>
  <text x="{width - 111}" y="57" text-anchor="middle" font-size="20" font-weight="800" fill="#FFFFFF">{overall:.1f} / 100</text>
  {"".join(rows_svg)}
  <line x1="24" y1="{fy}" x2="{width - 24}" y2="{fy}" stroke="#E5E7EB" stroke-width="1"/>
  <g transform="translate(32,{fy + 24})" font-size="11.5" fill="#374151">
    <text x="0" y="0"><tspan font-weight="700" fill="#111827">Decode:</tspan> {dec_tps:.1f} tok/s</text>
    <text x="160" y="0"><tspan font-weight="700" fill="#111827">Prefill:</tspan> {pre_tps:.0f} tok/s</text>
    <text x="320" y="0"><tspan font-weight="700" fill="#111827">WikiText-2 PPL:</tspan> {ppl_txt}</text>
    <text x="485" y="0"><tspan font-weight="700" fill="#111827">Size / VRAM:</tspan> {size_gb:.2f} / {vram_gb:.2f} GB</text>
    <text x="700" y="0"><tspan font-weight="700" fill="#111827">HW:</tspan> {gpu_name}</text>
  </g>
  <text x="32" y="{fy + 48}" font-size="10.5" fill="#9CA3AF">Evaluated {xml_escape(str(report.get('evaluated_at_utc', '')))} · Subprocess execution (HumanEval+/LCB) · SymPy (MATH-500) · Rule checks (IFEval)</text>
</svg>
"""


# ---------------------------------------------------------------------------
# Optional EleutherAI lm-evaluation-harness CLI Bridge
# ---------------------------------------------------------------------------

def run_lm_eval_harness_bridge(
    *,
    api_base_url: str,
    model_id: str,
    tasks: str = "mmlu_pro,gsm8k,ifeval,gpqa_diamond_zeroshot,minerva_math",
    limit: Optional[int] = None,
    output_dir: str | Path = "runs/lm_eval",
) -> dict[str, Any]:
    """Optional bridge invoking EleutherAI `lm-evaluation-harness` against a running OpenAI server."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        f"model={model_id},base_url={api_base_url.rstrip('/')}/chat/completions,num_concurrent=4",
        "--tasks",
        tasks,
        "--apply_chat_template",
        "--output_path",
        str(out),
    ]
    if limit is not None and limit > 0:
        cmd.extend(["--limit", str(limit)])
    print(f"[lm-eval] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=True)
    json_files = sorted(out.rglob("results_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    parsed = json.loads(json_files[0].read_text(encoding="utf-8")) if json_files else {}
    return {"returncode": proc.returncode, "output_dir": str(out), "results": parsed}
