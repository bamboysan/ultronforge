"""Universal Model Input Resolver: Hugging Face URLs, Repo IDs, Ollama commands/tags (including namespaced), and local paths."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

OLLAMA_TO_HF_REGISTRY: dict[str, str] = {
    "qwen2.5:0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5:1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5:3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5:7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5:14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5:32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5:72b": "Qwen/Qwen2.5-72B-Instruct",
    "qwen2.5-coder:7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "qwen2.5-coder:14b": "Qwen/Qwen2.5-Coder-14B-Instruct",
    "qwen2.5-coder:32b": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "qwen3:1.7b": "Qwen/Qwen3-1.7B",
    "qwen3:4b": "Qwen/Qwen3-4B",
    "qwen3:8b": "Qwen/Qwen3-8B",
    "qwen3:14b": "Qwen/Qwen3-14B",
    "qwen3:30b": "Qwen/Qwen3-30B-A3B",
    "qwen3:32b": "Qwen/Qwen3-32B",
    "qwen3:235b": "Qwen/Qwen3-235B-A22B",
    "qwen4:35b": "Qwen/Qwen4-35B-A3B",
    "qwen4:35b-a3b": "Qwen/Qwen4-35B-A3B",
    "deepseek-r1:7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-r1:8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-r1:14b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "deepseek-r1:32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-r1:70b": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
    "deepseek-r1:671b": "deepseek-ai/DeepSeek-R1",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1:70b": "meta-llama/Llama-3.1-70B-Instruct",
    "llama3.3:70b": "meta-llama/Llama-3.3-70B-Instruct",
    "gemma2:9b": "google/gemma-2-9b-it",
    "gemma2:27b": "google/gemma-2-27b-it",
    "gemma3:4b": "google/gemma-3-4b-it",
    "gemma3:12b": "google/gemma-3-12b-it",
    "gemma3:27b": "google/gemma-3-27b-it",
    "mistral:7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "mixtral:8x7b": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "phi4:14b": "microsoft/phi-4",
    "kimi-k2": "moonshotai/Kimi-K2-Instruct",
}

HF_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:/tree/([^/?#]+))?",
    re.IGNORECASE,
)
OLLAMA_CMD_RE = re.compile(r"^(?:ollama\s+(?:run|pull|show)\s+)(.+)$", re.IGNORECASE)
HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

# Quantization / precision suffixes commonly appended to Ollama tags (not part of upstream BF16 HF repo names)
PRECISION_TAG_STOPWORDS = {
    "bf16", "fp16", "f16", "fp32", "f32", "fp8", "latest", "gguf", "mlx",
    "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q4_0", "q3_k_m",
    "q2_k", "iq4_xs", "iq4_nl", "iq3_m", "iq3_xs", "iq2_m", "iq2_xxs", "iq1_m", "iq1_s",
}
PREQUANT_REPO_MARKERS = ("gguf", "mlx", "awq", "gptq", "exl2", "bnb-4bit", "int4", "4bit", "8bit", "fp8-dynamic")


@dataclass
class ResolvedModelSource:
    raw_input: str
    source_kind: str  # "huggingface" | "ollama_resolved" | "local"
    repo_or_path: str
    revision: str = "main"
    ollama_tag: Optional[str] = None
    resolution_note: str = ""
    candidate_repos: list[str] = field(default_factory=list)
    inferred_target_format: Optional[str] = None

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_input": self.raw_input,
            "source_kind": self.source_kind,
            "repo_or_path": self.repo_or_path,
            "revision": self.revision,
            "ollama_tag": self.ollama_tag,
            "resolution_note": self.resolution_note,
            "candidate_repos": self.candidate_repos,
            "inferred_target_format": self.inferred_target_format,
        }


KNOWN_FORMAT_MATCHERS: tuple[tuple[str, str], ...] = (
    ("iq4_xs", "IQ4_XS"),
    ("iq4_nl", "IQ4_NL"),
    ("iq3_xs", "IQ3_XS"),
    ("iq3_m", "IQ3_M"),
    ("iq2_xxs", "IQ2_XXS"),
    ("iq2_xs", "IQ2_XS"),
    ("iq2_m", "IQ2_M"),
    ("iq1_m", "IQ1_M"),
    ("iq1_s", "IQ1_S"),
    ("q8_0", "Q8_0"),
    ("q6_k", "Q6_K"),
    ("q5_k_m", "Q5_K_M"),
    ("q5_k_s", "Q5_K_S"),
    ("q4_k_m", "Q4_K_M"),
    ("q4_k_s", "Q4_K_S"),
    ("q4km", "Q4_K_M"),
    ("q3_k_m", "Q3_K_M"),
    ("q3_k_s", "Q3_K_S"),
    ("q2_k", "Q2_K"),
    ("fp8_e5m2", "FP8_E5M2"),
    ("fp8", "FP8_E4M3"),
    ("awq", "AWQ_INT4"),
    ("gptq", "GPTQ_INT4"),
    ("nf4", "BNB_NF4"),
    ("int8", "BNB_INT8"),
    ("hqq_4", "HQQ_4BIT"),
    ("hqq_3", "HQQ_3BIT"),
    ("hqq_2", "HQQ_2BIT"),
)


def infer_requested_format(raw_input: str) -> Optional[str]:
    """Detect if the user input explicitly requested a quantization format (e.g. ':q4_k_m', 'q4km', 'fp8')."""
    low = raw_input.lower()
    for token, canonical in KNOWN_FORMAT_MATCHERS:
        if re.search(rf"(?:^|[:\-_/\s]){re.escape(token)}(?:$|[:\-_/\s])", low):
            return canonical
    return None


def parse_ollama_identifier(tag_str: str) -> tuple[Optional[str], str, list[str], list[str]]:
    """Parse an Ollama identifier like `huihui_ai/Qwen4-abliterated:35b-a3b-BF16`.

    Returns: `(namespace, model_part, model_tokens, size_tokens)`.
    """
    s = tag_str.strip()
    namespace: Optional[str] = None
    if "/" in s:
        namespace, rest = s.split("/", 1)
    else:
        rest = s

    if ":" in rest:
        model_part, tag_part = rest.split(":", 1)
    else:
        model_part, tag_part = rest, ""

    model_tokens = [t.lower() for t in re.split(r"[-_.\s]+", model_part) if t]
    raw_tag_tokens = [t.lower() for t in re.split(r"[-_\s]+", tag_part) if t]
    size_tokens = [
        t for t in raw_tag_tokens
        if t not in PRECISION_TAG_STOPWORDS and not re.match(r"^(?:i?q\d|fp\d|bf\d|f16)", t)
    ]
    return namespace, model_part, model_tokens, size_tokens


def score_hf_candidate(
    repo_id: str,
    *,
    ns_variants: set[str],
    model_tokens: list[str],
    size_tokens: list[str],
) -> float:
    """Rank candidate HF repos, prioritizing exact author + model + size matches and full-precision repos."""
    low = repo_id.lower()
    author, _, name = low.partition("/")
    score = 0.0

    if ns_variants and author in ns_variants:
        score += 45.0
    elif ns_variants and any(v in low for v in ns_variants):
        score += 15.0

    for tok in model_tokens:
        if tok in name:
            score += 16.0
    for stok in size_tokens:
        if stok in name:
            score += 22.0

    # Strongly prefer full-precision upstream checkpoints over pre-quantized GGUF/MLX/AWQ/GPTQ mirrors
    is_prequant = any(m in name for m in PREQUANT_REPO_MARKERS)
    score += -35.0 if is_prequant else 28.0
    # Slight preference for shorter canonical repo names when tied
    score -= len(name) * 0.05
    return score


def _search_hf_hub_smart(tag_str: str, timeout: float = 8.0) -> tuple[Optional[str], list[str]]:
    """Multi-stage progressive HF Hub search supporting namespaced Ollama models (e.g. `huihui_ai/Qwen4-abliterated:35b-a3b-BF16`)."""
    namespace, model_part, model_tokens, size_tokens = parse_ollama_identifier(tag_str)
    ns_variants: set[str] = set()
    if namespace:
        ns_low = namespace.lower()
        ns_variants = {ns_low, ns_low.replace("_", "-"), ns_low.replace("-", "_")}

    core_model = model_tokens[0] if model_tokens else model_part
    query_plan: list[dict[str, str | int]] = []

    # Stage 1: Author-scoped queries (handles underscore <-> hyphen username differences on HF!)
    for ns_v in sorted(ns_variants):
        if size_tokens:
            query_plan.append({"author": ns_v, "search": f"{core_model} {' '.join(size_tokens)}", "limit": 12})
        query_plan.append({"author": ns_v, "search": core_model, "limit": 12})

    # Stage 2: Global keyword queries without precision suffixes
    if size_tokens:
        query_plan.append({"search": " ".join(model_tokens + size_tokens), "limit": 12})
        query_plan.append({"search": f"{core_model} {' '.join(size_tokens)}", "limit": 12})
    query_plan.append({"search": " ".join(model_tokens) or model_part, "limit": 10})

    seen: set[str] = set()
    candidates: list[str] = []

    for params in query_plan:
        try:
            resp = httpx.get(
                "https://huggingface.co/api/models",
                params=params,
                timeout=timeout,
                follow_redirects=True,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json():
                mid = str(item.get("id", ""))
                if mid and mid not in seen:
                    seen.add(mid)
                    candidates.append(mid)
            # Stop early if we already found a strong full-precision author match
            if candidates and ns_variants:
                top_score = max(
                    score_hf_candidate(c, ns_variants=ns_variants, model_tokens=model_tokens, size_tokens=size_tokens)
                    for c in candidates
                )
                if top_score >= 100.0:
                    break
        except Exception:
            continue

    if not candidates:
        return None, []

    ranked = sorted(
        candidates,
        key=lambda c: score_hf_candidate(c, ns_variants=ns_variants, model_tokens=model_tokens, size_tokens=size_tokens),
        reverse=True,
    )
    return ranked[0], ranked[:6]


def resolve_model_input(raw_input: str, *, allow_network_search: bool = True) -> ResolvedModelSource:
    """Resolve any HF URL, HF repo ID, `ollama run ...` command/tag (namespaced or standard), or local directory."""
    text = raw_input.strip()
    if not text:
        raise ValueError("Model input cannot be empty.")

    # 1. Existing local directory
    local_candidate = Path(text)
    if local_candidate.exists() and local_candidate.is_dir():
        return ResolvedModelSource(
            raw_input=raw_input,
            source_kind="local",
            repo_or_path=str(local_candidate.resolve()),
            resolution_note="Local checkpoint directory detected.",
        )

    # 2. Ollama command prefix (`ollama run ...` / `ollama pull ...` / `ollama show ...`)
    inferred_fmt = infer_requested_format(raw_input)
    m_cmd = OLLAMA_CMD_RE.match(text)
    if m_cmd:
        text = m_cmd.group(1).strip()
        m_hf_in_ollama = HF_URL_RE.match(text)
        if m_hf_in_ollama:
            repo_id = m_hf_in_ollama.group(1).split(":")[0]
            return ResolvedModelSource(
                raw_input=raw_input,
                source_kind="huggingface",
                repo_or_path=repo_id,
                revision=m_hf_in_ollama.group(2) or "main",
                resolution_note="Extracted Hugging Face repository from Ollama hf.co command.",
                inferred_target_format=inferred_fmt,
            )
        res = _resolve_ollama_tag(raw_input, text, allow_network_search=allow_network_search)
        res.inferred_target_format = inferred_fmt
        return res

    # 3. Hugging Face URL (`https://huggingface.co/org/model` or `hf.co/org/model`)
    m_url = HF_URL_RE.match(text)
    if m_url:
        repo_id = m_url.group(1).split(":")[0]
        rev = m_url.group(2) or "main"
        return ResolvedModelSource(
            raw_input=raw_input,
            source_kind="huggingface",
            repo_or_path=repo_id,
            revision=rev,
            resolution_note="Parsed Hugging Face repository URL.",
            inferred_target_format=inferred_fmt,
        )

    # 4. Direct Hugging Face Repo ID (`org/model` without `:` tag)
    if HF_REPO_RE.match(text) and ":" not in text:
        return ResolvedModelSource(
            raw_input=raw_input,
            source_kind="huggingface",
            repo_or_path=text,
            resolution_note="Direct Hugging Face repository ID.",
            inferred_target_format=inferred_fmt,
        )

    # 5. Ollama tag (either standard `qwen3:14b` or namespaced `huihui_ai/Qwen4-abliterated:35b-a3b-BF16`)
    res = _resolve_ollama_tag(raw_input, text, allow_network_search=allow_network_search)
    res.inferred_target_format = inferred_fmt
    return res


def _resolve_ollama_tag(raw_input: str, tag: str, *, allow_network_search: bool) -> ResolvedModelSource:
    norm = tag.lower().strip()
    if norm in OLLAMA_TO_HF_REGISTRY:
        repo = OLLAMA_TO_HF_REGISTRY[norm]
        return ResolvedModelSource(
            raw_input=raw_input,
            source_kind="ollama_resolved",
            repo_or_path=repo,
            ollama_tag=tag,
            resolution_note=f"Resolved Ollama tag '{tag}' to upstream full-precision Hugging Face repo '{repo}'.",
        )

    base_name = norm.split(":")[0]
    if base_name in OLLAMA_TO_HF_REGISTRY:
        repo = OLLAMA_TO_HF_REGISTRY[base_name]
        return ResolvedModelSource(
            raw_input=raw_input,
            source_kind="ollama_resolved",
            repo_or_path=repo,
            ollama_tag=tag,
            resolution_note=f"Resolved Ollama family '{tag}' to upstream full-precision Hugging Face repo '{repo}'.",
        )

    if allow_network_search:
        best_hit, candidates = _search_hf_hub_smart(tag)
        if best_hit:
            return ResolvedModelSource(
                raw_input=raw_input,
                source_kind="ollama_resolved",
                repo_or_path=best_hit,
                ollama_tag=tag,
                resolution_note=f"Resolved Ollama identifier '{tag}' -> upstream Hugging Face repo '{best_hit}'.",
                candidate_repos=candidates,
            )

    raise ValueError(
        f"Could not resolve '{raw_input}' to an upstream Hugging Face repository. "
        "Tip: paste the full Hugging Face URL (e.g. https://huggingface.co/org/model-name) directly."
    )
