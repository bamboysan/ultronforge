"""Universal OpenAI-Compatible & Ollama-Compatible Inference Server + Instant HTTPS Tunnel.

Serves ANY UltronForge output (native GGUF via llama-server, or standard Hugging Face /
FP8 / BNB / HQQ safetensors checkpoints) locally or in Cloud/Colab with:
  - OpenAI REST API: GET /v1/models, POST /v1/chat/completions (streaming SSE & JSON), POST /v1/completions
  - Ollama REST API: GET /api/tags, POST /api/chat, POST /api/generate
  - Zero-signup Cloudflare Quick Tunnel (`cloudflared`) for instant public HTTPS URLs
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ultronforge import __version__


# ---------------------------------------------------------------------------
# Request / Response Schemas (OpenAI & Ollama Compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = "ultronforge-model"
    messages: list[ChatMessage]
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=0)
    min_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    repeat_penalty: Optional[float] = Field(None, ge=0.0, le=5.0)
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1, le=262144)
    stream: bool = False
    stop: Optional[str | list[str]] = None
    stream_options: Optional[dict[str, Any]] = None
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    reasoning_effort: Optional[str] = None
    think: Optional[bool] = None
    chat_template_kwargs: Optional[dict[str, Any]] = None


class CompletionRequest(BaseModel):
    model: str = "ultronforge-model"
    prompt: str
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(None, ge=1, le=262144)
    stream: bool = False


class OllamaChatRequest(BaseModel):
    model: str = "ultronforge-model"
    messages: list[ChatMessage]
    stream: bool = False
    options: dict[str, Any] = Field(default_factory=dict)


class OllamaGenerateRequest(BaseModel):
    model: str = "ultronforge-model"
    prompt: str
    stream: bool = False
    options: dict[str, Any] = Field(default_factory=dict)


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# Backend Adapter (Transformers / Safetensors / Mockable for tests)
# ---------------------------------------------------------------------------

def _extract_reasoning_and_content(text: str) -> tuple[str, Optional[str]]:
    """Split `<think>...</think>` or `<thought>...</thought>` into `(content, reasoning_content)`."""
    if not text:
        return "", None
    low = text.lower()
    if "<think>" not in low and "</think>" not in low and "<thought>" not in low and "</thought>" not in low:
        return text, None
    reasoning_parts: list[str] = []
    for tag in ("think", "thought"):
        for m in re.finditer(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE):
            reasoning_parts.append(m.group(1).strip())
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for tag in ("think", "thought"):
        close_tok = f"</{tag}>"
        if close_tok in cleaned.lower():
            parts = re.split(close_tok, cleaned, flags=re.IGNORECASE)
            reasoning_parts.extend(p.strip() for p in parts[:-1] if p.strip())
            cleaned = parts[-1]
    for tag in ("think", "thought"):
        open_tok = f"<{tag}>"
        if open_tok in cleaned.lower():
            parts = re.split(open_tok, cleaned, maxsplit=1, flags=re.IGNORECASE)
            cleaned = parts[0]
            if parts[1].strip():
                reasoning_parts.append(parts[1].strip())
    reasoning = "\n".join(p for p in reasoning_parts if p) or None
    return cleaned.strip(), reasoning


class InferenceBackend:
    """Thread-safe text generation adapter backing OpenAI and Ollama endpoints."""

    def __init__(
        self,
        model_id: str,
        generate_fn: Callable[..., tuple[str, int, int]],
        stream_fn: Optional[Callable[..., Iterator[str]]] = None,
    ) -> None:
        import inspect

        self.model_id = model_id
        self._generate_fn = generate_fn
        self._stream_fn = stream_fn
        self._lock = threading.Lock()
        try:
            sig_g = inspect.signature(generate_fn)
            self._gen_accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_g.parameters.values()
            )
        except Exception:
            self._gen_accepts_kwargs = False
        try:
            sig_s = inspect.signature(stream_fn) if stream_fn is not None else None
            self._stream_accepts_kwargs = bool(
                sig_s and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_s.parameters.values())
            )
        except Exception:
            self._stream_accepts_kwargs = False

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: Optional[int] = None,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> tuple[str, int, int]:
        with self._lock:
            if self._gen_accepts_kwargs:
                return self._generate_fn(messages, temperature, top_p, max_tokens, **(extra_params or {}))
            eff_max = int(max_tokens) if max_tokens is not None else 4096
            return self._generate_fn(messages, temperature, top_p, eff_max)

    def stream_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: Optional[int] = None,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> Iterator[str]:
        if self._stream_fn is not None:
            with self._lock:
                if self._stream_accepts_kwargs:
                    yield from self._stream_fn(messages, temperature, top_p, max_tokens, **(extra_params or {}))
                else:
                    eff_max = int(max_tokens) if max_tokens is not None else 4096
                    yield from self._stream_fn(messages, temperature, top_p, eff_max)
        else:
            text, _, _ = self.generate(
                messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                extra_params=extra_params,
            )
            for tok in re.findall(r"\S+\s*|\n", text) or [text]:
                yield tok


def normalize_hf_target(model_path_or_repo: str | Path) -> str:
    """Normalize a Hugging Face URL (e.g. https://huggingface.co/user/repo/tree/main) into clean `user/repo`."""
    raw = str(model_path_or_repo).strip()
    if Path(raw).exists():
        return raw
    m = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/?#]+/[^/?#]+)", raw, flags=re.IGNORECASE)
    if m:
        return m.group(1).rstrip("/")
    return raw.rstrip("/")


def _ensure_local_model_dir(
    model_path_or_repo: str | Path,
    *,
    hf_token: Optional[str] = None,
    cache_root: Optional[str | Path] = None,
    allow_patterns: Optional[list[str]] = None,
) -> Path:
    """Resolve a local path or crash-resumable download of a Hugging Face URL / Repo ID with integrity verification."""
    norm = normalize_hf_target(model_path_or_repo)
    local_p = Path(norm)
    if local_p.exists():
        return local_p

    from huggingface_hub import snapshot_download
    from ultronforge.core.storage import probe_free_disk_gb, verify_safetensors_file

    token = hf_token or os.environ.get("HF_TOKEN")
    slug = norm.replace("/", "__")
    if allow_patterns:
        pat_key = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(allow_patterns)).strip("._-")[:48]
        if pat_key:
            slug = f"{slug}__{pat_key}"
    if cache_root is not None:
        cache_dir = Path(cache_root)
    elif Path("/content/drive/MyDrive").exists():
        drive_cache = Path("/content/drive/MyDrive/UltronForge_ServeCache")
        # Only cache on Drive if already present there OR Drive has >= 25 GB free (prevents crashing 15 GB Free Drive!)
        if (drive_cache / slug).exists() or probe_free_disk_gb(Path("/content/drive/MyDrive")) >= 25.0:
            cache_dir = drive_cache
        else:
            cache_dir = Path("/content/ultron_serve_cache")
    elif Path("/content").exists():
        cache_dir = Path("/content/ultron_serve_cache")
    else:
        cache_dir = Path("./runs/serve_cache")

    dest = cache_dir / slug
    dest.mkdir(parents=True, exist_ok=True)
    print(
        f"[UltronForge Download] Fetching (resumable) '{norm}'"
        + (f" (filter={allow_patterns})" if allow_patterns else "")
        + f" from Hugging Face Hub -> {dest}...",
        flush=True,
    )
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

    for attempt in range(1, 6):
        try:
            dl_kwargs: dict[str, Any] = {
                "repo_id": norm,
                "local_dir": str(dest),
                "token": token,
                "max_workers": 2,
            }
            if allow_patterns:
                dl_kwargs["allow_patterns"] = allow_patterns
            snapshot_download(**dl_kwargs)
            bad = []
            for sf in sorted(dest.glob("*.safetensors")):
                ok, _, why = verify_safetensors_file(sf, check_safe_open=False)
                if not ok:
                    bad.append((sf, why))
            if not bad:
                return dest
            for bad_f, bad_why in bad:
                print(f"[Download Repair] Removing incomplete shard {bad_f.name} ({bad_why}) & resuming...", flush=True)
                try:
                    bad_f.unlink()
                except OSError:
                    pass
            if attempt == 5:
                raise IOError(f"Model download failed integrity check for: {[f.name for f, _ in bad]}")
        except Exception as exc:
            if attempt == 5:
                raise
            wait_s = min(45, 4 * attempt)
            print(f"[Download Retry {attempt}/5] Interrupted ({exc}); keeping partial bytes & resuming in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    return dest


def build_torch_backend(
    model_path_or_repo: str | Path,
    *,
    model_alias: Optional[str] = None,
    trust_remote_code: bool = False,
    low_vram: bool = True,
    hf_token: Optional[str] = None,
) -> InferenceBackend:
    """Load a standard Hugging Face safetensors checkpoint into an InferenceBackend."""
    import gc
    import importlib
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    # Free any previously failed model held by Jupyter/Colab sys.last_traceback before allocating VRAM
    for _attr in ("last_traceback", "last_value", "last_exc"):
        if hasattr(sys, _attr):
            try:
                setattr(sys, _attr, None)
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    target = _ensure_local_model_dir(model_path_or_repo, hf_token=hf_token)

    # Auto-upgrade transformers from GitHub if checkpoint uses a bleeding-edge architecture (e.g. Qwen4)
    # and optionally install pure-Triton `flash-linear-attention` for 10x faster Gated DeltaNet layers in Colab!
    cfg_json = target / "config.json"
    if cfg_json.exists():
        try:
            raw_c = json.loads(cfg_json.read_text(encoding="utf-8"))
            archs = raw_c.get("architectures") or []
            if archs and not hasattr(transformers, archs[0]) and Path("/content").exists():
                print(f"[Setup] Installing latest transformers from GitHub for {archs[0]}...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"], check=True)
                for _tm in list(sys.modules):
                    if _tm == "transformers" or _tm.startswith("transformers."):
                        del sys.modules[_tm]
                importlib.invalidate_caches()
                import transformers
                from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
            if Path("/content").exists():
                import importlib.util

                if any("qwen4" in a.lower() or "qwen3_next" in a.lower() for a in archs):
                    if importlib.util.find_spec("fla") is None:
                        print("[Setup] Installing flash-linear-attention (Triton Gated DeltaNet speedup)...", flush=True)
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)
                    if importlib.util.find_spec("causal_conv1d") is None:
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "causal-conv1d"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    model_name = model_alias or target.name
    cfg = AutoConfig.from_pretrained(str(target), trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(str(target), trust_remote_code=trust_remote_code)
    import transformers

    archs = getattr(cfg, "architectures", None) or []
    model_cls = getattr(transformers, archs[0], AutoModelForCausalLM) if archs else AutoModelForCausalLM
    model = model_cls.from_pretrained(str(target), torch_dtype="auto", device_map="auto", trust_remote_code=trust_remote_code)
    model.eval()

    cuda_dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    dev = cuda_dev or next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos = gen_eos if gen_eos is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos)

    max_pos_ctx = int(getattr(cfg, "max_position_embeddings", None) or getattr(getattr(cfg, "text_config", None), "max_position_embeddings", None) or 32768)

    def _prepare_inputs(messages: list[dict[str, str]], extra_kwargs: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], int]:
        prompt_text = None
        ex = extra_kwargs or {}
        tmpl_kwargs = dict(ex.get("chat_template_kwargs") or {})
        if ex.get("think") is not None and "enable_thinking" not in tmpl_kwargs:
            tmpl_kwargs["enable_thinking"] = bool(ex["think"])
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                cand = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **tmpl_kwargs,
                )
                if isinstance(cand, str) and cand.strip():
                    prompt_text = cand
            except TypeError:
                try:
                    cand = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    if isinstance(cand, str) and cand.strip():
                        prompt_text = cand
                except Exception:
                    pass
            except Exception:
                pass
        if not prompt_text:
            eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
            added = getattr(tokenizer, "added_tokens_encoder", None) or {}
            if eos_tok == "<|im_end|>" or "<|im_start|>" in added:
                parts = []
                if not messages or messages[0].get("role") != "system":
                    parts.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>")
                for m in messages:
                    parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
                parts.append("<|im_start|>assistant\n")
                prompt_text = "\n".join(parts)
            else:
                prompt_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"
        inp = tokenizer(prompt_text, return_tensors="pt")
        inp.pop("token_type_ids", None)
        prompt_len = int(inp["input_ids"].shape[1])
        return {k: v.to(dev) for k, v in inp.items()}, prompt_len

    def _build_gen_kwargs(
        p_len: int,
        temperature: float,
        top_p: float,
        max_tokens: Optional[int],
        extra_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        eff_max_new = int(max_tokens) if max_tokens is not None else max(512, min(max_pos_ctx - p_len - 32, 32768))
        do_sample = temperature > 1e-4
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": eff_max_new,
            "do_sample": do_sample,
            "eos_token_id": eos,
            "pad_token_id": pad_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if extra_kwargs.get("top_k") is not None:
                gen_kwargs["top_k"] = int(extra_kwargs["top_k"])
            if extra_kwargs.get("min_p") is not None and float(extra_kwargs["min_p"]) > 0.0:
                gen_kwargs["min_p"] = float(extra_kwargs["min_p"])
        if extra_kwargs.get("repeat_penalty") is not None and float(extra_kwargs["repeat_penalty"]) != 1.0:
            gen_kwargs["repetition_penalty"] = float(extra_kwargs["repeat_penalty"])
        return gen_kwargs

    def _gen_fn(
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: Optional[int],
        **extra_kwargs: Any,
    ) -> tuple[str, int, int]:
        inp, p_len = _prepare_inputs(messages, extra_kwargs)
        gen_kwargs = _build_gen_kwargs(p_len, temperature, top_p, max_tokens, extra_kwargs)
        with torch.no_grad():
            out_ids = model.generate(**inp, **gen_kwargs)
        gen_tokens = out_ids[0][p_len:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        return text, p_len, int(gen_tokens.numel())

    def _stream_fn(
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: Optional[int],
        **extra_kwargs: Any,
    ) -> Iterator[str]:
        inp, p_len = _prepare_inputs(messages, extra_kwargs)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = {
            **inp,
            **_build_gen_kwargs(p_len, temperature, top_p, max_tokens, extra_kwargs),
            "streamer": streamer,
        }
        th = threading.Thread(target=lambda: _run_no_grad(model.generate, gen_kwargs), daemon=True)
        th.start()
        for piece in streamer:
            if piece:
                yield piece
        th.join(timeout=5.0)

    def _run_no_grad(fn: Any, kw: dict[str, Any]) -> None:
        with torch.no_grad():
            fn(**kw)

    return InferenceBackend(model_id=model_name, generate_fn=_gen_fn, stream_fn=_stream_fn)


# ---------------------------------------------------------------------------
# FastAPI OpenAI & Ollama-Compatible Application Factory
# ---------------------------------------------------------------------------

def create_openai_app(backend: InferenceBackend, *, api_key: Optional[str] = None) -> FastAPI:
    """Create a FastAPI app exposing OpenAI (/v1/*) and Ollama (/api/*) compatible endpoints."""
    app = FastAPI(title="UltronForge Universal Inference API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not api_key:
            return
        expected = f"Bearer {api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "engine": "UltronForge", "version": __version__, "model": backend.model_id}

    @app.get("/v1/models", dependencies=[Depends(_verify_auth)])
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": backend.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "ultronforge",
                }
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(_verify_auth)])
    def chat_completions(req: ChatCompletionRequest) -> Any:
        msgs = [{"role": m.role, "content": _flatten_content(m.content)} for m in req.messages]
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_name = req.model or backend.model_id

        stop_seqs = [req.stop] if isinstance(req.stop, str) else (list(req.stop) if req.stop else [])
        stop_seqs = [s for s in stop_seqs if s]
        include_usage = bool(isinstance(req.stream_options, dict) and req.stream_options.get("include_usage"))
        extra_params = {
            "top_k": req.top_k,
            "min_p": req.min_p,
            "repeat_penalty": req.repeat_penalty,
            "presence_penalty": req.presence_penalty,
            "reasoning_effort": req.reasoning_effort,
            "think": req.think,
            "chat_template_kwargs": req.chat_template_kwargs,
        }

        if req.stream:
            def _sse() -> Iterator[str]:
                open_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(open_chunk)}\n\n"
                accum = ""
                c_toks_est = 0
                in_think = False
                for tok in backend.stream_tokens(
                    msgs,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    max_tokens=req.max_tokens,
                    extra_params=extra_params,
                ):
                    emit_tok = tok
                    hit_stop = False
                    if stop_seqs:
                        cand_full = accum + tok
                        for st in stop_seqs:
                            pos = cand_full.find(st)
                            if pos != -1:
                                emit_tok = cand_full[len(accum) : pos]
                                hit_stop = True
                                break
                    accum += emit_tok
                    if emit_tok:
                        c_toks_est += 1
                        low_t = emit_tok.lower()
                        delta_obj: dict[str, str] = {}
                        if "<think>" in low_t and "</think>" in low_t:
                            c_part, r_part = _extract_reasoning_and_content(emit_tok)
                            if r_part:
                                delta_obj["reasoning_content"] = r_part
                            if c_part:
                                delta_obj["content"] = c_part
                        elif "<think>" in low_t:
                            in_think = True
                            after = re.split(r"<think>", emit_tok, maxsplit=1, flags=re.IGNORECASE)[-1]
                            if after:
                                delta_obj["reasoning_content"] = after
                        elif "</think>" in low_t:
                            in_think = False
                            before, after = re.split(r"</think>", emit_tok, maxsplit=1, flags=re.IGNORECASE)
                            if before:
                                delta_obj["reasoning_content"] = before
                            if after:
                                delta_obj["content"] = after
                        elif in_think:
                            delta_obj["reasoning_content"] = emit_tok
                        else:
                            delta_obj["content"] = emit_tok
                        if delta_obj:
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                    if hit_stop:
                        break
                end_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_chunk)}\n\n"
                if include_usage:
                    p_est = max(1, sum(len(m["content"].split()) for m in msgs))
                    usage_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {"prompt_tokens": p_est, "completion_tokens": c_toks_est, "total_tokens": p_est + c_toks_est},
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        text, p_toks, c_toks = backend.generate(
            msgs,
            temperature=req.temperature,
            top_p=req.top_p,
            max_tokens=req.max_tokens,
            extra_params=extra_params,
        )
        if stop_seqs:
            for st in stop_seqs:
                pos = text.find(st)
                if pos != -1:
                    text = text[:pos]
        clean_content, reasoning_content = _extract_reasoning_and_content(text)
        msg_payload: dict[str, Any] = {"role": "assistant", "content": clean_content}
        if reasoning_content:
            msg_payload["reasoning_content"] = reasoning_content
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": msg_payload, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
        }

    @app.post("/v1/completions", dependencies=[Depends(_verify_auth)])
    def completions(req: CompletionRequest) -> Any:
        msgs = [{"role": "user", "content": req.prompt}]
        cid = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        text, p_toks, c_toks = backend.generate(msgs, temperature=req.temperature, top_p=req.top_p, max_tokens=req.max_tokens)
        return {
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": req.model or backend.model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
        }

    # --- Ollama-Compatible Endpoints (protected by the same Bearer auth when --api-key is set!) ---
    @app.get("/api/tags", dependencies=[Depends(_verify_auth)])
    def ollama_tags() -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": backend.model_id,
                    "model": backend.model_id,
                    "details": {"family": "ultronforge", "format": "safetensors"},
                }
            ]
        }

    @app.post("/api/chat", dependencies=[Depends(_verify_auth)])
    def ollama_chat(req: OllamaChatRequest) -> Any:
        msgs = [{"role": m.role, "content": _flatten_content(m.content)} for m in req.messages]
        temp = float(req.options.get("temperature", 0.7))
        top_p = float(req.options.get("top_p", 0.95))
        max_toks = int(req.options.get("num_predict", 512))
        if req.stream:
            def _ndjson() -> Iterator[str]:
                for tok in backend.stream_tokens(msgs, temperature=temp, top_p=top_p, max_tokens=max_toks):
                    yield json.dumps({"model": backend.model_id, "message": {"role": "assistant", "content": tok}, "done": False}) + "\n"
                yield json.dumps({"model": backend.model_id, "message": {"role": "assistant", "content": ""}, "done": True}) + "\n"

            return StreamingResponse(_ndjson(), media_type="application/x-ndjson")
        text, _, _ = backend.generate(msgs, temperature=temp, top_p=top_p, max_tokens=max_toks)
        return {"model": backend.model_id, "message": {"role": "assistant", "content": text}, "done": True}

    @app.post("/api/generate", dependencies=[Depends(_verify_auth)])
    def ollama_generate(req: OllamaGenerateRequest) -> Any:
        msgs = [{"role": "user", "content": req.prompt}]
        temp = float(req.options.get("temperature", 0.7))
        top_p = float(req.options.get("top_p", 0.95))
        max_toks = int(req.options.get("num_predict", 512))
        text, _, _ = backend.generate(msgs, temperature=temp, top_p=top_p, max_tokens=max_toks)
        return {"model": backend.model_id, "response": text, "done": True}

    return app


# ---------------------------------------------------------------------------
# Instant Zero-Signup Public HTTPS Tunnel (Cloudflare Quick Tunnel)
# ---------------------------------------------------------------------------

def _ensure_cloudflared() -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    bin_dir = Path("/content/bin") if Path("/content").exists() else (Path.home() / ".ultronforge" / "bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "windows":
        fname, url = "cloudflared.exe", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    elif sys_name == "darwin":
        fname = "cloudflared"
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz" if "arm" in arch else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64.tgz"
    else:
        fname = "cloudflared"
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64" if ("aarch64" in arch or "arm64" in arch) else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    target = bin_dir / fname
    if not target.exists() or target.stat().st_size < 1_000_000:
        print(f"[Tunnel] Downloading cloudflared -> {target}...", flush=True)
        tmp_dl = bin_dir / f".{fname}.ultron.tmp"
        if url.endswith(".tgz"):
            tgz_path = bin_dir / "cloudflared.tgz"
            urllib.request.urlretrieve(url, str(tgz_path))
            with tarfile.open(str(tgz_path), "r:gz") as tf:
                member = next((m for m in tf.getmembers() if m.name.endswith("cloudflared")), None)
                if member is None:
                    raise RuntimeError("cloudflared binary not found inside macOS archive.")
                src_f = tf.extractfile(member)
                assert src_f is not None
                tmp_dl.write_bytes(src_f.read())
            tgz_path.unlink(missing_ok=True)
        else:
            urllib.request.urlretrieve(url, str(tmp_dl))
        if sys_name != "windows":
            tmp_dl.chmod(tmp_dl.stat().st_mode | stat.S_IEXEC)
        os.replace(str(tmp_dl), str(target))
    return target


def launch_tunnel_subprocess(port: int, *, timeout_sec: float = 35.0) -> tuple[subprocess.Popen[str], Optional[str]]:
    """Launch a free zero-signup Cloudflare Quick Tunnel pointing to http://127.0.0.1:<port>.

    Uses `--protocol http2` first (avoids Cloud/Colab UDP/QUIC firewalls), drains stdout on a daemon thread
    so the pipe never deadlocks, and falls back to default auto-protocol if needed.
    """
    cf_bin = _ensure_cloudflared()
    url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _spawn(extra_args: list[str], wait_s: float) -> tuple[subprocess.Popen[str], Optional[str], list[str]]:
        cmd = [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate", *extra_args]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        found: dict[str, Optional[str]] = {"url": None}
        found_ev = threading.Event()
        tail_logs: list[str] = []

        def _drain() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.strip()
                if s:
                    tail_logs.append(s)
                    if len(tail_logs) > 12:
                        tail_logs.pop(0)
                if found["url"] is None:
                    m = url_re.search(line)
                    if m:
                        found["url"] = m.group(0)
                        found_ev.set()

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if found_ev.wait(timeout=0.25):
                break
            if proc.poll() is not None:
                break
        return proc, found["url"], tail_logs

    proc, pub_url, logs = _spawn(["--protocol", "http2"], min(timeout_sec, 25.0))
    if pub_url:
        return proc, pub_url

    # Retry once with default protocol if http2 exited or timed out
    if proc.poll() is None:
        proc.terminate()
    proc2, pub_url2, logs2 = _spawn([], max(15.0, timeout_sec - 15.0))
    if not pub_url2 and (logs2 or logs):
        print(f"[Tunnel] Last cloudflared output: {' | '.join((logs2 or logs)[-3:])}", flush=True)
    return proc2, pub_url2


def find_gguf_file(model_path_or_repo: str | Path) -> Optional[Path]:
    """Locate the primary runnable GGUF weight file (ignoring multimodal mmproj sidecars; preferring split-00001 or largest)."""
    p = Path(str(model_path_or_repo))
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p
    if p.is_dir():
        ggufs = [f for f in sorted(p.rglob("*.gguf")) if "mmproj" not in f.name.lower()]
        if not ggufs:
            ggufs = sorted(p.rglob("*.gguf"))
        if not ggufs:
            return None
        first_splits = [f for f in ggufs if "-00001-of-" in f.name.lower()]
        if first_splits:
            return first_splits[0]
        return max(ggufs, key=lambda f: f.stat().st_size if f.exists() else 0)
    return None


_find_gguf_file = find_gguf_file
ensure_local_model_dir = _ensure_local_model_dir


def get_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU hardware name and VRAM usage via nvidia-smi (with PyTorch/CPU fallback)."""
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3:
                    return {
                        "device_type": "cuda",
                        "gpu_name": parts[0],
                        "vram_used_gb": round(float(parts[1]) / 1024.0, 2),
                        "vram_total_gb": round(float(parts[2]) / 1024.0, 2),
                    }
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            used = torch.cuda.memory_allocated(0) / (1024.0**3)
            return {
                "device_type": "cuda",
                "gpu_name": str(props.name),
                "vram_used_gb": round(used, 2),
                "vram_total_gb": round(props.total_memory / (1024.0**3), 2),
            }
    except Exception:
        pass
    return {
        "device_type": "cpu",
        "gpu_name": f"CPU ({platform.processor() or platform.machine()})",
        "vram_used_gb": 0.0,
        "vram_total_gb": 0.0,
    }


def ensure_llama_cpp_binaries(
    targets: tuple[str, ...] = ("llama-server",),
) -> dict[str, str]:
    """Locate or compile requested `llama.cpp` binaries (`llama-server`, `llama-perplexity`, etc.)."""
    exe_suf = ".exe" if platform.system().lower() == "windows" else ""
    llama_dir = Path("/content/llama.cpp") if Path("/content").exists() else (Path.home() / ".ultronforge" / "llama.cpp")
    found: dict[str, str] = {}
    missing: list[str] = []

    for tgt in targets:
        hit = shutil.which(f"{tgt}{exe_suf}") or shutil.which(tgt)
        if hit:
            found[tgt] = hit
            continue
        cands = [
            llama_dir / "build" / "bin" / f"{tgt}{exe_suf}",
            llama_dir / "build" / "bin" / "Release" / f"{tgt}{exe_suf}",
            llama_dir / "build" / f"{tgt}{exe_suf}",
        ]
        existing = next((c for c in cands if c.exists()), None)
        if existing is not None:
            found[tgt] = str(existing)
        else:
            missing.append(tgt)

    if missing:
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        if not llama_dir.exists():
            print(f"[llama.cpp] Cloning llama.cpp -> {llama_dir}...", flush=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", str(llama_dir)],
                check=True,
            )
        cuda_on = "-DGGML_CUDA=ON" if shutil.which("nvidia-smi") else "-DGGML_CUDA=OFF"
        print(f"[llama.cpp] Configuring CMake ({cuda_on}) for targets: {', '.join(missing)}...", flush=True)
        subprocess.run(
            ["cmake", "-S", str(llama_dir), "-B", f"{llama_dir}/build", cuda_on, "-DLLAMA_CURL=OFF"],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", f"{llama_dir}/build", "--config", "Release", "-j", "4", "--target", *missing],
            check=True,
        )
        for tgt in missing:
            cands = [
                llama_dir / "build" / "bin" / "Release" / f"{tgt}{exe_suf}",
                llama_dir / "build" / "bin" / f"{tgt}{exe_suf}",
                llama_dir / "build" / f"{tgt}{exe_suf}",
            ]
            existing = next((c for c in cands if c.exists()), None)
            if existing is None:
                raise FileNotFoundError(f"Failed to locate compiled llama.cpp binary: {tgt}")
            found[tgt] = str(existing)
    return found


def build_llama_server_command(
    llama_srv: str,
    gguf_file: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_size: int = 8192,
    n_gpu_layers: int = 99,
    parallel: int = 4,
    flash_attn: bool = True,
    kv_cache_type: Optional[str] = "q8_0",
    jinja: bool = True,
    metrics: bool = True,
    offload_ple_to_cpu: bool = True,
    api_key: Optional[str] = None,
) -> list[str]:
    """Construct production `llama-server` CLI arguments (Flash Attention, Q8 KV cache, PLE CPU offload, Jinja templates, parallel slots, metrics)."""
    from ultronforge.core.storage import gguf_has_tensor_name

    cmd = [
        str(llama_srv),
        "-m",
        str(gguf_file),
        "--host",
        str(host),
        "--port",
        str(port),
        "-c",
        str(int(ctx_size)),
        "-ngl",
        str(int(n_gpu_layers)),
        "--parallel",
        str(max(1, int(parallel))),
    ]
    if offload_ple_to_cpu and n_gpu_layers != 0 and gguf_has_tensor_name(gguf_file, "per_layer_token_embd"):
        cmd.extend(["-ot", "per_layer_token_embd=CPU"])
    if flash_attn:
        cmd.extend(["-fa", "on"])
        if kv_cache_type:
            cmd.extend(["-ctk", kv_cache_type, "-ctv", kv_cache_type])
    if jinja:
        cmd.append("--jinja")
    if metrics:
        cmd.append("--metrics")
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def wait_for_server_health(
    root_url: str,
    *,
    proc: Optional[subprocess.Popen[Any]] = None,
    timeout_sec: float = 300.0,
    poll_interval: float = 0.5,
    tail_logs: Optional[list[str]] = None,
) -> bool:
    """Poll `<root_url>/health` until HTTP 200 (gracefully waiting through llama-server HTTP 503 model-loading phase)."""
    import urllib.error

    health_url = f"{root_url.rstrip('/')}/health"
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            snippet = " | ".join((tail_logs or [])[-6:])
            raise RuntimeError(
                f"Inference server exited prematurely with code {proc.returncode}."
                + (f" Last logs: {snippet}" if snippet else "")
            )
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status == 200:
                    return True
        except urllib.error.HTTPError as he:
            # llama-server returns 503 {"error":{"message":"Loading model"}} while loading weights
            if he.code not in (503, 502, 429):
                pass
        except Exception:
            pass
        time.sleep(poll_interval)
    snippet = " | ".join((tail_logs or [])[-6:])
    raise TimeoutError(
        f"Server at {health_url} did not become healthy within {timeout_sec:.0f}s."
        + (f" Last logs: {snippet}" if snippet else "")
    )


class ManagedLlamaServer:
    """Crash-safe `llama-server` lifecycle manager with `/health` readiness gate, pipe-drain, flag fallback & clean teardown."""

    def __init__(
        self,
        gguf_file: str | Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        parallel: int = 4,
        flash_attn: bool = True,
        kv_cache_type: Optional[str] = "q8_0",
        jinja: bool = True,
        metrics: bool = True,
        api_key: Optional[str] = None,
        startup_timeout_sec: float = 360.0,
        echo_logs: bool = False,
        llama_srv_bin: Optional[str] = None,
    ) -> None:
        self.gguf_file = Path(gguf_file)
        self.host = host
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self.parallel = max(1, int(parallel))
        self.flash_attn = flash_attn
        self.kv_cache_type = kv_cache_type if flash_attn else None
        self.jinja = jinja
        self.metrics = metrics
        self.api_key = api_key
        self.startup_timeout_sec = startup_timeout_sec
        self.echo_logs = echo_logs
        self._llama_srv_bin = llama_srv_bin
        self.proc: Optional[subprocess.Popen[str]] = None
        self.tail_logs: list[str] = []
        self.command: list[str] = []

    @property
    def probe_host(self) -> str:
        return "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host

    @property
    def root_url(self) -> str:
        return f"http://{self.probe_host}:{self.port}"

    @property
    def base_url(self) -> str:
        return f"{self.root_url}/v1"

    def _spawn(
        self,
        llama_srv: str,
        *,
        flash_attn: bool,
        jinja: bool,
        kv_cache_type: Optional[str] = "q8_0",
        offload_ple_to_cpu: bool = True,
    ) -> subprocess.Popen[str]:
        self.tail_logs = []
        self.command = build_llama_server_command(
            llama_srv,
            self.gguf_file,
            host=self.host,
            port=self.port,
            ctx_size=self.ctx_size,
            n_gpu_layers=self.n_gpu_layers,
            parallel=self.parallel,
            flash_attn=flash_attn,
            kv_cache_type=kv_cache_type,
            jinja=jinja,
            metrics=self.metrics,
            offload_ple_to_cpu=offload_ple_to_cpu,
            api_key=self.api_key,
        )
        print(f"[Serve GGUF] Launching llama-server on http://{self.host}:{self.port} ({self.gguf_file.name}, parallel={self.parallel}, ctx={self.ctx_size})...", flush=True)
        proc = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _drain() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip("\r\n")
                if s:
                    self.tail_logs.append(s)
                    if len(self.tail_logs) > 80:
                        self.tail_logs.pop(0)
                    if self.echo_logs:
                        print(f"[llama-server] {s}", flush=True)

        threading.Thread(target=_drain, daemon=True).start()
        return proc

    def start(self) -> "ManagedLlamaServer":
        llama_srv = self._llama_srv_bin or ensure_llama_cpp_binaries(("llama-server",))["llama-server"]
        self.proc = self._spawn(llama_srv, flash_attn=self.flash_attn, jinja=self.jinja, kv_cache_type=self.kv_cache_type)
        try:
            wait_for_server_health(
                self.root_url,
                proc=self.proc,
                timeout_sec=self.startup_timeout_sec,
                tail_logs=self.tail_logs,
            )
        except RuntimeError as first_err:
            joined = " ".join(self.tail_logs).lower()
            if (self.flash_attn or self.jinja) and ("invalid" in joined or "unknown" in joined or "error" in joined):
                print("[Serve GGUF] Retrying llama-server with legacy-compatible flags (without -fa/-ctk/--jinja/-ot)...", flush=True)
                self.proc = self._spawn(llama_srv, flash_attn=False, jinja=False, kv_cache_type=None, offload_ple_to_cpu=False)
                wait_for_server_health(
                    self.root_url,
                    proc=self.proc,
                    timeout_sec=self.startup_timeout_sec,
                    tail_logs=self.tail_logs,
                )
            else:
                raise first_err
        print(f"[Serve GGUF] llama-server READY & HEALTHY at {self.base_url}!", flush=True)
        return self

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self) -> "ManagedLlamaServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _start_and_announce_tunnel(port: int, api_key: Optional[str]) -> Optional[subprocess.Popen[str]]:
    tunnel_proc, pub_url = launch_tunnel_subprocess(port)
    if pub_url:
        print("\n" + "=" * 72, flush=True)
        print("ULTRONFORGE PUBLIC OPENAI & OLLAMA-COMPATIBLE TUNNEL LIVE", flush=True)
        print("=" * 72, flush=True)
        print(f"OpenAI Base URL : {pub_url}/v1", flush=True)
        print(f"Ollama Base URL : {pub_url}", flush=True)
        print(f"Health Check    : {pub_url}/health", flush=True)
        if api_key:
            print("API Key         : (configured via --api-key)", flush=True)
        print("=" * 72 + "\n", flush=True)
    else:
        print("[Tunnel] Warning: Could not detect trycloudflare URL within timeout; serving locally.", flush=True)
    return tunnel_proc


def serve_model(
    model_path_or_repo: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    tunnel: bool = False,
    api_key: Optional[str] = None,
    trust_remote_code: bool = False,
    low_vram: bool = True,
    ctx_size: int = 8192,
    parallel: int = 4,
    hf_token: Optional[str] = None,
) -> None:
    """Serve any GGUF or Hugging Face URL/Repo ID via OpenAI/Ollama-compatible API (+ optional public Tunnel)."""
    resolved_local = _ensure_local_model_dir(model_path_or_repo, hf_token=hf_token)
    gguf_file = find_gguf_file(resolved_local)
    tunnel_proc: Optional[subprocess.Popen[str]] = None

    try:
        if gguf_file is not None:
            # Native high-speed GGUF OpenAI-compatible serving via ManagedLlamaServer:
            # Scale total `-c` by `--parallel` so every concurrent slot gets >= 4,096 tokens (no HTTP 400!),
            # and wait for `/health == 200` BEFORE opening the Cloudflare Tunnel!
            par_slots = max(1, int(parallel))
            total_server_ctx = max(int(ctx_size), 4096 * par_slots)
            with ManagedLlamaServer(
                gguf_file,
                host=host,
                port=port,
                ctx_size=total_server_ctx,
                n_gpu_layers=99,
                parallel=par_slots,
                flash_attn=True,
                jinja=True,
                metrics=True,
                api_key=api_key,
                echo_logs=True,
            ) as srv:
                if tunnel:
                    tunnel_proc = _start_and_announce_tunnel(port, api_key)
                print("[Serve GGUF] Server is LIVE! Press Stop (or Ctrl+C) to shut down cleanly.", flush=True)
                try:
                    while srv.proc is not None and srv.proc.poll() is None:
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    print("\n[Serve GGUF] Shutting down llama-server & tunnel...", flush=True)
        else:
            import uvicorn

            backend = build_torch_backend(
                resolved_local,
                trust_remote_code=trust_remote_code,
                low_vram=low_vram,
                hf_token=hf_token,
            )
            api_app = create_openai_app(backend, api_key=api_key)
            print(f"[Serve] Starting OpenAI & Ollama-Compatible API on http://{host}:{port} (model={backend.model_id})", flush=True)

            # Run uvicorn inside a dedicated worker thread with its own event loop so it works
            # seamlessly inside Google Colab / Jupyter notebooks (where an asyncio loop is already running!)
            uv_cfg = uvicorn.Config(api_app, host=host, port=port, log_level="info")
            uv_srv = uvicorn.Server(uv_cfg)
            uv_srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            srv_err: list[BaseException] = []

            def _run_uvicorn() -> None:
                try:
                    uv_srv.run()
                except BaseException as exc:
                    srv_err.append(exc)

            srv_thread = threading.Thread(target=_run_uvicorn, daemon=True)
            srv_thread.start()

            # Wait until HTTP port is bound & listening BEFORE opening Cloudflare tunnel!
            wait_deadline = time.time() + 15.0
            while not uv_srv.started and srv_thread.is_alive() and time.time() < wait_deadline:
                time.sleep(0.1)
            if srv_err:
                raise srv_err[0]

            if tunnel:
                tunnel_proc = _start_and_announce_tunnel(port, api_key)

            print("[Serve] Server is LIVE! Press Stop (or Ctrl+C) to shut down cleanly.", flush=True)
            try:
                while srv_thread.is_alive():
                    srv_thread.join(timeout=0.5)
            except KeyboardInterrupt:
                print("\n[Serve] Shutting down server & tunnel...", flush=True)
            finally:
                uv_srv.should_exit = True
                srv_thread.join(timeout=5.0)
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
