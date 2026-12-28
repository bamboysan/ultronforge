"""Comprehensive tests for Full-Mode Uncapped Evaluation, Native Modelfile/Server Parity,
IQ4_NL BRECQ/JSD Support, 24GB VRAM Fit Tier, and Non-Silent Fase 2/4 Telemetry.
"""

from __future__ import annotations

import http.server
import json
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from typer.testing import CliRunner

from ultronforge.cli import app as cli_app
from ultronforge.compress.gguf_brecq import (
    SUPPORTED_REFINER_ID_TO_NAME,
    refine_gguf_inplace_from_checkpoint,
)
from ultronforge.compress.gguf_jsd import _UNPACKABLE_TYPES, distill_gguf_file_inplace
from ultronforge.compress.gguf_knapsack import (
    VRAM_24GB_FIT_TARGET_GB,
    resolve_tier_target_gb,
)
from ultronforge.compress.gguf_obc import (
    GGML_NAME_TO_ID,
    GGML_TYPE_IQ4_NL,
    KVALUES_IQ4NL,
    pack_ggml_tensor,
    pack_iq4_nl_blocks,
    quantize_obc_ggml,
    read_gguf_metadata,
    scale_ggml_superblock_headers_inplace,
    unpack_ggml_tensor,
    unpack_iq4_nl_blocks,
    write_minimal_gguf_v3,
)
from ultronforge.compress.gguf_stream_writer import DIRECT_GGML_TYPES
from ultronforge.compress.quantize import generate_ollama_modelfile
from ultronforge.config import CompressionConfig, ForgeRecipe, ModelSourceSpec, QuantizationConfig
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.eval.frontier_suite import (
    EvalItem,
    build_openai_telemetry_client,
    detect_repetition_loop,
    load_frontier_suite_items,
    resolve_model_eval_params,
)
from ultronforge.eval.hf_evaluator import (
    evaluate_hf_repo,
    resolve_vram_aware_ctx_and_concurrency,
)
from ultronforge.hub.publisher import (
    render_frontier_benchmark_markdown,
    write_publish_bundle_metadata,
)
from ultronforge.runner import _make_stage_report, _normalize_stage_report
from ultronforge.serve.server import (
    ChatCompletionRequest,
    InferenceBackend,
    create_openai_app,
)


# ---------------------------------------------------------------------------
# 1. Universal Model-Native Parameter Auto-Resolver & Uncapped Full Mode
# ---------------------------------------------------------------------------


def test_resolve_model_eval_params_thinking_native_gguf_and_deterministic(tmp_path: Path) -> None:
    # A. Qwen4 thinking model (no generation_config.json -> official arch fallback)
    qwen_dir = tmp_path / "qwen4_think"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe_text", "max_position_embeddings": 131072}),
        encoding="utf-8",
    )
    (qwen_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% if enable_thinking %}<think>{% endif %}{{ messages }}"}),
        encoding="utf-8",
    )

    p_on = resolve_model_eval_params(model_dir_or_gguf=qwen_dir, eval_mode="full", thinking="auto", sampling="native")
    assert p_on.is_thinking_model is True
    assert p_on.thinking_enabled is True
    assert p_on.native_ctx == 131072
    assert p_on.sampling_params["temperature"] == 1.0
    assert p_on.sampling_params["top_p"] == 0.95
    assert p_on.sampling_params["top_k"] == 20
    assert p_on.sampling_params["min_p"] == 0.0
    assert p_on.sampling_params["repeat_penalty"] == 1.0
    assert p_on.sampling_params["presence_penalty"] == 0.0
    assert p_on.max_tokens_policy == "unlimited"
    assert p_on.reasoning_budget_policy == "unlimited"
    assert p_on.eval_mode == "full"

    # B. Thinking explicitly OFF on Qwen4
    p_off = resolve_model_eval_params(model_dir_or_gguf=qwen_dir, eval_mode="full", thinking="off", sampling="native")
    assert p_off.thinking_enabled is False
    assert p_off.sampling_params["temperature"] == 0.7
    assert p_off.sampling_params["top_p"] == 0.80
    assert p_off.sampling_params["top_k"] == 20
    assert p_off.sampling_params["presence_penalty"] == 1.5
    assert p_off.extra_body.get("chat_template_kwargs") == {"enable_thinking": False}
    assert p_off.extra_body.get("think") is False

    # C. Explicit generation_config.json takes precedence in native sampling mode
    custom_dir = tmp_path / "custom_gen"
    custom_dir.mkdir()
    (custom_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "max_position_embeddings": 65536}),
        encoding="utf-8",
    )
    (custom_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "temperature": 0.82,
                "top_p": 0.91,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.08,
                "presence_penalty": 0.25,
            }
        ),
        encoding="utf-8",
    )
    p_gen = resolve_model_eval_params(model_dir_or_gguf=custom_dir, sampling="native")
    assert any("generation_config.json" in note for note in p_gen.source_notes)
    assert p_gen.sampling_params["temperature"] == pytest.approx(0.82)
    assert p_gen.sampling_params["top_p"] == pytest.approx(0.91)
    assert p_gen.sampling_params["top_k"] == 40
    assert p_gen.sampling_params["min_p"] == pytest.approx(0.05)
    assert p_gen.sampling_params["repeat_penalty"] == pytest.approx(1.08)
    assert p_gen.sampling_params["presence_penalty"] == pytest.approx(0.25)

    # D. Explicit deterministic opt-in
    p_det = resolve_model_eval_params(model_dir_or_gguf=custom_dir, sampling="deterministic")
    assert p_det.sampling_params["temperature"] == 0.0
    assert p_det.sampling_params["top_p"] == 1.0
    assert p_det.sampling_params["repeat_penalty"] == 1.0
    assert "top_k" not in p_det.sampling_params
    assert "min_p" not in p_det.sampling_params

    # E. DeepSeek-R1 fallback
    ds_params = resolve_model_eval_params(model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")
    assert ds_params.is_thinking_model is True
    assert ds_params.thinking_enabled is True
    assert ds_params.sampling_params["temperature"] == pytest.approx(0.6)
    assert ds_params.sampling_params["top_p"] == pytest.approx(0.95)

    # F. Standalone GGUF metadata inspection (read_gguf_metadata + resolve_model_eval_params)
    gguf_p = tmp_path / "standalone_qwen.gguf"
    w = torch.randn(32, 32)
    write_minimal_gguf_v3(
        gguf_p,
        {
            "general.architecture": "qwen3moe",
            "qwen3moe.context_length": 65536,
            "tokenizer.chat_template": "{% for m in messages %}<think>{{ m.content }}</think>{% endfor %}",
        },
        [("blk.0.attn_q.weight", (32, 32), GGML_NAME_TO_ID["Q8_0"], pack_ggml_tensor(w, "Q8_0"))],
    )
    meta = read_gguf_metadata(gguf_p)
    assert meta["general.architecture"] == "qwen3moe"
    assert meta["qwen3moe.context_length"] == 65536
    assert "<think>" in meta["tokenizer.chat_template"]

    p_gguf = resolve_model_eval_params(model_dir_or_gguf=gguf_p, eval_mode="full", thinking="auto", sampling="native")
    assert p_gguf.is_thinking_model is True
    assert p_gguf.thinking_enabled is True
    assert p_gguf.native_ctx == 65536
    assert p_gguf.sampling_params["temperature"] == 1.0
    assert p_gguf.sampling_params["top_p"] == 0.95


# ---------------------------------------------------------------------------
# 2. Streaming SSE Client, Dual TTFT, Loop Abort, Truncation & 400/422 Stripping
# ---------------------------------------------------------------------------


def test_openai_streaming_client_dual_ttft_truncation_loop_guard_and_staged_stripping() -> None:
    # Verify healthy long non-repeating reasoning text does NOT trigger loop guard
    healthy_long = " ".join(f"Step {i}: compute value {i * 17 + 3} and check residual." for i in range(120))
    assert detect_repetition_loop(healthy_long) is False
    loop_str = ("This exact degenerate sentence repeats forever and never terminates! ") * 10
    assert detect_repetition_loop(loop_str) is True

    seen_payloads: list[dict[str, Any]] = []

    class _MockSSEServer(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            prompt = body["messages"][-1]["content"]

            # Staged HTTP 422 -> 400 vendor stripping test
            if prompt == "STAGE_STRIP":
                if "chat_template_kwargs" in body or "think" in body:
                    self.send_response(422)
                    self.end_headers()
                    self.wfile.write(b'{"error":"unsupported chat_template_kwargs"}')
                    return
                if "top_k" in body or "min_p" in body or "repeat_penalty" in body:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":"unsupported top_k"}')
                    return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def _send_sse(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            if prompt == "DUAL_TTFT":
                _send_sse({"choices": [{"delta": {"reasoning_content": "Thinking step 1... "}, "finish_reason": None}]})
                time.sleep(0.03)
                _send_sse({"choices": [{"delta": {"reasoning_content": "step 2."}, "finish_reason": None}]})
                time.sleep(0.03)
                _send_sse({"choices": [{"delta": {"content": "Final: 42"}, "finish_reason": None}]})
                _send_sse(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 22},
                    }
                )
            elif prompt == "INLINE_THINK":
                _send_sse({"choices": [{"delta": {"content": "<think>reason here"}, "finish_reason": None}]})
                time.sleep(0.025)
                _send_sse({"choices": [{"delta": {"content": "</think>Answer: C"}, "finish_reason": "stop"}]})
            elif prompt == "TRUNC_THINK":
                _send_sse({"choices": [{"delta": {"content": "<think>still reasoning with no end"}, "finish_reason": "length"}]})
            elif prompt == "LOOP_ABORT":
                chunk = "This exact pathological repeating sentence is over forty characters long! "
                for _ in range(30):
                    try:
                        _send_sse({"choices": [{"delta": {"content": chunk}, "finish_reason": None}]})
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                _send_sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            else:
                _send_sse({"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]})

            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEServer)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Full mode with slot_ctx=32768 -> NO 65% reasoning_budget_tokens, uncapped max_tokens!
        eval_params = resolve_model_eval_params(model_id="Qwen/Qwen4-35B", eval_mode="full", thinking="auto")
        client = build_openai_telemetry_client(
            f"http://127.0.0.1:{port}/v1",
            eval_params=eval_params,
            slot_ctx=32768,
            eval_mode="full",
            stream=True,
        )

        # A. Dual TTFT + reasoning_content separation + ZERO reasoning_budget_tokens + uncapped max_tokens
        tel_dual = client(EvalItem(suite="math_500", item_id="d1", prompt="DUAL_TTFT", max_tokens=512))
        assert tel_dual.error is None
        assert tel_dual.ttft_ms > 0.0
        assert tel_dual.ttft_answer_ms >= tel_dual.ttft_ms
        assert "Thinking step 1" in tel_dual.reasoning_text
        assert tel_dual.final_text == "Final: 42"
        assert tel_dual.thinking_chars == len(tel_dual.reasoning_text)
        assert tel_dual.final_chars == len("Final: 42")
        assert tel_dual.truncated is False
        assert tel_dual.truncated_in_think is False
        assert tel_dual.loop_detected is False
        assert tel_dual.completion_tokens == 22
        first_body = seen_payloads[0]
        assert first_body["stream"] is True
        assert "reasoning_budget_tokens" not in first_body
        assert first_body["max_tokens"] > 30000  # NOT capped at 512!

        # B. Inline <think>...</think> streaming
        tel_inline = client(EvalItem(suite="mmlu", item_id="d2", prompt="INLINE_THINK", max_tokens=512))
        assert tel_inline.reasoning_text == "reason here"
        assert tel_inline.final_text == "Answer: C"
        assert tel_inline.ttft_answer_ms >= tel_inline.ttft_ms

        # C. Truncated inside <think>
        tel_trunc = client(EvalItem(suite="gpqa_diamond", item_id="d3", prompt="TRUNC_THINK", max_tokens=512))
        assert tel_trunc.truncated is True
        assert tel_trunc.truncated_in_think is True
        assert tel_trunc.final_chars == 0

        # D. Repetition-loop safety guard aborts runaway stream cleanly
        tel_loop = client(EvalItem(suite="ifeval", item_id="d4", prompt="LOOP_ABORT", max_tokens=512))
        assert tel_loop.loop_detected is True
        assert tel_loop.finish_reason == "loop_abort"
        assert tel_loop.error is None

        # E. Staged HTTP 422 -> 400 stripping on Thinking OFF payload (has chat_template_kwargs + top_k)
        seen_payloads.clear()
        off_params = resolve_model_eval_params(model_id="Qwen/Qwen4-35B", eval_mode="full", thinking="off")
        client_strip = build_openai_telemetry_client(
            f"http://127.0.0.1:{port}/v1",
            eval_params=off_params,
            slot_ctx=None,
            eval_mode="full",
            stream=True,
        )
        tel_strip = client_strip(EvalItem(suite="mmlu", item_id="d5", prompt="STAGE_STRIP", max_tokens=512))
        assert tel_strip.error is None
        assert tel_strip.final_text == "OK"
        assert len(seen_payloads) >= 3
        assert "max_tokens" not in seen_payloads[0]  # slot_ctx=None omits max_tokens completely!
        assert "chat_template_kwargs" in seen_payloads[0]
        assert "chat_template_kwargs" not in seen_payloads[-1]
        assert "think" not in seen_payloads[-1]
        assert "top_k" not in seen_payloads[-1] and "min_p" not in seen_payloads[-1] and "repeat_penalty" not in seen_payloads[-1]
        # Cached unsupported keys -> second request succeeds on the VERY FIRST try!
        seen_payloads.clear()
        tel_strip2 = client_strip(EvalItem(suite="mmlu", item_id="d6", prompt="STAGE_STRIP", max_tokens=512))
        assert tel_strip2.final_text == "OK"
        assert len(seen_payloads) == 1
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. VRAM-Aware Context & Concurrency + LongCtx Depths
# ---------------------------------------------------------------------------


def test_vram_aware_ctx_and_concurrency_never_cramps_to_4k() -> None:
    # A. 24 GB GPU with 20.5 GB artifact & 131K native_ctx -> scales concurrency to 1, generous per-slot ctx!
    plan_24 = resolve_vram_aware_ctx_and_concurrency(
        ctx_size="auto",
        requested_concurrency=None,
        native_ctx=131072,
        artifact_size_gb=20.5,
        vram_total_gb=24.0,
        kv_cache="q8_0",
    )
    assert plan_24["per_slot_ctx"] >= 16384
    assert plan_24["concurrency"] == 1
    assert plan_24["total_server_ctx"] == plan_24["per_slot_ctx"] * plan_24["concurrency"]

    # B. 80 GB GPU with 20.5 GB artifact -> high per-slot ctx AND multi-slot concurrency
    plan_80 = resolve_vram_aware_ctx_and_concurrency(
        ctx_size="auto",
        requested_concurrency=None,
        native_ctx=131072,
        artifact_size_gb=20.5,
        vram_total_gb=80.0,
        kv_cache="q8_0",
    )
    assert plan_80["per_slot_ctx"] >= 32768
    assert plan_80["concurrency"] >= 2

    # C. Explicit `--ctx-size native` on tight 24 GB VRAM emits warning & safely clamps
    plan_native_tight = resolve_vram_aware_ctx_and_concurrency(
        ctx_size="native",
        requested_concurrency=None,
        native_ctx=131072,
        artifact_size_gb=21.5,
        vram_total_gb=24.0,
        kv_cache="f16",
    )
    assert len(plan_native_tight["warnings"]) >= 1
    assert plan_native_tight["concurrency"] == 1
    assert plan_native_tight["per_slot_ctx"] >= 8192

    # D. Explicit `--ctx-size native` when VRAM has room uses full native_ctx with no warning
    plan_native_ok = resolve_vram_aware_ctx_and_concurrency(
        ctx_size="native",
        requested_concurrency=None,
        native_ctx=32768,
        artifact_size_gb=4.0,
        vram_total_gb=24.0,
        kv_cache="q8_0",
    )
    assert plan_native_ok["per_slot_ctx"] == 32768
    assert plan_native_ok["warnings"] == []

    # E. Explicit integer ctx_size=16384 is treated as PER-SLOT (never silently divided to 4096!)
    plan_explicit = resolve_vram_aware_ctx_and_concurrency(
        ctx_size=16384,
        requested_concurrency=2,
        native_ctx=131072,
        artifact_size_gb=8.0,
        vram_total_gb=24.0,
        kv_cache="q8_0",
    )
    assert plan_explicit["per_slot_ctx"] == 16384
    assert plan_explicit["total_server_ctx"] == 16384 * plan_explicit["concurrency"]

    # F. Deep LongCtx needle-in-a-haystack depths respect slot_ctx ceiling
    items_deep = load_frontier_suite_items(
        "bbh_longctx",
        14,
        offline_fixtures=True,
        longctx_depths=[4096, 16384, 65536],
        slot_ctx=16384,
    )
    longctx_items = [it for it in items_deep if it.metadata.get("sub_kind") == "needle"]
    assert len(longctx_items) == 3
    depths_used = [int(it.metadata["target_context_tokens"]) for it in longctx_items]
    assert depths_used[0] == 4096
    assert max(depths_used) < 16384  # 65536 safely capped below slot_ctx=16384!
    assert len(longctx_items[1].prompt) > len(longctx_items[0].prompt)


# ---------------------------------------------------------------------------
# 4. Remote --api-url + --api-key + --api-model Path & Transparency Metadata
# ---------------------------------------------------------------------------


def test_remote_api_url_with_api_key_api_model_and_cli_flags(tmp_path: Path) -> None:
    seen_headers: list[str] = []
    seen_models: list[str] = []

    class _MockRemoteRuntime(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen_headers.append(self.headers.get("Authorization", ""))
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_models.append(str(body.get("model", "")))

            # Return valid SSE response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            evt1 = {"choices": [{"delta": {"reasoning_content": "checking..."}, "finish_reason": None}]}
            evt2 = {"choices": [{"delta": {"content": "Answer: yes"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 6}}
            self.wfile.write(f"data: {json.dumps(evt1)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(evt2)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockRemoteRuntime)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_dir = tmp_path / "remote_eval"
        report = evaluate_hf_repo(
            "org/my-model-gguf",
            profile="quick",
            suites=["bbh_longctx"],
            offline_fixtures=True,
            publish_to_hf=False,
            resume_dir=out_dir,
            eval_mode="full",
            thinking="auto",
            sampling="native",
            max_tokens="unlimited",
            reasoning_budget="unlimited",
            ctx_size="auto",
            kv_cache="q8_0",
            api_url=f"http://127.0.0.1:{port}/v1",
            api_key="colab-secret-token",
            api_model="ollama-custom/qwen4:35b",
            concurrency=1,
            measure_ppl=False,
        )
        assert seen_headers and all(h == "Bearer colab-secret-token" for h in seen_headers)
        assert seen_models and all(m == "ollama-custom/qwen4:35b" for m in seen_models)

        # Verify eval_summary.json & eval_details.jsonl transparency metadata
        summary_p = out_dir / "eval_summary.json"
        details_p = out_dir / "eval_details.jsonl"
        assert summary_p.exists() and details_p.exists()
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        assert summary["eval_config"]["eval_mode"] == "full"
        assert summary["eval_config"]["kv_cache_type"] == "q8_0"
        assert "sampling_params" in summary["eval_config"]
        assert "truncation_count" in summary["telemetry"]
        assert "truncation_rate_pct" in summary["telemetry"]
        assert "loop_detected_count" in summary["telemetry"]
        assert "ttft_answer_ms_p50" in summary["telemetry"]

        row = json.loads(details_p.read_text(encoding="utf-8").splitlines()[0])
        for key in ("truncated", "truncated_in_think", "loop_detected", "thinking_chars", "final_chars", "ttft_answer_ms"):
            assert key in row

        # Verify README markdown scorecard transparency + >2% truncation warning
        report_warn = json.loads(json.dumps(report))
        report_warn["telemetry"]["truncation_count"] = 3
        report_warn["telemetry"]["truncation_rate_pct"] = 15.0
        md = render_frontier_benchmark_markdown(report_warn)
        assert "Eval Mode" in md and "KV Cache" in md and "Truncations / Loop Aborts" in md and "First Answer:" in md
        assert "15.00%" in md and "truncation" in md.lower()
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify CLI exposes all new flags without breaking backward compatibility
    import re

    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["eval-hf", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert help_res.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    for flag in (
        "--eval-mode",
        "--thinking",
        "--sampling",
        "--max-tokens",
        "--reasoning-budget",
        "--ctx-size",
        "--kv-cache",
        "--api-model",
        "--longctx-depths",
        "--api-url",
        "--api-key",
    ):
        assert flag in clean_help, f"Missing CLI flag {flag} in eval-hf --help"


# ---------------------------------------------------------------------------
# 5. Native Ollama Modelfile & Server Parity
# ---------------------------------------------------------------------------


def test_ollama_modelfile_preserves_native_gguf_template_and_server_parity() -> None:
    # A. Modern thinking/tool model -> OMITS TEMPLATE (uses embedded GGUF chat_template!), num_ctx=32768, native params
    mf_modern = generate_ollama_modelfile(
        "Qwen4-35B-ULTRON_GGUF_DYNAMIC.gguf",
        raw_cfg={"model_type": "qwen4_moe_text", "max_position_embeddings": 131072},
        tokenizer_cfg={"chat_template": "{% if tools %}<tools>{% endif %}<think>{{ messages }}</think>"},
        generation_cfg={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
    )
    assert "\nTEMPLATE " not in mf_modern
    assert "embedded GGUF tokenizer.chat_template" in mf_modern
    assert "PARAMETER num_ctx 32768" in mf_modern
    assert "PARAMETER temperature 1.0" in mf_modern
    assert "PARAMETER top_p 0.95" in mf_modern
    assert "PARAMETER top_k 20" in mf_modern

    # B. Modern model with smaller native context clamps num_ctx to max_position_embeddings
    mf_clamp = generate_ollama_modelfile(
        "gemma3-4b.gguf",
        raw_cfg={"model_type": "gemma3_text", "max_position_embeddings": 8192},
    )
    assert "\nTEMPLATE " not in mf_clamp
    assert "PARAMETER num_ctx 8192" in mf_clamp

    # C. Legacy model without chat_template still gets fallback ChatML TEMPLATE
    mf_legacy = generate_ollama_modelfile(
        "legacy-qwen2.gguf",
        raw_cfg={"model_type": "qwen2", "max_position_embeddings": 32768},
    )
    assert 'TEMPLATE """' in mf_legacy and "<|im_start|>" in mf_legacy

    # D. server.py ChatCompletionRequest defaults max_tokens=None, forwards extended params & preserves reasoning_content
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    assert req.max_tokens is None

    captured_kwargs: dict[str, Any] = {}

    def _mock_gen(
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: Any,
        **kwargs: Any,
    ) -> tuple[str, int, int]:
        captured_kwargs.update(
            {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                **kwargs,
            }
        )
        return "<think>internal chain of thought</think>Final concise answer.", 10, 12

    backend = InferenceBackend("mock-thinking-model", _mock_gen)
    app = create_openai_app(backend)
    client = TestClient(app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-thinking-model",
            "messages": [{"role": "user", "content": "Solve it"}],
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.5,
            "reasoning_effort": "high",
            "think": True,
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    msg = data["choices"][0]["message"]
    assert msg["reasoning_content"] == "internal chain of thought"
    assert msg["content"] == "Final concise answer."
    assert captured_kwargs["max_tokens"] is None
    assert captured_kwargs["top_k"] == 20
    assert captured_kwargs["presence_penalty"] == 0.5
    assert captured_kwargs["reasoning_effort"] == "high"
    assert captured_kwargs["think"] is True
    assert captured_kwargs["chat_template_kwargs"] == {"enable_thinking": True}

    # Streaming SSE preserves reasoning_content delta before content delta
    resp_sse = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-thinking-model",
            "messages": [{"role": "user", "content": "Stream it"}],
            "stream": True,
        },
    )
    assert resp_sse.status_code == 200
    sse_reasoning: list[str] = []
    sse_content: list[str] = []
    for line in resp_sse.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            evt = json.loads(line[6:])
            delta = (evt.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("reasoning_content"):
                sse_reasoning.append(str(delta["reasoning_content"]))
            if delta.get("content"):
                sse_content.append(str(delta["content"]))
    assert "".join(sse_reasoning) == "internal chain of thought"
    assert "".join(sse_content) == "Final concise answer."


# ---------------------------------------------------------------------------
# 6. IQ4_NL Pack/Unpack, OBC/DCD/BRECQ/JSD, 24GB Tier & Non-Silent Telemetry
# ---------------------------------------------------------------------------


def test_iq4_nl_bit_exact_roundtrip_brecq_jsd_vram24gb_and_non_silent_telemetry(tmp_path: Path) -> None:
    torch.manual_seed(42)

    # A. Bit-exact IQ4_NL pack/unpack matching llama.cpp `dequantize_row_iq4_nl`
    w = torch.randn(16, 64) * 0.25
    raw_iq4 = pack_iq4_nl_blocks(w)
    assert len(raw_iq4) == (w.numel() // 32) * 18

    # Independently verify first block layout: 2-byte fp16 scale `d` + 16 nibble bytes (low=0..15, high=16..31)
    d0 = float(np.frombuffer(raw_iq4[:2], dtype=np.float16)[0])
    qs0 = np.frombuffer(raw_iq4[2:18], dtype=np.uint8)
    expected_b0 = np.empty(32, dtype=np.float32)
    expected_b0[:16] = d0 * KVALUES_IQ4NL[qs0 & 0x0F]
    expected_b0[16:] = d0 * KVALUES_IQ4NL[qs0 >> 4]

    rec_iq4 = unpack_iq4_nl_blocks(raw_iq4, tuple(w.shape))
    assert np.allclose(rec_iq4.reshape(-1)[:32].numpy(), expected_b0, atol=1e-6)
    cos = float(torch.nn.functional.cosine_similarity(w.reshape(-1), rec_iq4.reshape(-1), dim=0).item())
    assert cos > 0.992

    # 1-homogeneous scale header patching works bit-exactly on IQ4_NL
    scaled_raw = scale_ggml_superblock_headers_inplace(raw_iq4, GGML_TYPE_IQ4_NL, 1.25)
    rec_scaled = unpack_ggml_tensor(scaled_raw, tuple(w.shape), "IQ4_NL")
    assert torch.allclose(rec_scaled, rec_iq4 * 1.25, rtol=2e-3, atol=2e-3)

    # B. OBC + Exact DCD + Scale Self-Distillation strictly improves activation-weighted MSE on IQ4_NL
    x_cal = torch.randn(32, 64) * 0.3
    x_cal[:, 0] *= 12.0
    x_cal[:, 5] *= 9.0
    _, rec_obc, metrics_obc = quantize_obc_ggml(w, "IQ4_NL", calib_x=x_cal, dcd_sweeps=2, distill_steps=30, device="cpu")
    mse_stock = float(((x_cal @ w.T - x_cal @ rec_iq4.T) ** 2).mean().item())
    mse_obc = float(((x_cal @ w.T - x_cal @ rec_obc.T) ** 2).mean().item())
    assert mse_obc <= mse_stock
    assert metrics_obc["mse_reduction_ratio"] >= 1.0

    # C. Registration checks in BRECQ, JSD & Direct GGUF stream writer
    assert SUPPORTED_REFINER_ID_TO_NAME[GGML_TYPE_IQ4_NL] == "IQ4_NL"
    assert "IQ4_NL" in _UNPACKABLE_TYPES
    assert "IQ4_NL" in DIRECT_GGML_TYPES

    # D. End-to-end In-Place BRECQ & JSD on an IQ4_NL GGUF v3 checkpoint
    d, inter, nh, nkv, hd, vocab = 64, 64, 4, 2, 16, 32
    src = tmp_path / "iq4_src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": nh,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "vocab_size": vocab,
            }
        ),
        encoding="utf-8",
    )
    emb = torch.randn(vocab, d) * 0.25
    emb[:, 0] *= 10.0
    sd = {
        "model.embed_tokens.weight": emb,
        "model.layers.0.input_layernorm.weight": torch.ones(d),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(nh * hd, d) * 0.08,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(nkv * hd, d) * 0.08,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(nkv * hd, d) * 0.08,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d, nh * hd) * 0.08,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(d),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, d) * 0.08,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, d) * 0.08,
        "model.layers.0.mlp.down_proj.weight": torch.randn(d, inter) * 0.08,
        "model.norm.weight": torch.ones(d),
    }
    save_file(sd, str(src / "model.safetensors"))

    gguf_iq4 = tmp_path / "tiny_iq4_nl.gguf"
    specs = [
        ("token_embd.weight", (d, vocab), GGML_NAME_TO_ID["Q8_0"], pack_ggml_tensor(sd["model.embed_tokens.weight"], "Q8_0")),
        ("blk.0.attn_norm.weight", (d,), GGML_NAME_TO_ID["F32"], pack_ggml_tensor(sd["model.layers.0.input_layernorm.weight"], "F32")),
        ("blk.0.attn_q.weight", (d, nh * hd), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.self_attn.q_proj.weight"])),
        ("blk.0.attn_k.weight", (d, nkv * hd), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.self_attn.k_proj.weight"])),
        ("blk.0.attn_v.weight", (d, nkv * hd), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.self_attn.v_proj.weight"])),
        ("blk.0.attn_output.weight", (nh * hd, d), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.self_attn.o_proj.weight"])),
        ("blk.0.ffn_norm.weight", (d,), GGML_NAME_TO_ID["F32"], pack_ggml_tensor(sd["model.layers.0.post_attention_layernorm.weight"], "F32")),
        ("blk.0.ffn_gate.weight", (d, inter), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.mlp.gate_proj.weight"])),
        ("blk.0.ffn_up.weight", (d, inter), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.mlp.up_proj.weight"])),
        ("blk.0.ffn_down.weight", (inter, d), GGML_TYPE_IQ4_NL, pack_iq4_nl_blocks(sd["model.layers.0.mlp.down_proj.weight"])),
        ("output_norm.weight", (d,), GGML_NAME_TO_ID["F32"], pack_ggml_tensor(sd["model.norm.weight"], "F32")),
    ]
    write_minimal_gguf_v3(gguf_iq4, {"general.architecture": "qwen2"}, specs)

    brecq_res = refine_gguf_inplace_from_checkpoint(
        gguf_iq4,
        src,
        num_calib_seqs=4,
        seq_len=12,
        dcd_sweeps=1,
        distill_steps=15,
        device="cpu",
    )
    assert brecq_res["patched_tensors"] >= 1
    assert brecq_res["mean_mse_reduction_ratio"] > 1.0

    jsd_res = distill_gguf_file_inplace(gguf_iq4, src, steps=8, device="cpu")
    assert "applied" in jsd_res and "patched_tensors" in jsd_res

    # E. vram_24gb_fit tier resolution & resource estimator
    cc = CompressionConfig(tier="vram_24gb_fit")
    assert cc.tier == "vram_24gb_fit"
    assert 20.5 <= VRAM_24GB_FIT_TARGET_GB <= 21.5
    t_gb, t_bpw = resolve_tier_target_gb("vram_24gb_fit", 35.0)
    assert t_gb == pytest.approx(VRAM_24GB_FIT_TARGET_GB) and t_bpw is None
    e_gb, e_bpw = resolve_tier_target_gb("vram_24gb_fit", 35.0, explicit_target_gb=18.5)
    assert e_gb == pytest.approx(18.5) and e_bpw is None
    b_gb, b_bpw = resolve_tier_target_gb("balanced_parity", 35.0)
    assert b_gb is None and b_bpw == pytest.approx(2.85)

    rec_24 = ForgeRecipe(
        name="demo-35b",
        source=ModelSourceSpec(input="org/demo-35b-moe", param_billions=35.0),
        compress=CompressionConfig(
            tier="vram_24gb_fit",
            quantization=QuantizationConfig(target_format="ULTRON_GGUF_DYNAMIC"),
        ),
    )
    est = estimate_recipe_resources(rec_24)
    assert est.artifact_sizes_gb["ULTRON_GGUF_DYNAMIC"] == pytest.approx(VRAM_24GB_FIT_TARGET_GB)

    # F. Non-silent structured Fase 2 & Fase 4 telemetry persisted into ultron_manifest.json
    err_rep = _make_stage_report(enabled=True, applied=False, reason="exception", error="RuntimeError: mock failure", patched_tensors=0)
    assert err_rep == {
        "enabled": True,
        "applied": False,
        "reason": "exception",
        "error": "RuntimeError: mock failure",
        "patched_tensors": 0,
    }
    norm_empty = _normalize_stage_report(None, enabled=False, default_reason="disabled_by_config")
    assert norm_empty["enabled"] is False and norm_empty["applied"] is False and norm_empty["error"] is None

    stage_dir = tmp_path / "publish_stage"
    stage_dir.mkdir()
    write_publish_bundle_metadata(
        stage_dir,
        rec_24,
        resolved_base_repo="org/demo-35b-moe",
        actual_artifact={
            "format": "ULTRON_GGUF_DYNAMIC",
            "size_gb": 21.0,
            "brecq_refiner": err_rep,
            "jsd_distillation": norm_empty,
        },
    )
    manifest = json.loads((stage_dir / "ultron_manifest.json").read_text(encoding="utf-8"))
    assert manifest["output"]["brecq_refiner"]["error"] == "RuntimeError: mock failure"
    assert manifest["output"]["jsd_distillation"]["reason"] == "disabled_by_config"
