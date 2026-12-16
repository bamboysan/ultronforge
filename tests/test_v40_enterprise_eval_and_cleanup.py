"""UltronForge v4.0 Enterprise Verification Suite:
1. All 9 Frontier Benchmark Verifiers (MMLU-Pro, MMLU, GSM8K, MATH-500 SymPy, GPQA,
   HumanEval+ real subprocess execution, LiveCodeBench real subprocess execution,
   IFEval 25 deterministic rules, BBH + LongCtx Needle + Strict JSON ToolCall)
2. Concurrent 9-Suite Runner + Crash-Safe Per-Item JSONL Resume + Commercial SVG Scorecard
3. Enterprise HF Model Card v4.0 (`library_name: gguf`, official YAML `model-index:`, non-destructive merge)
4. ManagedLlamaServer command builder, mmproj-safe `find_gguf_file`, and HTTP 503->200 `/health` gate
5. Colab v4.0 GGUF-native Cell 4 AST check, Studio Web UI v4.0 APIs, and legacy bloat removal audit
"""

from __future__ import annotations

import ast
import http.server
import json
import threading
from pathlib import Path

import nbformat
import pytest
import yaml
from fastapi.testclient import TestClient

from ultronforge import __version__
from ultronforge.config import ForgeRecipe, ModelSourceSpec, QuantizationConfig
from ultronforge.eval.frontier_suite import (
    CompletionTelemetry,
    EvalItem,
    check_ifeval_instruction,
    extract_mcq_letter,
    grade_gsm8k,
    grade_humaneval,
    grade_livecodebench,
    grade_math_symbolic,
    run_frontier_benchmark_suite,
    strip_thinking_blocks,
)
from ultronforge.hub.publisher import (
    generate_hf_model_card,
    merge_benchmark_into_readme,
)
from ultronforge.serve.server import (
    build_llama_server_command,
    find_gguf_file,
    wait_for_server_health,
)
from ultronforge.web.app import app as studio_app


def test_v40_all_nine_verifiers_reasoning_sympy_subprocess_and_ifeval() -> None:
    # 1. Reasoning <think> tag stripping + 10-choice MMLU-Pro / 4-choice GPQA extraction
    thought_out = "<think>Option A is wrong, maybe C... actually E is strictly invariant.</think>\nFinal Answer: **E**"
    assert strip_thinking_blocks(thought_out) == "Final Answer: **E**"
    assert extract_mcq_letter(thought_out, "ABCDEFGHIJ") == "E"
    assert extract_mcq_letter("<think>Let's pick B.</think>The correct answer is (B).", "ABCD") == "B"

    # 2. GSM8K numeric extraction (currency, commas, ####, \boxed{})
    assert grade_gsm8k("3*12=36, 46-36=10, 10/2=5.\n#### $5.00", "#### 5")[0] is True
    assert grade_gsm8k("Therefore the answer is \\boxed{1,140}.", "#### 1140")[0] is True
    assert grade_gsm8k("#### 999", "#### 5")[0] is False

    # 3. MATH-500 \boxed{} + SymPy symbolic algebraic equivalence
    assert grade_math_symbolic("Combining fractions gives \\boxed{0.5}.", "\\frac{1}{2}")[0] is True
    assert grade_math_symbolic("We get \\boxed{\\frac{2}{4}}.", "\\frac{1}{2}")[0] is True
    assert grade_math_symbolic("Simplifying: \\boxed{\\sqrt{8}}.", "2\\sqrt{2}")[0] is True
    assert grade_math_symbolic("Wrong: \\boxed{\\frac{3}{4}}.", "\\frac{1}{2}")[0] is False

    # 4. HumanEval+ REAL isolated subprocess Python execution (pass, fail, and timeout guard!)
    prompt_code = "def add_two(a: int, b: int) -> int:\n    pass\n"
    test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 4) == 3\n"
    ok_he, _ = grade_humaneval(
        "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```",
        prompt_code=prompt_code,
        test_code=test_code,
        entry_point="add_two",
    )
    assert ok_he is True
    bad_he, _ = grade_humaneval(
        "```python\ndef add_two(a: int, b: int) -> int:\n    return a - b\n```",
        prompt_code=prompt_code,
        test_code=test_code,
        entry_point="add_two",
    )
    assert bad_he is False
    to_he, info_to = grade_humaneval(
        "```python\ndef add_two(a: int, b: int) -> int:\n    while True: pass\n```",
        prompt_code=prompt_code,
        test_code=test_code,
        entry_point="add_two",
        timeout_sec=1.0,
    )
    assert to_he is False and "Timeout" in info_to["stderr"]

    # 5. LiveCodeBench REAL isolated subprocess execution (stdin/stdout AND functional)
    lcb_stdin_ok, _ = grade_livecodebench(
        "```python\na, b = map(int, input().split())\nprint(a + b)\n```",
        test_cases=[
            {"testtype": "stdin", "input": "10 25\n", "output": "35"},
            {"testtype": "stdin", "input": "-5 2\n", "output": "-3"},
        ],
    )
    assert lcb_stdin_ok is True
    lcb_fn_ok, _ = grade_livecodebench(
        "```python\ndef solve(nums):\n    return sum(nums)\n```",
        test_cases=[{"testtype": "functional", "input": "[[1, 2, 3, 4]]", "output": "10"}],
        fn_name="solve",
    )
    assert lcb_fn_ok is True

    # 6. IFEval deterministic verifiable instruction checkers
    assert check_ifeval_instruction("Hyperion delivers clean native quantization speed.", "length_constraints:number_words", {"num_words": 6, "relation": "at least"}) is True
    assert check_ifeval_instruction("Hyperion delivers clean native quantization speed.", "punctuation:no_comma", {}) is True
    assert check_ifeval_instruction("Hello, world", "punctuation:no_comma", {}) is False
    assert check_ifeval_instruction('{"ok": true, "score": 99}', "detectable_format:json_format", {}) is True
    assert check_ifeval_instruction("not json", "detectable_format:json_format", {}) is False
    assert check_ifeval_instruction("<<My Title>>\n* Bullet 1\n* Bullet 2\nP.S. Done", "detectable_format:title", {}) is True
    assert check_ifeval_instruction("<<My Title>>\n* Bullet 1\n* Bullet 2\nP.S. Done", "detectable_format:number_bullet_lists", {"num_bullets": 2}) is True
    assert check_ifeval_instruction("<<My Title>>\n* Bullet 1\n* Bullet 2\nP.S. Done", "detectable_content:postscript", {"postscript_marker": "P.S."}) is True
    assert check_ifeval_instruction("ALL UPPERCASE TEXT!", "change_case:english_capital", {}) is True
    assert check_ifeval_instruction("Response A\n******\nResponse B", "combination:two_responses", {}) is True


def test_v40_nine_suite_runner_jsonl_crash_resume_and_hf_card_merge(tmp_path: Path) -> None:
    call_counter = {"count": 0}

    def _perfect_mock_model(item: EvalItem) -> CompletionTelemetry:
        call_counter["count"] += 1
        if item.suite in ("mmlu_pro", "mmlu", "gpqa_diamond"):
            txt = f"<think>Analyzing carefully...</think>\nAnswer: {item.reference}"
        elif item.suite == "gsm8k":
            txt = f"Step by step calculation.\n{item.reference}"
        elif item.suite == "math_500":
            txt = f"Therefore the exact value is \\boxed{{{item.reference}}}."
        elif item.suite == "humaneval":
            txt = (
                "```python\n"
                "def is_palindrome(s: str) -> bool:\n"
                "    c = ''.join(ch.lower() for ch in s if ch.isalnum())\n"
                "    return c == c[::-1]\n"
                "```"
            )
        elif item.suite == "livecodebench":
            txt = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        elif item.suite == "ifeval":
            if item.item_id == "ifeval_1":
                txt = '{"status": "ok", "score": 100}'
            else:
                txt = "Hyperion compiles native quantization cleanly with zero overhead today."
        elif item.suite == "bbh_longctx":
            if item.metadata.get("sub_kind") == "needle":
                txt = str(item.reference)
            else:
                txt = json.dumps(item.metadata.get("required_fields", {}))
        else:
            txt = str(item.reference)
        return CompletionTelemetry(
            text=txt,
            prompt_tokens=64,
            completion_tokens=24,
            elapsed_sec=0.3,
            decode_tok_s=80.0,
            prefill_tok_s=1200.0,
            ttft_ms=42.0,
        )

    resume_dir = tmp_path / "eval_run"
    rep1 = run_frontier_benchmark_suite(
        model_id="org/test-model-ULTRON-GGUF",
        generate_fn=_perfect_mock_model,
        profile="quick",
        concurrency=2,
        resume_dir=resume_dir,
        offline_fixtures=True,
        extra_telemetry={"gpu_name": "Test GPU", "vram_used_gb": 11.4, "artifact_size_gb": 10.8, "wikitext2_ppl": 5.42},
    )
    assert rep1["overall_score"] == 100.0
    assert len(rep1["suites"]) == 9
    assert rep1["telemetry"]["decode_tok_s_mean"] == 80.0
    assert (resume_dir / "eval_summary.json").exists()
    assert (resume_dir / "eval_details.jsonl").exists()
    svg_txt = (resume_dir / "ultron_scorecard.svg").read_text(encoding="utf-8")
    assert "<svg" in svg_txt and "MMLU-Pro" in svg_txt and "80.0 tok/s" in svg_txt

    # Crash-safe resume check #1: 100% completed -> 0 new calls!
    first_calls = call_counter["count"]
    assert first_calls == rep1["telemetry"]["total_items_evaluated"]
    rep2 = run_frontier_benchmark_suite(
        model_id="org/test-model-ULTRON-GGUF",
        generate_fn=_perfect_mock_model,
        profile="quick",
        concurrency=2,
        resume_dir=resume_dir,
        offline_fixtures=True,
    )
    assert call_counter["count"] == first_calls
    assert rep2["overall_score"] == 100.0

    # Crash-safe resume check #2: drop 2 items from JSONL -> ONLY those 2 items are re-evaluated!
    jsonl_p = resume_dir / "eval_details.jsonl"
    lines = jsonl_p.read_text(encoding="utf-8").splitlines()
    jsonl_p.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    run_frontier_benchmark_suite(
        model_id="org/test-model-ULTRON-GGUF",
        generate_fn=_perfect_mock_model,
        profile="quick",
        concurrency=2,
        resume_dir=resume_dir,
        offline_fixtures=True,
    )
    assert call_counter["count"] == first_calls + 2

    # Enterprise HF Model Card v4.0: `library_name: gguf` + official `model-index:` YAML + idempotent merge!
    rec = ForgeRecipe(
        name="demo_gguf",
        source=ModelSourceSpec(input="org/demo-32b", param_billions=32.0),
    )
    rec.compress.quantization = QuantizationConfig(target_format="ULTRON_GGUF_DYNAMIC", target_size_gb=14.0)
    card_gguf = generate_hf_model_card(rec, frontier_report=rep1)
    assert "library_name: gguf" in card_gguf
    assert "base_model_relation: quantized" in card_gguf
    assert "model-index:" in card_gguf

    # Validate frontmatter YAML parses cleanly with official model-index results
    fm_block = card_gguf.split("---", 2)[1]
    parsed_fm = yaml.safe_load(fm_block)
    assert parsed_fm["library_name"] == "gguf"
    assert len(parsed_fm["model-index"][0]["results"]) == 9

    # Non-destructive merge preserves custom author notes AND is idempotent across repeated updates!
    custom_readme = "---\nbase_model: org/demo-32b\nlibrary_name: transformers\nlicense: apache-2.0\n---\n\n# Custom Model\n\nAuthor custom intro.\n\n## Download & Usage\nKeep this section.\n"
    merged_once = merge_benchmark_into_readme(custom_readme, rep1, repo_id="org/demo-gguf", is_gguf=True)
    assert "library_name: gguf" in merged_once
    assert "license: apache-2.0" in merged_once
    assert "Author custom intro." in merged_once
    assert "Keep this section." in merged_once
    assert "![UltronForge Benchmark Scorecard](./benchmarks/ultron_scorecard.svg)" in merged_once
    merged_twice = merge_benchmark_into_readme(merged_once, rep1, repo_id="org/demo-gguf", is_gguf=True)
    assert merged_twice.count("ULTRONFORGE_BENCHMARK_START") == 1
    assert merged_twice.count("model-index:") == 1


def test_v40_managed_llama_server_health_gate_and_gguf_finder(tmp_path: Path) -> None:
    # 1. Production llama-server CLI command builder (Flash Attn + Q8 KV cache + Jinja + parallel + metrics)
    cmd = build_llama_server_command(
        "llama-server",
        tmp_path / "model.gguf",
        host="0.0.0.0",
        port=8088,
        ctx_size=16384,
        parallel=4,
        flash_attn=True,
        jinja=True,
        metrics=True,
        api_key="tok123",
    )
    assert "-fa" in cmd and "on" in cmd
    assert "-ctk" in cmd and "q8_0" in cmd and "-ctv" in cmd
    assert "--jinja" in cmd and "--metrics" in cmd
    assert "--parallel" in cmd and "4" in cmd
    assert "--api-key" in cmd and "tok123" in cmd

    # 1b. Verify exact llama-quantize preset vs ggml_type enum separation (v4.1.0)
    from ultronforge.compress.gguf_knapsack import (
        KnapsackMixedPrecisionPlan,
        hf_key_to_gguf_name,
        to_llama_quantize_preset,
        to_llama_tensor_type_enum,
    )

    assert to_llama_quantize_preset("Q4_K") == "Q4_K_M"
    assert to_llama_quantize_preset("Q3_K") == "Q3_K_M"
    assert to_llama_quantize_preset("Q5_K") == "Q5_K_M"
    assert to_llama_quantize_preset("IQ4_XS") == "IQ4_XS"
    assert to_llama_tensor_type_enum("Q4_K_M") == "Q4_K"
    assert to_llama_tensor_type_enum("IQ2_M") == "IQ2_S"
    assert to_llama_tensor_type_enum("IQ3_XS") == "IQ3_XXS"
    assert hf_key_to_gguf_name("model.language_model.norm.weight") == "output_norm.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight") == "per_layer_token_embd.weight"
    plan_sample = KnapsackMixedPrecisionPlan(
        target_bytes=1000,
        predicted_bytes=950,
        total_params=100,
        effective_bpw=3.2,
        dominant_base_quant="Q3_K",
        total_distortion=1.0,
        uniform_baseline_distortion=2.0,
        distortion_reduction_ratio=2.0,
        gguf_assignments={
            "output.weight": "Q6_K",
            "token_embd.weight": "Q6_K",
            "blk.0.attn_v.weight": "Q4_K_M",
            "blk.1.ffn_down_exps.weight": "IQ2_M",
            "per_layer_token_embd.weight": "IQ4_NL",
            "unmapped.custom.sidecar.weight": "IQ2_XXS",
        },
    )
    q_flags = " ".join(plan_sample.to_llama_quantize_flags())
    assert "unmapped.custom.sidecar" not in q_flags
    assert "per_layer_token_embd" in q_flags
    assert "=IQ4_NL\"" in q_flags
    assert "=Q4_K\"" in q_flags and "=IQ2_S\"" in q_flags
    assert "=IQ2_M\"" not in q_flags and "=Q4_K_M\"" not in q_flags

    # 1c. Verify v4.1.2: QK=32 block-size constraint + sharded PLE merging + GGUF PLE header scan + convert shim
    from ultronforge.compress.gguf_knapsack import TensorSensitivityItem, solve_knapsack_mixed_precision
    from ultronforge.core.storage import gguf_has_tensor_name
    from ultronforge.runner import _run_convert_hf_to_gguf

    ple_items = [
        TensorSensitivityItem(
            key=f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight",
            gguf_name=hf_key_to_gguf_name(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"),
            numel=1_000_000 * 128,
            shape=(1_000_000, 128),
            importance_weight=10.0,
            kurtosis=3.1,
            min_quant="IQ4_NL",
            quantizable=True,
            role="ngram",
        )
        for i in range(4)
    ] + [
        # Auxiliary 1D PLE norm MUST NOT poison per_layer_token_embd.weight into F16!
        TensorSensitivityItem(
            key="model.language_model.layers.1.ple.ple_embedding.norm_conv.weight",
            gguf_name=hf_key_to_gguf_name("model.language_model.layers.1.ple.ple_embedding.norm_conv.weight"),
            numel=8192,
            shape=(8192,),
            importance_weight=10.0,
            kurtosis=3.0,
            min_quant="F16",
            quantizable=False,
            role="protected_small",
        ),
        TensorSensitivityItem(
            key="model.layers.0.self_attn.v_proj.weight",
            gguf_name="blk.0.attn_v.weight",
            numel=2048 * 512,
            shape=(512, 2048),
            importance_weight=4800.0,
            kurtosis=3.2,
            min_quant="IQ4_XS",
            quantizable=True,
            role="attn_vo",
        ),
        TensorSensitivityItem(
            key="model.layers.0.mlp.experts.down_proj.weight",
            gguf_name="blk.0.ffn_down_exps.weight",
            numel=256 * 2048 * 512,
            shape=(256, 2048, 512),
            importance_weight=25000.0,
            kurtosis=3.5,
            min_quant="IQ2_XXS",
            quantizable=True,
            role="ffn_down",
        ),
    ]
    ple_plan = solve_knapsack_mixed_precision(ple_items, target_gb=0.35)
    # ne[0]=128 MUST receive a QK=32 legal quant (IQ4_NL or Q8_0), NEVER F16 or QK_K=256!
    assert ple_plan.gguf_assignments["per_layer_token_embd.weight"] in ("IQ4_NL", "Q8_0")
    assert ple_plan.gguf_assignments["blk.0.attn_v.weight"] in ("IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    assert ple_plan.distortion_reduction_ratio >= 1.0
    assert len({ple_plan.assignments[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] for i in range(4)}) == 1

    fake_ple_gguf = tmp_path / "ple_model.gguf"
    fake_ple_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64 + b"per_layer_token_embd.weight" + b"\x00" * 64)
    fake_std_gguf = tmp_path / "std_model.gguf"
    fake_std_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64 + b"blk.0.attn_q.weight" + b"\x00" * 64)
    assert gguf_has_tensor_name(fake_ple_gguf, "per_layer_token_embd") is True
    assert gguf_has_tensor_name(fake_std_gguf, "per_layer_token_embd") is False
    cmd_ple = build_llama_server_command("/bin/llama-server", fake_ple_gguf)
    cmd_std = build_llama_server_command("/bin/llama-server", fake_std_gguf)
    assert "-ot" in cmd_ple and "per_layer_token_embd=CPU" in cmd_ple
    assert "-ot" not in cmd_std

    mock_llama = tmp_path / "mock_llama"
    mock_llama.mkdir()
    mock_src = tmp_path / "mock_src"
    mock_src.mkdir()
    (mock_src / "config.json").write_text('{"auto_map": {"AutoModel": "modeling_custom.CustomModel"}}', encoding="utf-8")
    (mock_llama / "convert_hf_to_gguf.py").write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
        "out.write_bytes(b'GGUF' + b'0' * 128)\n",
        encoding="utf-8",
    )
    mock_out = tmp_path / "converted.gguf"
    _run_convert_hf_to_gguf(mock_llama, mock_src, mock_out, "q8_0", trust_remote_code=False)
    assert mock_out.exists() and mock_out.read_bytes().startswith(b"GGUF")

    # 2. find_gguf_file skips mmproj sidecar and picks split-00001 or largest GGUF
    d1 = tmp_path / "repo_mmproj"
    d1.mkdir()
    (d1 / "mmproj-model-f16.gguf").write_bytes(b"x" * 2048)
    (d1 / "model-Q4_K_M.gguf").write_bytes(b"y" * 512)
    assert find_gguf_file(d1) == d1 / "model-Q4_K_M.gguf"

    d2 = tmp_path / "repo_split"
    d2.mkdir()
    (d2 / "big-00002-of-00002.gguf").write_bytes(b"b" * 4096)
    (d2 / "big-00001-of-00002.gguf").write_bytes(b"a" * 1024)
    assert find_gguf_file(d2) == d2 / "big-00001-of-00002.gguf"

    # 3. wait_for_server_health gracefully waits through HTTP 503 ("Loading model") until 200 OK
    hits = {"n": 0}

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits["n"] += 1
            if hits["n"] < 2:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"Loading model"}}')
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        def log_message(self, format, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert wait_for_server_health(f"http://127.0.0.1:{port}", timeout_sec=10.0, poll_interval=0.05) is True
        assert hits["n"] >= 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_v40_colab_notebook_studio_ui_and_legacy_cleanup_audit() -> None:
    root = Path(__file__).resolve().parents[1]
    assert __version__.startswith("4.")

    # 1. Legacy v0.1 prototype bloat is truly removed!
    for removed_rel in (
        "src/ultronforge/merge",
        "src/ultronforge/heal",
        "src/ultronforge/demo.py",
        "src/ultronforge/compress/engine.py",
        "src/ultronforge/compress/ultron_x.py",
        "src/ultronforge/compress/ultron_x_proof.py",
    ):
        assert not (root / removed_rel).exists(), f"Legacy bloat still present: {removed_rel}"

    # 2. Colab v4.0 notebook AST valid, GGUF-native Cell 4 (NO config.json crash!), Auto-HF publish!
    nb = nbformat.read(str(root / "notebooks" / "run_ultronforge_colab.ipynb"), as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) == 5
    for cell in code_cells:
        ast.parse(cell.source)
    cell4 = code_cells[3].source
    assert "evaluate_hf_repo" in cell4
    assert "AUTO_PUBLISH_TO_HF" in cell4
    assert "EVAL_PROFILE" in cell4
    assert "config.json" not in cell4

    # 3. Studio Web UI v4.0 endpoints & clean HTML/JS (zero dead /api/prove/ultron-x references!)
    client = TestClient(studio_app)
    html = client.get("/").text
    js = client.get("/static/app.js").text
    assert "ULTRON_GGUF_DYNAMIC" in html
    assert "HF Benchmark" in html
    assert "/api/prove/ultron-x" not in js
    assert "runGgufNextArena" in js

    r_suites = client.get("/api/eval/suites")
    assert r_suites.status_code == 200
    assert len(r_suites.json()["suites"]) == 9
    assert set(r_suites.json()["profiles"].keys()) == {"quick", "standard", "full"}


def test_v422_copy_checkpoint_metadata_preserves_tokenizer_compat_and_skips_weights(tmp_path: Path) -> None:
    from ultronforge.core.storage import copy_checkpoint_metadata

    src = tmp_path / "source_checkpoint"
    dst = tmp_path / "agd_gauge_checkpoint"
    (src / "tokenizer-compat").mkdir(parents=True)
    (src / "original").mkdir(parents=True)
    (src / ".cache").mkdir(parents=True)
    dst.mkdir(parents=True)

    (src / "config.json").write_text('{"model_type": "orig"}', encoding="utf-8")
    (src / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
    (src / "model-00001.safetensors").write_bytes(b"FAKE_WEIGHTS")
    (src / "tokenizer-compat" / "tokenizer.json").write_text('{"model": {"ignore_merges": true}}', encoding="utf-8")
    (src / "tokenizer-compat" / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (src / "original" / "consolidated.00.pth").write_bytes(b"BIG_ORIGINAL_PTH")
    (src / ".cache" / "secret.tmp").write_text("skip", encoding="utf-8")

    # Pre-existing AGD config.json must NOT be overwritten when overwrite=False
    (dst / "config.json").write_text('{"model_type": "agd_rotated"}', encoding="utf-8")

    copied = copy_checkpoint_metadata(src, dst, overwrite=False)
    assert copied == 2
    assert (dst / "tokenizer-compat" / "tokenizer.json").is_file()
    assert (dst / "tokenizer-compat" / "chat_template.jinja").is_file()
    assert json.loads((dst / "config.json").read_text(encoding="utf-8"))["model_type"] == "agd_rotated"
    assert not (dst / "model-00001.safetensors").exists()
    assert not (dst / "model.safetensors.index.json").exists()
    assert not (dst / "original").exists()
    assert not (dst / ".cache").exists()


def test_v422_convert_hf_to_gguf_patches_missing_vocab_attribute(tmp_path: Path) -> None:
    from ultronforge.runner import _run_convert_hf_to_gguf

    src_dir = tmp_path / "custom_ckpt"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"auto_map": {"AutoTokenizer": "tok.CustomTok"}}', encoding="utf-8")

    # Fake transformers module + fake llama.cpp/convert_hf_to_gguf.py verifying `.vocab` shim!
    fake_site = tmp_path / "fake_site"
    fake_pkg = fake_site / "transformers"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "dynamic_module_utils.py").write_text(
        "def resolve_trust_remote_code(trust_remote_code, *a, **kw):\n"
        "    if trust_remote_code is None:\n"
        "        raise EOFError('interactive prompt')\n"
        "    return bool(trust_remote_code)\n",
        encoding="utf-8",
    )
    (fake_pkg / "__init__.py").write_text(
        "class _CustomTokNoVocabAttr:\n"
        "    def get_vocab(self):\n"
        "        return {'<bos>': 0, 'hello': 1}\n"
        "class AutoTokenizer:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, trust_remote_code=None, **kw):\n"
        "        assert trust_remote_code is True\n"
        "        return _CustomTokNoVocabAttr()\n"
        "class AutoConfig:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **kw):\n"
        "        return {}\n"
        "class AutoProcessor:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **kw):\n"
        "        return None\n",
        encoding="utf-8",
    )

    llama_dir = tmp_path / "llama"
    llama_dir.mkdir()
    out_gguf = tmp_path / "out.gguf"
    (llama_dir / "convert_hf_to_gguf.py").write_text(
        "import sys\n"
        "from transformers import AutoTokenizer\n"
        "tok = AutoTokenizer.from_pretrained(sys.argv[1])\n"
        "assert hasattr(tok, 'vocab'), 'missing .vocab shim!'\n"
        "assert tok.vocab == {'<bos>': 0, 'hello': 1}\n"
        "out_idx = sys.argv.index('--outfile') + 1\n"
        "open(sys.argv[out_idx], 'wb').write(b'GGUF' + b'\\x00' * 16)\n",
        encoding="utf-8",
    )

    import os
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(fake_site) + (os.pathsep + old_pp if old_pp else "")
    try:
        _run_convert_hf_to_gguf(llama_dir, src_dir, out_gguf, "bf16", trust_remote_code=True)
    finally:
        if old_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pp
    assert out_gguf.exists() and out_gguf.read_bytes().startswith(b"GGUF")


def test_v422_knapsack_flags_pin_ple_even_when_matching_base_and_split_gate_up_regex() -> None:
    import re
    from ultronforge.compress.gguf_knapsack import KnapsackMixedPrecisionPlan

    plan = KnapsackMixedPrecisionPlan(
        target_bytes=18 * 1024**3,
        predicted_bytes=18 * 1024**3,
        total_params=55_000_000_000,
        effective_bpw=2.8,
        dominant_base_quant="IQ4_NL",
        total_distortion=1.0,
        uniform_baseline_distortion=1.2,
        distortion_reduction_ratio=1.2,
        assignments={},
        gguf_assignments={
            "token_embd.weight": "Q6_K",
            "output.weight": "Q6_K",
            "per_layer_token_embd.weight": "IQ4_NL",  # Matches base_q, MUST STILL emit explicit override!
            "blk.0.ffn_gate_up_exps.weight": "IQ2_XXS",
            "blk.1.ffn_gate_up_exps.weight": "IQ2_XXS",
        },
        tier_histogram={"IQ4_NL": 1, "IQ2_XXS": 2},
    )
    flags = plan.to_llama_quantize_flags()
    joined = " ".join(flags)
    assert '--tensor-type "^per_layer_token_embd\\.weight$=IQ4_NL"' in joined

    # Regex emitted for ffn_gate_up_exps must match BOTH split (Qwen4/Qwen3) AND fused GGUF tensor names!
    gate_up_flags = [f for f in flags if "ffn_" in f]
    assert len(gate_up_flags) >= 1
    m_pat = re.search(r'"([^"]+)=IQ2_XXS"', gate_up_flags[0])
    assert m_pat is not None
    pat = re.compile(m_pat.group(1))
    assert pat.search("blk.0.ffn_gate_exps.weight")
    assert pat.search("blk.0.ffn_up_exps.weight")
    assert pat.search("blk.0.ffn_gate_up_exps.weight")
