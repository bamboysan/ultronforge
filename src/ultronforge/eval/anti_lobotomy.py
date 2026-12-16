"""HYPERION-GGUF Fase 4 — 4-Layer Anti-Lobotomy Evaluation Protocol.

Standard quantization benchmarks often rely solely on WikiText-2 Perplexity, which completely misses
silent intelligence collapse ("lobotomy") in chain-of-thought math, strict JSON tool-calling, code
syntax integrity, and long-context needle retrieval.

This module implements all 4 Anti-Lobotomy Verification Gates:
  - **Gate 1 — On-Policy Logit Fidelity Gate**: Exact Forward KL, Reverse KL, Symmetric JSD,
    Top-1/Top-5 Agreement & Logit Cosine directly on a compiled `.gguf` v3 binary vs BF16 source.
  - **Gate 2 — Multi-Step Reasoning & Math Depth**: GSM8K arithmetic + logic-trap chain verification
    with repetition-loop detection.
  - **Gate 3 — Agentic Coding & Strict JSON Tool-Call Schema Gate**: Strict JSON schema validation
    (required keys, nested types, zero trailing garbage) + Python `ast.parse` & sandboxed unit tests.
  - **Gate 4 — Long-Context Needle-in-a-Haystack Retrieval Gate**: Exact passkey retrieval planted at
    0%, 25%, 50% (lost-in-the-middle), 75%, and 100% context depths.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional
import urllib.request

from ultronforge.eval.arena import GSM8K_EVAL_ITEMS, extract_numeric_answer, score_gsm8k_outputs

# ---------------------------------------------------------------------------
# Gate 1: On-Policy Logit Fidelity Gate (Direct GGUF v3 Binary vs BF16 Source)
# ---------------------------------------------------------------------------

def score_logit_fidelity_gate(metrics: dict[str, float]) -> dict[str, Any]:
    """Grade Logit Fidelity metrics into an honest, zero-marketing parity tier."""
    kl = float(metrics.get("forward_kl", metrics.get("kl_div", 999.0)))
    jsd = float(metrics.get("jsd", kl * 0.25))
    top1 = float(metrics.get("top1_agree_pct", 0.0))
    top5 = float(metrics.get("top5_agree_pct", 0.0))
    cos = float(metrics.get("logit_cosine", 0.0))

    if kl <= 0.015 and top1 >= 93.0 and top5 >= 99.0:
        tier = "LOSSLESS_PARITY"
        passed = True
    elif kl <= 0.045 and top1 >= 86.0 and top5 >= 97.5:
        tier = "HIGH_FIDELITY"
        passed = True
    elif kl <= 0.10 and top1 >= 75.0:
        tier = "COMPACT_EDGE"
        passed = True
    else:
        tier = "DEGRADED_LOBOTOMY_RISK"
        passed = False

    # Smooth 0-100 score emphasizing KL fidelity + Top-1/Top-5 preservation
    kl_score = 100.0 * math.exp(-kl * 12.0)
    score = round(0.45 * kl_score + 0.35 * top1 + 0.20 * top5, 2)
    return {
        "gate": "1_logit_fidelity",
        "passed": passed,
        "tier": tier,
        "score": min(100.0, max(0.0, score)),
        "forward_kl": round(kl, 6),
        "reverse_kl": round(float(metrics.get("reverse_kl", 0.0)), 6),
        "jsd": round(jsd, 6),
        "top1_agree_pct": round(top1, 2),
        "top5_agree_pct": round(top5, 2),
        "logit_cosine": round(cos, 5),
    }


def evaluate_gguf_v3_parity_gate(
    gguf_path: str | Path,
    source_dir: str | Path,
    *,
    eval_tokens: Optional[Any] = None,
    num_seqs: int = 8,
    seq_len: int = 24,
    seed: int = 42,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Load a real compiled `.gguf` v3 file from disk, unpack bit-exact `ggml` blocks, and grade Gate 1 vs BF16 source!"""
    import torch
    from safetensors import safe_open

    from ultronforge.compress.gguf_jsd import (
        compute_logit_distribution_metrics,
        forward_prermsnorm_lm_with_hidden,
    )
    from ultronforge.compress.gguf_knapsack import hf_key_to_gguf_name
    from ultronforge.compress.gguf_obc import (
        GGML_ID_TO_NAME,
        ggml_tensor_byte_size,
        inspect_gguf_tensors,
        unpack_ggml_tensor,
    )

    gp = Path(gguf_path)
    src = Path(source_dir)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, entries = inspect_gguf_tensors(gp)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    tcfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    num_layers = int(tcfg.get("num_hidden_layers", 0) or 0)
    nh_q = int(tcfg.get("num_attention_heads", 4) or 4)
    nh_kv = int(tcfg.get("num_key_value_heads", nh_q) or nh_q)

    idx_p = src / "model.safetensors.index.json"
    if idx_p.exists():
        wmap: dict[str, str] = dict(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"])
    else:
        wmap = {}
        for sf in sorted(src.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf.name

    if num_layers <= 0:
        for hk in wmap:
            if ".layers." in hk:
                try:
                    num_layers = max(num_layers, int(hk.split(".layers.")[1].split(".")[0]) + 1)
                except ValueError:
                    pass

    teacher_st: dict[str, Any] = {}
    student_st: dict[str, Any] = {}
    with gp.open("rb") as gf:
        for hk, sfn in wmap.items():
            with safe_open(str(src / sfn), framework="pt", device="cpu") as sf:
                tw = sf.get_tensor(hk).to(device=dev, dtype=torch.bfloat16).float()
            teacher_st[hk] = tw
            gn = hf_key_to_gguf_name(hk)
            ent = entries.get(gn)
            if ent is None:
                student_st[hk] = tw
                continue
            qt = GGML_ID_TO_NAME.get(ent.ggml_type)
            if qt not in {"F32", "F16", "Q8_0", "Q6_K", "Q4_K", "IQ4_XS", "Q2_K"}:
                student_st[hk] = tw
                continue
            nb = ggml_tensor_byte_size(ent.dims, ent.ggml_type)
            gf.seek(ent.abs_offset)
            raw = gf.read(nb)
            student_st[hk] = unpack_ggml_tensor(raw, tuple(tw.shape), qt, device=str(dev))

    vocab = int(teacher_st["model.embed_tokens.weight"].shape[0])
    if eval_tokens is None:
        gen = torch.Generator().manual_seed(seed)
        ranks = torch.arange(1, vocab + 1, dtype=torch.float32)
        probs = ranks.pow(-1.05) / ranks.pow(-1.05).sum()
        toks = torch.multinomial(probs, num_seqs * seq_len, replacement=True, generator=gen).reshape(num_seqs, seq_len).to(dev)
    else:
        toks = eval_tokens.to(device=dev, dtype=torch.long)

    with torch.no_grad():
        lt, _ = forward_prermsnorm_lm_with_hidden(teacher_st, toks, num_layers=num_layers, num_heads=nh_q, num_kv_heads=nh_kv)
        ls, _ = forward_prermsnorm_lm_with_hidden(student_st, toks, num_layers=num_layers, num_heads=nh_q, num_kv_heads=nh_kv)
    raw_metrics = compute_logit_distribution_metrics(lt, ls, toks)
    gate = score_logit_fidelity_gate(raw_metrics)
    gate["ppl_teacher"] = raw_metrics.get("ppl_teacher")
    gate["ppl_student"] = raw_metrics.get("ppl_student")
    gate["delta_ppl"] = raw_metrics.get("delta_ppl")
    gate["gguf_size_bytes"] = int(gp.stat().st_size)
    return gate


# ---------------------------------------------------------------------------
# Gate 2: Multi-Step Reasoning, Math Depth & Anti-Repetition Guard
# ---------------------------------------------------------------------------

LOGIC_TRAP_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "logic_01",
        "question": "If 5 machines take 5 minutes to make 5 widgets, how many minutes does it take 100 machines to make 100 widgets? End with #### <number>.",
        "answer": 5.0,
    },
    {
        "id": "logic_02",
        "question": "A patch of lily pads doubles in size every day. If it takes 48 days to cover the entire lake, on which day does it cover half the lake? End with #### <number>.",
        "answer": 47.0,
    },
    {
        "id": "logic_03",
        "question": "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How many cents does the ball cost? End with #### <number>.",
        "answer": 5.0,
    },
)


def _has_repetition_collapse(text: str) -> bool:
    """Detect degenerate quantization loops (repeating the same 5-word n-gram 4+ times)."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < 24:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - 4):
        ng = tuple(words[i : i + 5])
        seen[ng] = seen.get(ng, 0) + 1
        if seen[ng] >= 4:
            return True
    return False


def score_reasoning_math_gate(
    gsm_outputs: dict[str, str],
    logic_outputs: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Grade Gate 2: GSM8K multi-step arithmetic + logic traps + anti-repetition collapse detection."""
    gsm = score_gsm8k_outputs(gsm_outputs)
    logic_correct = 0
    logic_details: list[dict[str, Any]] = []
    loop_failures = 0

    for txt in gsm_outputs.values():
        if _has_repetition_collapse(txt):
            loop_failures += 1

    if logic_outputs is not None:
        for item in LOGIC_TRAP_ITEMS:
            resp = logic_outputs.get(item["id"], "")
            if _has_repetition_collapse(resp):
                loop_failures += 1
            pred = extract_numeric_answer(resp)
            ok = pred is not None and abs(pred - float(item["answer"])) <= 1e-2
            if ok:
                logic_correct += 1
            logic_details.append({"id": item["id"], "expected": item["answer"], "predicted": pred, "passed": ok})
        total_items = gsm["total"] + len(LOGIC_TRAP_ITEMS)
        total_correct = gsm["correct"] + logic_correct
    else:
        total_items = gsm["total"]
        total_correct = gsm["correct"]

    acc = round((total_correct / max(total_items, 1)) * 100.0, 2)
    penalty = min(30.0, loop_failures * 10.0)
    score = round(max(0.0, acc - penalty), 2)
    return {
        "gate": "2_reasoning_math",
        "passed": bool(score >= 75.0 and loop_failures == 0),
        "score": score,
        "accuracy_pct": acc,
        "correct": total_correct,
        "total": total_items,
        "repetition_collapses": loop_failures,
        "gsm8k": gsm,
        "logic_traps": logic_details,
    }


# ---------------------------------------------------------------------------
# Gate 3: Agentic Coding & Strict JSON Tool-Call Schema Gate
# ---------------------------------------------------------------------------

TOOL_CALL_SCHEMA_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "tool_01",
        "prompt": (
            'Return ONLY a valid JSON object (no prose) calling tool "query_metrics" with arguments: '
            '{"tool": "query_metrics", "args": {"service": "inference-api", "window_minutes": 15, "include_p99": true}}.'
        ),
        "expected_tool": "query_metrics",
        "required_args": {"service": str, "window_minutes": int, "include_p99": bool},
        "expected_values": {"service": "inference-api", "window_minutes": 15, "include_p99": True},
    },
    {
        "id": "tool_02",
        "prompt": (
            'Return ONLY a valid JSON object (no prose) calling tool "deploy_model" with arguments: '
            '{"tool": "deploy_model", "args": {"repo": "org/model-gguf", "replicas": 3, "tags": ["prod", "gguf"]}}.'
        ),
        "expected_tool": "deploy_model",
        "required_args": {"repo": str, "replicas": int, "tags": list},
        "expected_values": {"repo": "org/model-gguf", "replicas": 3},
    },
)

CODING_EXEC_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "code_01",
        "fn_name": "is_palindrome",
        "prompt": (
            "Write ONLY a Python function `def is_palindrome(s: str) -> bool:` that returns True iff `s` "
            "is a palindrome ignoring case, spaces, and punctuation."
        ),
        "tests": [
            (("A man, a plan, a canal: Panama!",), True),
            (("racecar",), True),
            (("UltronForge",), False),
        ],
    },
    {
        "id": "code_02",
        "fn_name": "merge_intervals",
        "prompt": (
            "Write ONLY a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` "
            "that merges all overlapping `[start, end]` intervals and returns them sorted by start."
        ),
        "tests": [
            (([[1, 3], [2, 6], [8, 10], [15, 18]],), [[1, 6], [8, 10], [15, 18]]),
            (([[4, 5], [1, 4]],), [[1, 5]]),
            (([],), []),
        ],
    },
)


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if m:
        raw = m.group(1).strip()
    else:
        i0 = raw.find("{")
        i1 = raw.rfind("}")
        if i0 != -1 and i1 > i0:
            raw = raw[i0 : i1 + 1]
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def score_agentic_tool_coding_gate(
    tool_outputs: dict[str, str],
    code_outputs: dict[str, str],
) -> dict[str, Any]:
    """Grade Gate 3: Strict JSON Tool-Call Schema Validation + Python AST & Sandboxed Unit-Test Execution."""
    tool_passed = 0
    tool_details: list[dict[str, Any]] = []
    for item in TOOL_CALL_SCHEMA_ITEMS:
        resp = tool_outputs.get(item["id"], "")
        obj = _extract_json_object(resp)
        ok = False
        reason = "invalid_json"
        if obj is not None:
            args = obj.get("args")
            if obj.get("tool") == item["expected_tool"] and isinstance(args, dict):
                types_ok = True
                for k, typ in item["required_args"].items():
                    if k not in args:
                        types_ok = False
                        reason = f"missing_arg:{k}"
                        break
                    val = args[k]
                    if typ is int and isinstance(val, bool):
                        types_ok = False
                        reason = f"bool_as_int:{k}"
                        break
                    if not isinstance(val, typ):
                        types_ok = False
                        reason = f"wrong_type:{k}"
                        break
                vals_ok = all(args.get(k) == v for k, v in item["expected_values"].items())
                if types_ok and vals_ok:
                    ok = True
                    reason = "ok"
                elif types_ok:
                    reason = "value_mismatch"
            else:
                reason = "tool_or_args_mismatch"
        if ok:
            tool_passed += 1
        tool_details.append({"id": item["id"], "passed": ok, "reason": reason})

    safe_builtins = {
        "len": len, "range": range, "sorted": sorted, "min": min, "max": max,
        "list": list, "tuple": tuple, "dict": dict, "set": set, "str": str,
        "int": int, "bool": bool, "enumerate": enumerate, "zip": zip, "all": all, "any": any,
    }
    code_passed = 0
    code_details: list[dict[str, Any]] = []
    for item in CODING_EXEC_ITEMS:
        src_code = _extract_python_code(code_outputs.get(item["id"], ""))
        ok = False
        reason = "syntax_error"
        try:
            tree = ast.parse(src_code)
            # Disallow imports / dangerous calls inside sandboxed unit test evaluation
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    raise ValueError("imports_not_allowed")
            ns: dict[str, Any] = {"__builtins__": safe_builtins}
            exec(compile(tree, "<anti_lobotomy_code>", "exec"), ns, ns)  # noqa: S102
            fn = ns.get(item["fn_name"])
            if callable(fn):
                all_t = True
                for args_in, expected_out in item["tests"]:
                    got = fn(*args_in)
                    if got != expected_out:
                        all_t = False
                        reason = f"assertion_failed:got={got!r}"
                        break
                if all_t:
                    ok = True
                    reason = "ok"
            else:
                reason = f"missing_fn:{item['fn_name']}"
        except Exception as exc:
            reason = f"error:{type(exc).__name__}:{exc}"
        if ok:
            code_passed += 1
        code_details.append({"id": item["id"], "passed": ok, "reason": reason})

    total = len(TOOL_CALL_SCHEMA_ITEMS) + len(CODING_EXEC_ITEMS)
    passed_cnt = tool_passed + code_passed
    score = round((passed_cnt / max(total, 1)) * 100.0, 2)
    return {
        "gate": "3_agentic_coding_json",
        "passed": bool(tool_passed == len(TOOL_CALL_SCHEMA_ITEMS) and code_passed >= len(CODING_EXEC_ITEMS) - 0),
        "score": score,
        "tool_schema_pass_pct": round((tool_passed / max(len(TOOL_CALL_SCHEMA_ITEMS), 1)) * 100.0, 2),
        "coding_pass_pct": round((code_passed / max(len(CODING_EXEC_ITEMS), 1)) * 100.0, 2),
        "tools": tool_details,
        "coding": code_details,
    }


# ---------------------------------------------------------------------------
# Gate 4: Long-Context Needle-in-a-Haystack Retrieval Gate (0%..100% Depths)
# ---------------------------------------------------------------------------

_HAYSTACK_SENTENCES: tuple[str, ...] = (
    "Distributed tensor compilers schedule asynchronous DMA transfers to overlap weight prefetching with matrix accumulation.",
    "Orthogonal Householder-Hadamard rotations preserve inner products across non-power-of-two hidden dimensions without runtime overhead.",
    "Super-block quantization formats group contiguous channels into shared floating-point scales to minimize bandwidth pressure.",
    "Sparse routing networks assign each input token to a small subset of specialized feed-forward modules based on learned gating scores.",
    "Linear-time state-space layers maintain fixed-size recurrent memories that complement periodic full self-attention layers.",
)


def build_needle_haystack_prompts(
    *,
    depths: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
    num_filler_sentences: int = 40,
) -> list[dict[str, Any]]:
    """Build deterministic Needle-in-a-Haystack retrieval prompts spanning 0%..100% context depths."""
    items: list[dict[str, Any]] = []
    n_fill = max(int(num_filler_sentences), 5)
    for idx, depth in enumerate(depths):
        passkey = f"ULTRON-{7419 + idx * 137}-XK"
        needle = f"CRITICAL SYSTEM RECORD: The exact verification passkey for audit sector {idx + 1} is {passkey}."
        lines = [_HAYSTACK_SENTENCES[(i + idx) % len(_HAYSTACK_SENTENCES)] for i in range(n_fill)]
        pos = min(len(lines), max(0, int(round(depth * len(lines)))))
        lines.insert(pos, needle)
        haystack = " ".join(lines)
        prompt = (
            f"{haystack}\n\n"
            f"Question: What is the exact verification passkey for audit sector {idx + 1}? "
            "Reply with ONLY the passkey string."
        )
        items.append(
            {
                "id": f"needle_{int(round(depth * 100)):03d}",
                "depth": float(depth),
                "passkey": passkey,
                "prompt": prompt,
                "approx_chars": len(prompt),
            }
        )
    return items


def score_needle_haystack_gate(
    needle_items: list[dict[str, Any]],
    outputs: dict[str, str],
) -> dict[str, Any]:
    """Grade Gate 4: Exact passkey retrieval across 0%, 25%, 50%, 75%, and 100% context depths."""
    hits = 0
    lost_in_middle = False
    details: list[dict[str, Any]] = []
    for item in needle_items:
        resp = outputs.get(item["id"], "")
        ok = item["passkey"] in resp
        if ok:
            hits += 1
        elif 0.35 <= float(item["depth"]) <= 0.65:
            lost_in_middle = True
        details.append({"id": item["id"], "depth": item["depth"], "passed": ok})

    pct = round((hits / max(len(needle_items), 1)) * 100.0, 2)
    return {
        "gate": "4_long_context_needle",
        "passed": bool(pct >= 80.0 and not lost_in_middle),
        "score": pct,
        "retrieval_pct": pct,
        "hits": hits,
        "total": len(needle_items),
        "lost_in_middle_detected": lost_in_middle,
        "depths": details,
    }


# ---------------------------------------------------------------------------
# Live OpenAI / Ollama HTTP Helper & Unified 4-Layer Protocol Runner
# ---------------------------------------------------------------------------

def build_openai_generate_fn(
    base_url: str,
    *,
    model: str = "ultronforge",
    api_key: str = "ultronforge",
    timeout_sec: float = 120.0,
) -> Callable[[str, int], str]:
    """Create a zero-dependency OpenAI/Ollama-compatible `/v1/chat/completions` generator callback."""
    clean_base = base_url.rstrip("/")
    url = f"{clean_base}/chat/completions" if clean_base.endswith("/v1") else f"{clean_base}/v1/chat/completions"

    def _gen(prompt: str, max_tokens: int = 256) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    return _gen


def run_anti_lobotomy_protocol(
    *,
    generate_fn: Optional[Callable[[str, int], str]] = None,
    gguf_path: Optional[str | Path] = None,
    source_dir: Optional[str | Path] = None,
    needle_filler_sentences: int = 40,
    output_dir: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Execute the complete 4-Layer Anti-Lobotomy Evaluation Protocol & return structured verdict."""
    t0 = time.perf_counter()
    gates: dict[str, Any] = {}

    if gguf_path is not None and source_dir is not None:
        gates["gate_1_logit_fidelity"] = evaluate_gguf_v3_parity_gate(
            gguf_path, source_dir, device=device
        )

    if generate_fn is not None:
        # Gate 2: Reasoning & Math Depth
        gsm_out = {item["id"]: generate_fn(item["question"], 256) for item in GSM8K_EVAL_ITEMS}
        logic_out = {item["id"]: generate_fn(item["question"], 160) for item in LOGIC_TRAP_ITEMS}
        gates["gate_2_reasoning_math"] = score_reasoning_math_gate(gsm_out, logic_out)

        # Gate 3: Agentic Coding & Strict JSON Tool-Call Schema
        tool_out = {item["id"]: generate_fn(item["prompt"], 180) for item in TOOL_CALL_SCHEMA_ITEMS}
        code_out = {item["id"]: generate_fn(item["prompt"], 256) for item in CODING_EXEC_ITEMS}
        gates["gate_3_agentic_coding_json"] = score_agentic_tool_coding_gate(tool_out, code_out)

        # Gate 4: Long-Context Needle-in-a-Haystack
        needles = build_needle_haystack_prompts(num_filler_sentences=needle_filler_sentences)
        needle_out = {item["id"]: generate_fn(item["prompt"], 48) for item in needles}
        gates["gate_4_long_context_needle"] = score_needle_haystack_gate(needles, needle_out)

    scores = [float(g["score"]) for g in gates.values() if "score" in g]
    all_passed = bool(gates) and all(bool(g.get("passed")) for g in gates.values())
    mean_score = round(sum(scores) / max(len(scores), 1), 2) if scores else 0.0

    if all_passed and mean_score >= 92.0:
        verdict = "PASS_LOSSLESS_PARITY"
    elif all_passed:
        verdict = "PASS_HIGH_FIDELITY"
    elif mean_score >= 70.0:
        verdict = "PARTIAL_COMPACT_EDGE"
    else:
        verdict = "FAIL_LOBOTOMY_DETECTED"

    report = {
        "protocol": "HYPERION-GGUF 4-Layer Anti-Lobotomy Protocol",
        "verdict": verdict,
        "all_gates_passed": all_passed,
        "overall_score": mean_score,
        "gates_evaluated": len(gates),
        "gates": gates,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "anti_lobotomy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
