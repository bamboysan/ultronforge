"""HYPERION-GGUF Fase 4 (UltronForge v3.0.0) Real-PyTorch Verification Suite.

Verifies all 4 Fase 4 innovations end-to-end in real PyTorch:
  1. Bit-exact `GGML_TYPE_Q6_K` (`210B/256w`) + DCD + Universal 1-Homogeneous Zero-DC Scale Patcher across all native `ggml` types
  2. `HYPERION-JSD-CG` On-Policy Continuous Distillation strictly lowering UNSEEN HELD-OUT KL/JSD IN-PLACE inside a `.gguf` v3 file (0 extra bytes!)
  3. Direct-to-GGUF v3 Zero-Intermediate Streaming Compiler (`O(1 layer)` RAM, full tokenizer metadata, crash-safe per-layer resume!)
  4. 4-Layer Anti-Lobotomy Evaluation Protocol (passing clean models & accurately catching lobotomized JSON/loop/lost-in-middle models!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


def _build_synthetic_prermsnorm_checkpoint(ckpt_dir: Path, *, num_layers: int = 3, hidden: int = 256, inter: int = 512, vocab: int = 512, seed: int = 42) -> tuple[dict, torch.Tensor]:
    from ultronforge.eval.arena import _build_calibrated_lm_head, _build_eval_token_batches, _forward_prermsnorm_lm, _make_realistic_linear_weight

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    raw_cfg = {
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    # Minimal valid HF BPE tokenizer.json + tokenizer_config.json to verify GGUF tokenizer export!
    (ckpt_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {f"tok_{i}": i for i in range(vocab)}, "merges": ["tok_1 tok_2", "tok_2 tok_3"]}}),
        encoding="utf-8",
    )
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )

    state: dict[str, torch.Tensor] = {}
    emb = torch.randn((vocab, hidden), generator=gen) * 0.35
    emb[:, 0] *= 13.0
    emb[:, 7] *= 10.0
    state["model.embed_tokens.weight"] = emb
    for li in range(num_layers):
        p = f"model.layers.{li}"
        gn1 = 0.8 + 0.5 * torch.rand((hidden,), generator=gen)
        gn1[0] *= 4.0
        gn2 = 0.8 + 0.5 * torch.rand((hidden,), generator=gen)
        gn2[7] *= 3.5
        state[f"{p}.input_layernorm.weight"] = gn1
        state[f"{p}.post_attention_layernorm.weight"] = gn2
        for nm, (r, c) in [
            ("self_attn.q_proj.weight", (hidden, hidden)),
            ("self_attn.k_proj.weight", (hidden, hidden)),
            ("self_attn.v_proj.weight", (hidden, hidden)),
            ("self_attn.o_proj.weight", (hidden, hidden)),
            ("mlp.gate_proj.weight", (inter, hidden)),
            ("mlp.up_proj.weight", (inter, hidden)),
            ("mlp.down_proj.weight", (hidden, inter)),
        ]:
            w = _make_realistic_linear_weight(r, c, rank=24, gen=gen, scale=0.055)
            if c == hidden:
                w[:, 0] *= 5.5
                w[:, 7] *= 4.5
            state[f"{p}.{nm}"] = w
    state["model.norm.weight"] = 0.9 + 0.3 * torch.rand((hidden,), generator=gen)

    toks_eval = _build_eval_token_batches(vocab, seq_len=24, num_seqs=8, gen=gen)
    with torch.no_grad():
        h_tmp = _forward_prermsnorm_lm({**state, "lm_head.weight": torch.eye(hidden)}, toks_eval, num_layers=num_layers)
    state["lm_head.weight"] = _build_calibrated_lm_head(h_tmp, toks_eval, vocab, gen)

    # Save as 2 shards to verify cross-shard streaming too!
    keys = sorted(state.keys())
    mid = len(keys) // 2
    s1 = {k: state[k].to(torch.bfloat16) for k in keys[:mid]}
    s2 = {k: state[k].to(torch.bfloat16) for k in keys[mid:]}
    save_file(s1, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}),
        encoding="utf-8",
    )
    return raw_cfg, toks_eval


def test_fase4_q6_k_bit_exact_and_universal_1homogeneous_scale_patcher() -> None:
    """Verify bit-exact Q6_K codec + DCD + universal 1-homogeneous FP16 scale patching across all native ggml types."""
    from ultronforge.compress.gguf_obc import (
        GGML_NAME_TO_ID,
        dcd_refine_ggml_blocks,
        ggml_tensor_byte_size,
        pack_ggml_tensor,
        quantize_obc_ggml,
        scale_ggml_superblock_headers_inplace,
        unpack_ggml_tensor,
    )

    torch.manual_seed(77)
    m, n = 64, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.08
    x = torch.randn((192, n), dtype=torch.float32) * 0.6
    x[:, 0] *= 10.0
    x[:, 11] = x[:, 0] * 0.8 + torch.randn((192,)) * 0.2
    h_mat = (x.T @ x) / float(x.shape[0]) + 1e-4 * torch.eye(n)

    # 1. Q6_K exact binary size (210B per 256 weights = 6.5625 bpw) & high SQNR (>28 dB)
    raw_q6 = pack_ggml_tensor(w, "Q6_K")
    assert len(raw_q6) == (m * n // 256) * 210
    assert len(raw_q6) == ggml_tensor_byte_size((n, m), GGML_NAME_TO_ID["Q6_K"])
    w_q6 = unpack_ggml_tensor(raw_q6, (m, n), "Q6_K")
    sqnr_q6 = 10.0 * math.log10(float((w**2).mean().item()) / max(float(((w - w_q6) ** 2).mean().item()), 1e-12))
    assert sqnr_q6 > 28.0, f"Expected Q6_K SQNR > 28 dB, got {sqnr_q6:.2f} dB"

    # 2. Exact DCD & OBC+Scale-Distill strictly improve Q6_K activation error
    raw_dcd, w_dcd, flips = dcd_refine_ggml_blocks(raw_q6, w, h_mat, qtype="Q6_K", sweeps=2)
    assert len(raw_dcd) == len(raw_q6)
    e0 = float((((w_q6 - w) @ h_mat) * (w_q6 - w)).sum().item())
    e1 = float((((w_dcd - w) @ h_mat) * (w_dcd - w)).sum().item())
    assert e1 <= e0 + 1e-6
    _, _, rep_q6 = quantize_obc_ggml(w, "Q6_K", calib_x=x, dcd_sweeps=2, distill_steps=30, device="cpu")
    assert rep_q6["mse_ultron_gguf"] <= rep_q6["mse_greedy"]

    # 3. Universal 1-Homogeneity Proof: scaling ONLY FP16 headers multiplies dequantized tensor by exact gain (0 DC drift!)
    gain = 1.135
    for qname in ("Q2_K", "IQ4_XS", "Q4_K", "Q6_K", "Q8_0", "F16", "F32"):
        raw = pack_ggml_tensor(w, qname)
        w_orig_q = unpack_ggml_tensor(raw, (m, n), qname)
        raw_scaled = scale_ggml_superblock_headers_inplace(raw, GGML_NAME_TO_ID[qname], gain)
        assert len(raw_scaled) == len(raw)  # ZERO extra bytes!
        w_scaled = unpack_ggml_tensor(raw_scaled, (m, n), qname)
        rel_err = float((w_scaled - w_orig_q * gain).abs().mean().item()) / max(float(w_orig_q.abs().mean().item()), 1e-6)
        assert rel_err < 3e-3, f"1-homogeneity failed for {qname}: rel_err={rel_err}"


def test_fase4_hyperion_jsd_cg_improves_unseen_heldout_and_patches_gguf_inplace(tmp_path: Path) -> None:
    """Prove HYPERION-JSD-CG strictly lowers UNSEEN HELD-OUT KL/JSD IN-PLACE on a real `.gguf` v3 file (0 extra bytes!)."""
    from ultronforge.compress.gguf_gauge import apply_agd_checkpoint_streaming
    from ultronforge.compress.gguf_jsd import distill_gguf_file_inplace
    from ultronforge.compress.gguf_stream_writer import compile_checkpoint_direct_gguf_v3
    from ultronforge.core.storage import verify_gguf_file
    from ultronforge.eval.anti_lobotomy import evaluate_gguf_v3_parity_gate

    src_dir = tmp_path / "src_bf16"
    agd_dir = tmp_path / "agd_bf16"
    gguf_out = tmp_path / "model_q2k.gguf"
    _, toks_unseen = _build_synthetic_prermsnorm_checkpoint(src_dir, num_layers=3, seed=42)

    # Apply Fase 1 AGD first (0% runtime overhead!)
    agd_res = apply_agd_checkpoint_streaming(src_dir, agd_dir, device="cpu")
    assert agd_res["applied"] is True

    # Compile directly to native Q2_K GGUF v3 (Fase 2 Coupled BRECQ + OBC + Exact DCD + Per-Layer Scale Distill)
    comp_res = compile_checkpoint_direct_gguf_v3(
        agd_dir,
        gguf_out,
        default_qtype="Q2_K",
        dcd_sweeps=2,
        distill_steps=30,
        enable_on_policy_jsd=False,
        device="cpu",
    )
    assert comp_res["zero_intermediate"] is True
    size_before = gguf_out.stat().st_size

    # Measure STRICTLY UNSEEN HELD-OUT Gate 1 Parity BEFORE Fase 4 JSD
    gate_before = evaluate_gguf_v3_parity_gate(gguf_out, agd_dir, eval_tokens=toks_unseen, device="cpu")

    # Run Fase 4 `HYPERION-JSD-CG` IN-PLACE directly on `gguf_out`!
    jsd_res = distill_gguf_file_inplace(gguf_out, agd_dir, steps=40, lr=4e-3, seed=108, device="cpu")
    assert jsd_res["applied"] is True
    assert jsd_res["patched_tensors"] > 0
    assert gguf_out.stat().st_size == size_before  # EXACTLY 0 extra bytes!
    assert verify_gguf_file(gguf_out, min_bytes=128) is True

    # Measure STRICTLY UNSEEN HELD-OUT Gate 1 Parity AFTER exact FP16 binary repacking!
    gate_after = evaluate_gguf_v3_parity_gate(gguf_out, agd_dir, eval_tokens=toks_unseen, device="cpu")
    assert gate_after["forward_kl"] < gate_before["forward_kl"], (
        f"Expected Fase 4 HYPERION-JSD-CG to lower unseen held-out KL: before={gate_before['forward_kl']} after={gate_after['forward_kl']}"
    )
    assert gate_after["jsd"] < gate_before["jsd"]


def test_fase4_direct_gguf_v3_zero_intermediate_streaming_and_crash_resume(tmp_path: Path) -> None:
    """Verify Direct-to-GGUF v3 zero-intermediate compilation, full tokenizer metadata & crash-safe per-layer resume!"""
    from ultronforge.compress.gguf_obc import inspect_gguf_tensors
    from ultronforge.compress.gguf_stream_writer import compile_checkpoint_direct_gguf_v3
    from ultronforge.core.storage import verify_gguf_file

    src_dir = tmp_path / "src_ckpt"
    _build_synthetic_prermsnorm_checkpoint(src_dir, num_layers=2, seed=7)

    gguf_out = tmp_path / "direct_mixed.gguf"
    resume_file = tmp_path / "direct_mixed.resume.json"

    # First pass: compile full model cleanly with KL-Knapsack mixed precision (~3.8 bpw) & ZERO intermediate GGUF!
    res1 = compile_checkpoint_direct_gguf_v3(
        src_dir,
        gguf_out,
        target_bpw=3.8,
        dcd_sweeps=1,
        distill_steps=20,
        enable_on_policy_jsd=False,
        resume_state_path=resume_file,
        device="cpu",
    )
    assert res1["zero_intermediate"] is True
    assert res1["layers_compiled_now"] == 2
    assert res1["layers_resumed"] == 0
    assert verify_gguf_file(gguf_out, min_bytes=1024) is True
    # Confirm ZERO intermediate `.gguf` files were created anywhere in tmp_path!
    assert [p.name for p in tmp_path.glob("*.gguf")] == ["direct_mixed.gguf"]
    # Confirm GGUF v3 header is parseable and contains tokenizer metadata + all tensors!
    data_start, entries = inspect_gguf_tensors(gguf_out)
    assert data_start % 32 == 0
    assert len(entries) == res1["num_tensors"]
    assert "token_embd.weight" in entries and "blk.0.attn_q.weight" in entries and "blk.1.ffn_down.weight" in entries
    raw_hdr = gguf_out.read_bytes()[:data_start]
    assert b"tokenizer.ggml.tokens" in raw_hdr and b"tokenizer.chat_template" in raw_hdr

    # Simulate mid-compile crash after Layer 0 finished: keep Layer 0 tensors in resume ledger, drop Layer 1!
    layer0_done = [gn for gn in entries if gn == "token_embd.weight" or gn.startswith("blk.0.")]
    resume_file.write_text(
        json.dumps({"output_gguf": str(gguf_out), "completed_tensors": layer0_done, "completed_layers": [0]}),
        encoding="utf-8",
    )
    res2 = compile_checkpoint_direct_gguf_v3(
        src_dir,
        gguf_out,
        target_bpw=3.8,
        dcd_sweeps=1,
        distill_steps=20,
        enable_on_policy_jsd=False,
        resume_state_path=resume_file,
        device="cpu",
    )
    assert res2["layers_resumed"] == 1
    assert res2["layers_compiled_now"] == 1
    assert verify_gguf_file(gguf_out, min_bytes=1024) is True
    assert not resume_file.exists()  # cleaned up cleanly on completion!


def test_fase4_anti_lobotomy_4layer_protocol_and_runner_publisher_integration(tmp_path: Path) -> None:
    """Verify all 4 Anti-Lobotomy Gates (clean PASS vs lobotomized FAIL), plus v3.0 config/publisher wiring."""
    from ultronforge.compress.gguf_stream_writer import compile_checkpoint_direct_gguf_v3
    from ultronforge.config import ForgeRecipe, ModelSourceSpec, PublishConfig, QuantizationConfig
    from ultronforge.eval.anti_lobotomy import (
        GSM8K_EVAL_ITEMS,
        LOGIC_TRAP_ITEMS,
        run_anti_lobotomy_protocol,
    )
    from ultronforge.hub.publisher import generate_hf_model_card

    src_dir = tmp_path / "al_src"
    gguf_q6 = tmp_path / "al_q6k.gguf"
    _build_synthetic_prermsnorm_checkpoint(src_dir, num_layers=2, seed=19)
    compile_checkpoint_direct_gguf_v3(src_dir, gguf_q6, default_qtype="Q6_K", dcd_sweeps=1, distill_steps=15, device="cpu")

    # 1. Clean high-fidelity responder -> MUST PASS all 4 gates with LOSSLESS PARITY!
    ans_lookup = {item["question"]: f"Step-by-step calculation complete.\n#### {item['answer']}" for item in list(GSM8K_EVAL_ITEMS) + list(LOGIC_TRAP_ITEMS)}

    def _clean_gen(prompt: str, max_tokens: int) -> str:
        if prompt in ans_lookup:
            return ans_lookup[prompt]
        if '"query_metrics"' in prompt:
            return '{"tool": "query_metrics", "args": {"service": "inference-api", "window_minutes": 15, "include_p99": true}}'
        if '"deploy_model"' in prompt:
            return '{"tool": "deploy_model", "args": {"repo": "org/model-gguf", "replicas": 3, "tags": ["prod", "gguf"]}}'
        if "is_palindrome" in prompt:
            return "```python\ndef is_palindrome(s: str) -> bool:\n    c = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return c == c[::-1]\n```"
        if "merge_intervals" in prompt:
            return (
                "```python\ndef merge_intervals(intervals):\n    if not intervals: return []\n"
                "    intervals = sorted(intervals)\n    out = [intervals[0]]\n"
                "    for a, b in intervals[1:]:\n        if a <= out[-1][1]: out[-1] = [out[-1][0], max(out[-1][1], b)]\n"
                "        else: out.append([a, b])\n    return out\n```"
            )
        # Needle-in-a-haystack retrieval
        import re
        m = re.search(r"ULTRON-\d+-XK", prompt)
        return m.group(0) if m else "UNKNOWN"

    clean_rep = run_anti_lobotomy_protocol(
        generate_fn=_clean_gen,
        gguf_path=gguf_q6,
        source_dir=src_dir,
        needle_filler_sentences=20,
        output_dir=tmp_path / "al_out",
        device="cpu",
    )
    assert clean_rep["all_gates_passed"] is True
    assert clean_rep["gates_evaluated"] == 4
    assert clean_rep["verdict"] == "PASS_LOSSLESS_PARITY"
    assert clean_rep["overall_score"] >= 95.0
    assert (tmp_path / "al_out" / "anti_lobotomy_report.json").exists()

    # 2. Lobotomized responder (broken JSON, repetition loop, lost-in-the-middle failure) -> MUST FAIL!
    def _lobotomized_gen(prompt: str, max_tokens: int) -> str:
        if "query_metrics" in prompt:
            return "{broken json without closing brace"
        if "is_palindrome" in prompt:
            return "def is_palindrome(s): return True"
        if "CRITICAL SYSTEM RECORD" in prompt:
            return "I cannot recall the middle passkey."
        return ("the answer is repeating loop forever " * 10) + " 99999"

    bad_rep = run_anti_lobotomy_protocol(generate_fn=_lobotomized_gen, needle_filler_sentences=12)
    assert bad_rep["all_gates_passed"] is False
    assert bad_rep["verdict"] == "FAIL_LOBOTOMY_DETECTED"
    assert bad_rep["gates"]["gate_2_reasoning_math"]["repetition_collapses"] > 0
    assert bad_rep["gates"]["gate_3_agentic_coding_json"]["passed"] is False
    assert bad_rep["gates"]["gate_4_long_context_needle"]["lost_in_middle_detected"] is True

    # 3. Verify v3.0 config flags & HF Model Card Fase 4 telemetry rendering
    recipe = ForgeRecipe(
        name="qwen_hyperion_v3",
        source=ModelSourceSpec(input="Qwen/Qwen3-30B-A3B", param_billions=30.0),
        publish=PublishConfig(push_to_hub=False, hub_repo_id="org/qwen3-hyperion-v3"),
    )
    recipe.compress.quantization = QuantizationConfig(
        target_format="ULTRON_GGUF_DYNAMIC",
        target_size_gb=18.0,
        enable_on_policy_jsd=True,
        direct_gguf_streaming=True,
    )
    card = generate_hf_model_card(
        recipe,
        actual_artifact={
            "format": "ULTRON_GGUF_DYNAMIC",
            "size_gb": 17.85,
            "compression_ratio": 3.4,
            "jsd_distillation": {
                "applied": True,
                "patched_tensors": 28,
                "val_kl_before": 0.00639,
                "val_kl_after": 0.00305,
                "val_kl_reduction_ratio": 2.1,
            },
            "direct_gguf": {"zero_intermediate": True, "num_tensors": 312, "effective_bpw": 4.42},
        },
    )
    assert "HYPERION-GGUF v3.0" in card
    assert "HYPERION-JSD-CG" in card
    assert "Direct-to-GGUF v3 Zero-Intermediate Streaming" in card
