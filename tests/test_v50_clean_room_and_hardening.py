"""UltronForge v5.0 Clean-Room Verification & Core Engine Hardening Tests.

Verifies:
  1. In-Place BRECQ Hybrid Gated-Q + MoE Shared-Expert Refinement (fixing the v4.x bug where
     gated-Q `q_proj.shape[0] = 2*nh*hd` skipped the entire layer including Shared Experts!)
  2. Native `ultronforge verify <file.gguf>` CLI structural & histogram audit
  3. OCP Microscaling MXFP4 / NVFP4 round-trip parity (`mxfp4.py`)
  4. 1-Pass Activation Hessian diagonal calibration & safetensors persistence (`hessian_calib.py`)
  5. Global v5.0 Clean-Room guard confirming zero ULTRON-X / custom-loader / GGUF-Next leftovers
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file
from typer.testing import CliRunner

from ultronforge.cli import app as cli_app
from ultronforge.compress.gguf_brecq import refine_gguf_inplace_from_checkpoint
from ultronforge.compress.gguf_obc import pack_ggml_tensor, write_minimal_gguf_v3
from ultronforge.compress.hessian_calib import (
    collect_activation_hessian_pt,
    load_activation_hessian,
    save_activation_hessian,
)
from ultronforge.compress.mxfp4 import (
    dequantize_mxfp4_pt,
    dequantize_nvfp4_pt,
    quantize_mxfp4_pt,
)


def test_v50_brecq_refines_gated_q_and_moe_shared_expert_without_skipping_layer(tmp_path: Path) -> None:
    """When q_proj has gated-Q shape (2*nh*hd, d), BRECQ must NOT skip Q/K/V or MoE Shared Experts!"""
    torch.manual_seed(123)
    d, inter, nh, nkv, hd = 256, 256, 4, 2, 64
    vocab = 64

    src = tmp_path / "gated_moe_src"
    src.mkdir()
    cfg = {
        "model_type": "qwen4_moe_text",
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Heavy-tailed embedding activations so OBC+DCD strictly beats greedy Q2_K!
    emb = torch.randn(vocab, d) * 0.25
    emb[:, 0] *= 10.0
    emb[:, 7] *= 8.0

    sd = {
        "model.embed_tokens.weight": emb,
        "model.layers.0.input_layernorm.weight": torch.ones(d),
        # Gated-Q attention: q_proj has 2 * nh * hd rows!
        "model.layers.0.self_attn.q_proj.weight": torch.randn(2 * nh * hd, d) * 0.06,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(nkv * hd, d) * 0.06,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(nkv * hd, d) * 0.06,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d, nh * hd) * 0.06,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(d),
        # MoE Shared Expert SwiGLU triple (blk.0.ffn_*_shexp.weight)!
        "model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(inter, d) * 0.06,
        "model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(inter, d) * 0.06,
        "model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(d, inter) * 0.06,
    }
    save_file(sd, str(src / "model.safetensors"))

    gguf_p = tmp_path / "gated_moe.gguf"
    gguf_map = {
        "token_embd.weight": ("Q8_0", sd["model.embed_tokens.weight"]),
        "blk.0.attn_q.weight": ("Q2_K", sd["model.layers.0.self_attn.q_proj.weight"]),
        "blk.0.attn_k.weight": ("Q2_K", sd["model.layers.0.self_attn.k_proj.weight"]),
        "blk.0.attn_v.weight": ("Q2_K", sd["model.layers.0.self_attn.v_proj.weight"]),
        "blk.0.attn_output.weight": ("Q2_K", sd["model.layers.0.self_attn.o_proj.weight"]),
        "blk.0.ffn_gate_shexp.weight": ("Q2_K", sd["model.layers.0.mlp.shared_expert.gate_proj.weight"]),
        "blk.0.ffn_up_shexp.weight": ("Q2_K", sd["model.layers.0.mlp.shared_expert.up_proj.weight"]),
        "blk.0.ffn_down_shexp.weight": ("Q2_K", sd["model.layers.0.mlp.shared_expert.down_proj.weight"]),
    }
    from ultronforge.compress.gguf_obc import GGML_NAME_TO_ID

    specs = []
    for gname, (qt, t) in gguf_map.items():
        specs.append((gname, tuple(reversed(t.shape)), GGML_NAME_TO_ID[qt], pack_ggml_tensor(t, qt)))
    write_minimal_gguf_v3(gguf_p, {"general.architecture": "qwen2"}, specs)

    rep = refine_gguf_inplace_from_checkpoint(
        gguf_p,
        src,
        num_calib_seqs=4,
        seq_len=16,
        dcd_sweeps=1,
        distill_steps=20,
        device="cpu",
    )
    # Previously patched_tensors was 0 because gated-Q hit `continue` and skipped the entire layer!
    assert rep["patched_tensors"] >= 3, f"Expected gated-Q Q/K/V and Shared-Expert refinement, got {rep}"
    assert rep["mean_mse_reduction_ratio"] > 1.0


def test_v50_cli_verify_gguf_and_info(tmp_path: Path) -> None:
    from ultronforge.compress.gguf_obc import GGML_NAME_TO_ID

    runner = CliRunner()
    res_info = runner.invoke(cli_app, ["info"])
    assert res_info.exit_code == 0
    assert "HYPERION-GGUF" in res_info.stdout

    w1 = torch.randn(32, 256) * 0.05
    w2 = torch.randn(32, 256) * 0.05
    gguf_p = tmp_path / "sample_v5.gguf"
    write_minimal_gguf_v3(
        gguf_p,
        {"general.architecture": "qwen2"},
        [
            ("blk.0.attn_q.weight", (256, 32), GGML_NAME_TO_ID["Q4_K"], pack_ggml_tensor(w1, "Q4_K")),
            ("blk.0.attn_v.weight", (256, 32), GGML_NAME_TO_ID["Q8_0"], pack_ggml_tensor(w2, "Q8_0")),
        ],
    )
    res_ver = runner.invoke(cli_app, ["verify", str(gguf_p)])
    assert res_ver.exit_code == 0, res_ver.stdout
    parsed = json.loads(res_ver.stdout)
    assert parsed["valid"] is True
    assert parsed["gguf_version"] == 3
    assert parsed["tensor_count"] == 2
    assert parsed["quant_histogram"] == {"Q4_K": 1, "Q8_0": 1}


def test_v50_mxfp4_and_nvfp4_roundtrip_parity() -> None:
    torch.manual_seed(9)
    w = torch.randn(16, 128) * 0.4
    packed_flat, scales = quantize_mxfp4_pt(w, block_size=32, blocked_layout=False)
    rec_flat = dequantize_mxfp4_pt(packed_flat, scales, block_size=32)
    cos_flat = torch.nn.functional.cosine_similarity(w.reshape(-1), rec_flat.reshape(-1), dim=0).item()
    assert cos_flat > 0.985

    packed_blk, scales_blk = quantize_mxfp4_pt(w, block_size=32, blocked_layout=True)
    rec_blk = dequantize_mxfp4_pt(packed_blk, scales_blk, block_size=32)
    assert torch.allclose(rec_flat, rec_blk, atol=1e-6)

    # NVFP4 dequantizer with per-block float scale + global tensor scale
    nv_scales = torch.ones(16, 8, dtype=torch.float32) * 0.25
    nv_rec = dequantize_nvfp4_pt(packed_flat, nv_scales, tensor_scale=torch.tensor([2.0]), block_size=16)
    assert nv_rec.shape == w.shape
    assert torch.isfinite(nv_rec).all()


def test_v50_activation_hessian_calibration_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(32, 64, bias=False), nn.SiLU(), nn.Linear(64, 16, bias=False))
    x1 = torch.randn(4, 8, 32)
    x1[..., 0] *= 10.0  # Channel 0 has ~100x activation variance
    x2 = torch.randn(4, 8, 32)
    x2[..., 0] *= 10.0

    h_map = collect_activation_hessian_pt(model, [x1, x2], max_batches=2)
    assert "0.weight" in h_map and "2.weight" in h_map
    assert float(h_map["0.weight"][0]) > 25.0 * float(h_map["0.weight"][1:].mean())

    h_path = tmp_path / "activation_hessian.safetensors"
    save_activation_hessian(h_map, h_path)
    loaded = load_activation_hessian(h_path)
    assert torch.allclose(h_map["0.weight"], loaded["0.weight"], atol=1e-6)


def test_v50_zero_ultron_x_leftovers_across_code_docs_and_banners() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = (
        list((root / "src" / "ultronforge").rglob("*.py"))
        + list((root / "src" / "ultronforge").rglob("*.js"))
        + list((root / "src" / "ultronforge").rglob("*.html"))
        + list((root / "recipes").rglob("*.yaml"))
        + list((root / "notebooks").rglob("*.ipynb"))
        + [
            root / "README.md",
            root / "CHANGELOG.md",
            root / "CONTRIBUTING.md",
            root / "pyproject.toml",
            root / "docs" / "WHITEPAPER.md",
            root / "docs" / "assets" / "benchmark_pareto.svg",
        ]
    )
    banned_re = re.compile(r"ultron_x|ultron-x|gguf_next|gguf-next|vllm_plugin|cuda_ext|triton_base3|factored_moe|\bsvq\b", re.IGNORECASE)
    for fp in targets:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        m = banned_re.search(txt)
        assert m is None, f"Removed ULTRON-X/GGUF-Next token '{m.group(0)}' still present in {fp}"


def test_v50_zero_hype_data_only_hf_and_github_guard() -> None:
    """Ensure HF model-index reports sample counts/profiles and docs/cards contain no inflated claims."""
    from ultronforge.config import ForgeRecipe, ModelSourceSpec, QuantizationConfig
    from ultronforge.hub.publisher import (
        build_hf_model_index_yaml,
        generate_hf_model_card,
        render_frontier_benchmark_markdown,
    )

    sample_report = {
        "model_id": "org/demo-gguf",
        "profile": "quick",
        "overall_score": 68.5,
        "evaluated_at_utc": "2026-12-18T00:00:00Z",
        "suites": {
            "gsm8k": {
                "display_name": "GSM8K",
                "dataset": "openai/gsm8k",
                "category": "Math",
                "metric_name": "Exact Match",
                "metric_type": "accuracy",
                "score": 85.0,
                "stderr": 7.98,
                "total": 20,
                "mean_decode_tok_s": 40.0,
            }
        },
        "telemetry": {
            "decode_tok_s_mean": 40.0,
            "decode_tok_s_p50": 40.0,
            "prefill_tok_s_mean": 300.0,
            "ttft_ms_p50": 200.0,
            "vram_used_gb": 12.0,
            "artifact_size_gb": 16.0,
            "gpu_name": "Test GPU",
            "total_items_evaluated": 20,
            "total_errors": 0,
            "eval_duration_sec": 30.0,
        },
    }
    mi_yaml = build_hf_model_index_yaml("org/demo-gguf", sample_report)
    assert "(quick, n=20)" in mi_yaml

    md_eval = render_frontier_benchmark_markdown(sample_report)
    assert "quick" in md_eval.lower() and "variance" in md_eval.lower()
    assert "Enterprise Frontier" not in md_eval

    rec = ForgeRecipe(name="demo", source=ModelSourceSpec(input="org/base-model"))
    rec.compress.quantization = QuantizationConfig(target_format="ULTRON_GGUF_DYNAMIC")
    card = generate_hf_model_card(rec, frontier_report=sample_report)
    for bad in ("without altering persona", "near-lossless", "Max tok/s", "Zero Modding", "99.8%"):
        assert bad.lower() not in card.lower(), f"Inflated claim '{bad}' found in generated HF model card"

    root = Path(__file__).resolve().parents[1]
    assert not (root / "docs" / "RESEARCH_SUB20GB_GGUF_PARITY.md").exists()
    hype_re = re.compile(
        r"99\.[689]%|industry-leading|zero-loss|publication-grade|gold-standard|without altering persona|max tok/s|LOSSLESS_PARITY|dampak historis",
        re.IGNORECASE,
    )
    for fp in (
        root / "README.md",
        root / "CHANGELOG.md",
        root / "CONTRIBUTING.md",
        root / "pyproject.toml",
        root / "docs" / "WHITEPAPER.md",
        root / "docs" / "assets" / "benchmark_pareto.svg",
        root / "src" / "ultronforge" / "compress" / "quantize.py",
        root / "src" / "ultronforge" / "compress" / "gguf_reap.py",
        root / "src" / "ultronforge" / "eval" / "anti_lobotomy.py",
        root / "src" / "ultronforge" / "eval" / "hf_evaluator.py",
        root / "src" / "ultronforge" / "hub" / "publisher.py",
        root / "src" / "ultronforge" / "web" / "static" / "index.html",
        root / "src" / "ultronforge" / "web" / "static" / "app.js",
    ):
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        m = hype_re.search(txt)
        assert m is None, f"Inflated marketing phrase '{m.group(0)}' found in {fp}"


def test_v501_knapsack_protects_hybrid_mhc_ssm_ple_and_blocks_mtp_shadowing(tmp_path: Path) -> None:
    """Verify Hybrid/mHC/DeltaNet/PLE micro-critical tensors map to Q8_0 and MTP/visual keys never shadow blk.0."""
    from ultronforge.compress.gguf_knapsack import (
        hf_key_to_gguf_name,
        profile_checkpoint_for_knapsack,
        solve_knapsack_mixed_precision,
    )

    # MTP & visual keys must NEVER collide with decoder blk.0.*
    assert hf_key_to_gguf_name("mtp.layers.0.mlp.shared_expert.gate_proj.weight") == "mtp.layers.0.mlp.shared_expert.gate_proj.weight"
    assert hf_key_to_gguf_name("model.visual.blocks.0.mlp.gate_proj.weight") == "model.visual.blocks.0.mlp.gate_proj.weight"

    # Canonical Hybrid / mHC / DeltaNet / PLE mappings
    assert hf_key_to_gguf_name("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight") == "blk.0.hc_attn_up.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight") == "blk.0.hc_attn_down_inject.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.0.linear_attn.in_proj_a.weight") == "blk.0.ssm_beta_alpha.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.0.linear_attn.in_proj_b.weight") == "blk.0.ssm_beta_alpha.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.1.ple.key_proj.weight") == "blk.1.ple_key.weight"
    assert hf_key_to_gguf_name("model.language_model.layers.1.ple.value_proj.weight") == "blk.1.ple_value.weight"
    assert hf_key_to_gguf_name("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight") == "output_hc_down.weight"

    # End-to-end knapsack budget & flag emission on a compact Hybrid+mHC+PLE checkpoint
    torch.manual_seed(11)
    d = 256
    src = tmp_path / "hybrid_src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2, "hidden_size": d}}), encoding="utf-8")
    sd = {
        "model.language_model.embed_tokens.weight": torch.randn(512, d),
        "lm_head.weight": torch.randn(512, d),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.randn(64, d * 2),
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight": torch.randn(d * 2, 64),
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": torch.randn(64, d * 2),
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": torch.randn(4, d * 2),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(32, d),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.randn(32, d),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(d, d),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(16, d * 2, d),
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(16, d, d),
        "model.language_model.layers.1.ple.key_proj.weight": torch.randn(d, d),
        "model.language_model.layers.1.ple.value_proj.weight": torch.randn(d, d),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.randn(16, d * 2, d),
        "model.language_model.layers.1.mlp.experts.down_proj": torch.randn(16, d, d),
    }
    save_file(sd, str(src / "model.safetensors"))
    items = profile_checkpoint_for_knapsack(src)
    plan = solve_knapsack_mixed_precision(items, target_bpw=3.8)
    assert plan.gguf_assignments["blk.0.ssm_beta_alpha.weight"] == "Q8_0"
    assert plan.gguf_assignments["blk.0.hc_attn_up.weight"] == "Q8_0"
    assert plan.gguf_assignments["blk.0.hc_attn_down_inject.weight"] == "Q8_0"
    assert plan.gguf_assignments["blk.1.ple_key.weight"] == "Q8_0"
    assert plan.gguf_assignments["blk.1.ple_value.weight"] == "Q8_0"
    assert plan.gguf_assignments["output_hc_down.weight"] == "Q8_0"
    flags_joined = " ".join(plan.to_llama_quantize_flags())
    assert "ssm_beta_alpha" in flags_joined and "Q8_0" in flags_joined
    assert "hc_attn_down_inject" in flags_joined
    assert "ple_key" in flags_joined
    assert "output_hc_down" in flags_joined


def test_v501_split_gguf_ple_detection_and_url_slug_and_rotation_guards(tmp_path: Path) -> None:
    """Verify split-GGUF PLE scanning, `/tree/main` slug extraction, and rotation non-equivariant guards."""
    from ultronforge.compress.gguf_rotation import check_rotation_compatibility
    from ultronforge.core.storage import extract_model_slug, gguf_has_tensor_name

    # 1. URL /tree/main and /blob/... slug extraction must never return 'main'
    assert extract_model_slug("https://huggingface.co/Org/Model-v3/tree/main") == "Model-v3"
    assert extract_model_slug("https://huggingface.co/Org/Model-v3/blob/main/foo-00001-of-00002.gguf") == "Model-v3"
    assert extract_model_slug("Org/Model-v3/tree/main/") == "Model-v3"
    assert extract_model_slug("ollama run qwen3:32b") == "qwen3"

    # 2. Split-GGUF header scan finds `per_layer_token_embd` located in shard 00002-of-00002
    s1 = tmp_path / "Demo-UD-Q3_K_XL-00001-of-00002.gguf"
    s2 = tmp_path / "Demo-UD-Q3_K_XL-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF" + b"\x00" * 64 + b"blk.0.attn_q.weight" + b"\x00" * 64)
    s2.write_bytes(b"GGUF" + b"\x00" * 64 + b"per_layer_token_embd.weight" + b"\x00" * 64)
    assert gguf_has_tensor_name(s1, "per_layer_token_embd") is True
    assert gguf_has_tensor_name(s1, "nonexistent_tensor_xyz") is False

    # 3. Rotation check ignores visual tower norm biases on standard VLM, but blocks PLE key/value residual readers
    vlm_keys = [
        "model.visual.merger.norm.bias",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ]
    compat_vlm = check_rotation_compatibility({"text_config": {"model_type": "qwen3", "hidden_size": 2048}}, vlm_keys)
    assert compat_vlm.compatible is True

    compat_ple_reader = check_rotation_compatibility(
        {"text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048}},
        vlm_keys + ["model.language_model.layers.1.ple.key_proj.weight"],
        allow_hybrid_boundary=True,
    )
    assert compat_ple_reader.compatible is False

    compat_hc_mixer = check_rotation_compatibility(
        {"text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048}},
        vlm_keys + ["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        allow_hybrid_boundary=True,
    )
    assert compat_hc_mixer.compatible is False


def test_v510_compare_cli_and_fast_pipeline_config(tmp_path: Path) -> None:
    """Verify `ultronforge compare` (JSON + Markdown deltas) and v5.1.0 `imatrix_mode` config."""
    from ultronforge.config import QuantizationConfig
    from ultronforge.eval.compare import compare_eval_reports, render_comparison_markdown

    qcfg = QuantizationConfig(target_format="ULTRON_GGUF_DYNAMIC", imatrix_mode="gpu_only")
    assert qcfg.imatrix_mode == "gpu_only"
    assert qcfg.use_imatrix is True

    rep_a = {
        "model_id": "baseline/model-ud",
        "profile": "standard",
        "overall_score": 80.0,
        "suites": {
            "mmlu_pro": {"display_name": "MMLU-Pro", "score": 74.0, "stderr": 4.39, "correct": 74, "total": 100},
            "humaneval": {"display_name": "HumanEval+", "score": 86.0, "stderr": 3.47, "correct": 86, "total": 100},
        },
        "telemetry": {
            "decode_tok_s_mean": 40.0,
            "decode_tok_s_p50": 41.0,
            "prefill_tok_s_mean": 300.0,
            "ttft_ms_p50": 360.0,
            "artifact_size_gb": 28.76,
            "vram_used_gb": 20.02,
            "wikitext2_ppl": 6.95,
        },
    }
    rep_b = {
        "model_id": "candidate/model-uf",
        "profile": "standard",
        "overall_score": 81.5,
        "suites": {
            "mmlu_pro": {"display_name": "MMLU-Pro", "score": 77.0, "stderr": 4.21, "correct": 77, "total": 100},
            "humaneval": {"display_name": "HumanEval+", "score": 86.0, "stderr": 3.47, "correct": 86, "total": 100},
        },
        "telemetry": {
            "decode_tok_s_mean": 44.0,
            "decode_tok_s_p50": 45.1,
            "prefill_tok_s_mean": 360.0,
            "ttft_ms_p50": 315.0,
            "artifact_size_gb": 28.56,
            "vram_used_gb": 19.85,
            "wikitext2_ppl": 6.895,
        },
    }
    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    out_md = tmp_path / "diff.md"
    pa.write_text(json.dumps(rep_a), encoding="utf-8")
    pb.write_text(json.dumps(rep_b), encoding="utf-8")

    comp = compare_eval_reports(pa, pb, baseline_label="UD", candidate_label="UF")
    assert comp["summary"]["unweighted_mean"]["delta_pts"] == 1.5
    assert comp["summary"]["weighted_accuracy"]["delta_items"] == 3
    assert comp["summary"]["decode_tok_s_mean"]["delta_pct"] == 10.0
    assert comp["summary"]["wikitext2_ppl"]["delta"] == -0.055

    md = render_comparison_markdown(comp)
    assert "MMLU-Pro" in md and "+3.00% (+3)" in md and "+10.00%" in md

    runner = CliRunner()
    res = runner.invoke(cli_app, ["compare", str(pa), str(pb), "-a", "UD", "-b", "UF", "-o", str(out_md), "--json"])
    assert res.exit_code == 0, res.stdout
    parsed = json.loads(res.stdout)
    assert parsed["summary"]["weighted_accuracy"]["candidate_correct"] == 163
    assert out_md.exists() and "Head-to-Head Benchmark Comparison" in out_md.read_text(encoding="utf-8")


def test_v511_security_hardening_guards(tmp_path: Path) -> None:
    """Verify zero shell=True in src/, strict trust_remote_code opt-in, dunder sandbox guard, SSRF block, and clean requirements.txt."""
    import pytest
    from fastapi.testclient import TestClient

    from ultronforge.eval.anti_lobotomy import score_agentic_tool_coding_gate
    from ultronforge.runner import _run_convert_hf_to_gguf
    from ultronforge.web.app import app as studio_app

    root = Path(__file__).resolve().parents[1]

    # 1. Zero `shell=True` keyword calls anywhere in src/ultronforge/ (AST-verified)
    import ast

    for py_file in (root / "src" / "ultronforge").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        raise AssertionError(f"Unsafe shell=True call found in {py_file}:{node.lineno}")

    # 2. Portable requirements.txt (no local machine path leaks)
    req_txt = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "c:\\users" not in req_txt and "/users/" not in req_txt

    # 3. Strict trust_remote_code=False enforcement on custom auto_map checkpoints
    src_dir = tmp_path / "untrusted_ckpt"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"auto_map": {"AutoTokenizer": "evil.Tok"}}', encoding="utf-8")
    llama_dir = tmp_path / "llama"
    llama_dir.mkdir()
    (llama_dir / "convert_hf_to_gguf.py").write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="trust_remote_code=False"):
        _run_convert_hf_to_gguf(llama_dir, src_dir, tmp_path / "out.gguf", "bf16", trust_remote_code=False)

    # 4. Anti-lobotomy coding gate blocks dunder attribute sandbox escape payloads
    escape_payload = "```python\ndef is_palindrome(s):\n    return ().__class__.__base__.__subclasses__()\n```"
    gate = score_agentic_tool_coding_gate({}, {"code_01": escape_payload})
    assert gate["coding_pass_pct"] == 0.0
    assert any("dunder_attribute_not_allowed" in c["reason"] for c in gate["coding"])

    # 5. Studio chat proxy blocks cloud metadata / link-local SSRF targets
    client = TestClient(studio_app)
    for bad_url in ("http://169.254.169.254/latest/meta-data", "http://metadata.google.internal/computeMetadata/v1"):
        r = client.post(
            "/api/chat/proxy",
            json={"base_url": bad_url, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 403, f"Expected 403 SSRF block for {bad_url}, got {r.status_code}"
