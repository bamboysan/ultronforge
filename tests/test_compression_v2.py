"""Comprehensive Phase 1 v2 tests: Universal Resolver, Dynamic Introspector, FP8 Dequant,
QuaRot Hadamard, SmoothQuant, KL Quality Gate, MoEfication, MTP, 3-Tier Storage,
HF Model Card, Cloud Notebook AST + Hardware-Agnostic Audit, and IDE API Security.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import numpy as np
from fastapi.testclient import TestClient

from ultronforge.arch.introspector import analyze_config_and_index
from ultronforge.arch.resolver import parse_ollama_identifier, resolve_model_input, score_hf_candidate
from ultronforge.colab.generator import (
    compile_cloud_python_script,
    generate_colab_notebook,
    generate_github_colab_notebook,
)
from ultronforge.compress.moefy import (
    merge_redundant_moe_experts,
    moefy_checkpoint_streaming,
    moefy_ffn_weights,
)
from ultronforge.compress.mtp import build_speculative_mtp_draft_adapter, detect_mtp_tensors
from ultronforge.compress.quantize import (
    build_gguf_pipeline_commands,
    get_full_quantization_catalog,
    quantize_groupwise_symmetric,
)
from ultronforge.compress.rotation import (
    apply_block_hadamard,
    compute_offline_fusable_smoothquant,
    hadamard_matrix,
)
from ultronforge.compress.sensitivity import (
    build_mixed_precision_plan,
    compute_logit_parity_metrics,
    compute_tensor_sensitivity,
)
from ultronforge.config import ForgeRecipe
from ultronforge.core.storage import ResumeCheckpointState, plan_storage_strategy
from ultronforge.core.streaming import (
    SafetensorsCheckpoint,
    create_synthetic_checkpoint,
    dequantize_fp8_blockwise,
)
from ultronforge.hub.publisher import generate_hf_model_card, write_publish_bundle_metadata
from ultronforge.web.app import app


def test_universal_resolver_urls_ollama_and_local(tmp_path: Path) -> None:
    r_url = resolve_model_input("https://huggingface.co/Qwen/Qwen4-72B-Instruct", allow_network_search=False)
    assert r_url.source_kind == "huggingface"
    assert r_url.repo_or_path == "Qwen/Qwen4-72B-Instruct"

    r_comm = resolve_model_input("https://huggingface.co/community/Kimi-K3-Pro-Modified/tree/v2", allow_network_search=False)
    assert r_comm.repo_or_path == "community/Kimi-K3-Pro-Modified"
    assert r_comm.revision == "v2"

    r_ollama = resolve_model_input("ollama run qwen3:32b", allow_network_search=False)
    assert r_ollama.source_kind == "ollama_resolved"
    assert r_ollama.repo_or_path == "Qwen/Qwen3-32B"

    r_ollama_hf = resolve_model_input("ollama run hf.co/moonshotai/Kimi-K2-Instruct:Q4_K_M", allow_network_search=False)
    assert r_ollama_hf.repo_or_path == "moonshotai/Kimi-K2-Instruct"

    r_local = resolve_model_input(str(tmp_path), allow_network_search=False)
    assert r_local.source_kind == "local"

    # Namespaced Ollama parser & candidate ranking (handles underscore->hyphen author & strips precision suffixes!)
    ns, mod_part, mod_toks, size_toks = parse_ollama_identifier("huihui_ai/Qwen4-abliterated:35b-a3b-BF16")
    assert ns == "huihui_ai"
    assert "qwen4" in mod_toks and "abliterated" in mod_toks
    assert size_toks == ["35b", "a3b"]
    s_full = score_hf_candidate(
        "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated",
        ns_variants={"huihui_ai", "huihui-ai"},
        model_tokens=mod_toks,
        size_tokens=size_toks,
    )
    s_gguf = score_hf_candidate(
        "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF",
        ns_variants={"huihui_ai", "huihui-ai"},
        model_tokens=mod_toks,
        size_tokens=size_toks,
    )
    assert s_full > s_gguf + 50.0


def test_dynamic_introspector_future_moe_mla_mtp_fp8_and_vlm() -> None:
    # Future frontier FP8 MoE + MLA + Native MTP checkpoint (e.g. Kimi/DeepSeek/Qwen4-style)
    cfg = {
        "model_type": "kimi_k3_future",
        "architectures": ["KimiK3ForCausalLM"],
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "num_attention_heads": 64,
        "kv_lora_rank": 512,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "num_nextn_predict_layers": 2,
        "vocab_size": 129280,
        "quantization_config": {"quant_method": "fp8"},
    }
    w_index = {
        "metadata": {"total_size": 120 * (1024**3)},
        "weight_map": {
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": "model-00001.safetensors",
            "model.layers.0.mlp.experts.0.gate_proj.weight": "model-00001.safetensors",
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "model-00001.safetensors",
            "model.mtp.0.proj.weight": "model-00002.safetensors",
        },
    }
    prof = analyze_config_and_index("moonshotai/Kimi-K3-Pro", "huggingface", cfg, w_index)
    assert prof.is_moe is True
    assert prof.num_experts == 256
    assert prof.num_active_experts == 8
    assert prof.attention_type == "MLA"
    assert prof.has_native_mtp is True
    assert prof.mtp_num_layers == 2
    assert prof.is_prequantized_fp8 is True
    assert prof.gguf_compatibility == "verify_preflight"
    assert prof.requires_trust_remote_code is True
    assert "mtp" in prof.protected_tensor_patterns

    # Nested VLM text backbone detection
    vlm_cfg = {
        "model_type": "gemma3",
        "architectures": ["Gemma3ForConditionalGeneration"],
        "vision_config": {"hidden_size": 1152},
        "text_config": {"model_type": "gemma3_text", "hidden_size": 3840, "num_hidden_layers": 48, "num_attention_heads": 16, "num_key_value_heads": 8},
    }
    vlm_prof = analyze_config_and_index("google/gemma-3-12b-it", "huggingface", vlm_cfg)
    assert vlm_prof.is_multimodal_vlm is True
    assert vlm_prof.layer_prefix == "language_model.model.layers"
    assert vlm_prof.attention_type == "GQA"

    # Qwen4 Hybrid Linear+Full Attention + nested `mtp` dict + `dtype`
    q4_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "mtp": {"hybrid": True, "num_hidden_layers": 1},
        },
    }
    q4_prof = analyze_config_and_index("huihui-ai/Huihui-Qwen4-35B-A3B-abliterated", "ollama_resolved", q4_cfg)
    assert q4_prof.is_moe is True and q4_prof.num_experts == 256 and q4_prof.num_active_experts == 8
    assert "Hybrid" in q4_prof.attention_type
    assert q4_prof.has_native_mtp is True and q4_prof.mtp_num_layers == 1
    assert q4_prof.source_dtype == "bfloat16"


def test_fp8_blockwise_dequantization() -> None:
    w_q = np.ones((200, 300), dtype=np.float32) * 2.0
    scales = np.array([[0.5, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
    deq = dequantize_fp8_blockwise(w_q, scales, block_size=(128, 128))
    assert deq.shape == (200, 300)
    assert abs(deq[0, 0] - 1.0) < 1e-5
    assert abs(deq[199, 299] - 10.0) < 1e-5


def test_quarot_hadamard_orthogonality_and_sqnr_boost() -> None:
    h = hadamard_matrix(64)
    np.testing.assert_allclose(h.T @ h, np.eye(64, dtype=np.float32), atol=1e-5)

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32)
    w = rng.normal(0.0, 1.0, size=(48, 64)).astype(np.float32)
    # Inject extreme outlier column (typical LLM quantization destroyer!)
    w[:, 3] *= 35.0
    x[:, 3] *= 25.0

    # Exact lossless invariance in full precision: (X Q)(W Q)^T == X W^T
    x_rot = apply_block_hadamard(x, axis=-1, max_block=64)
    w_rot = apply_block_hadamard(w, axis=-1, max_block=64)
    np.testing.assert_allclose(x_rot @ w_rot.T, x @ w.T, rtol=1e-4, atol=1e-3)

    # Provable INT4 SQNR improvement after Hadamard dispersion!
    _, sqnr_raw, _, _, _ = quantize_groupwise_symmetric(w, bits=4, group_size=64)
    _, sqnr_rot, _, _, _ = quantize_groupwise_symmetric(w_rot, bits=4, group_size=64)
    assert sqnr_rot > sqnr_raw + 3.0

    # Offline-fusable SmoothQuant migrates activation outliers (classic LLM regime: spiky X, normal W)
    w_norm = rng.normal(0.0, 1.0, size=(48, 64)).astype(np.float32)
    act_max = np.max(np.abs(x), axis=0)
    sq = compute_offline_fusable_smoothquant(w_norm, act_max, alpha=0.5)
    np.testing.assert_allclose((x * sq.inv_activation_scales[None, :]) @ sq.smoothed_weight.T, x @ w_norm.T, rtol=1e-4, atol=1e-3)
    assert sq.outlier_reduction_ratio > 2.5


def test_kl_parity_gate_and_mixed_precision_sensitivity() -> None:
    rng = np.random.default_rng(21)
    orig = rng.normal(0.0, 2.5, size=(32, 128)).astype(np.float32)
    near_exact = orig + rng.normal(0.0, 0.02, size=orig.shape).astype(np.float32)
    corrupted = orig + rng.normal(0.0, 3.5, size=orig.shape).astype(np.float32)

    m_pass = compute_logit_parity_metrics(orig, near_exact, max_kl=0.03, min_top1_agreement=0.92)
    assert m_pass.passed is True
    assert m_pass.kl_forward < 0.01
    assert m_pass.top1_agreement > 0.95

    m_fail = compute_logit_parity_metrics(orig, corrupted, max_kl=0.03, min_top1_agreement=0.92)
    assert m_fail.passed is False
    assert "ROLLBACK" in m_fail.reason

    # Sensitivity scoring distinguishes outlier tensors from Gaussian tensors
    w_gauss = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    w_outlier = w_gauss.copy()
    w_outlier[0, 0] = 40.0
    assert compute_tensor_sensitivity(w_outlier) > compute_tensor_sensitivity(w_gauss)

    plan = build_mixed_precision_plan(
        {
            "model.embed_tokens.weight": 2.0,
            "model.layers.0.self_attn.v_proj.weight": 8.5,
            "model.layers.5.mlp.down_proj.weight": 1.2,
            "lm_head.weight": 3.0,
            "model.mtp.0.proj.weight": 2.1,
        },
        base_quant="IQ4_XS",
        protected_quant="Q6_K",
        ultra_protected_quant="Q8_0",
    )
    assert plan.tensor_assignments["lm_head.weight"] == "Q8_0"
    assert plan.tensor_assignments["model.mtp.0.proj.weight"] == "Q8_0"
    assert plan.tensor_assignments["model.layers.0.self_attn.v_proj.weight"] == "Q6_K"
    assert plan.tensor_assignments["model.layers.5.mlp.down_proj.weight"] == "IQ4_XS"


def test_moefication_exact_reconstruction_and_mtp_draft(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    h, inter = 32, 64
    g = rng.normal(0.0, 0.2, size=(inter, h)).astype(np.float32)
    u = rng.normal(0.0, 0.2, size=(inter, h)).astype(np.float32)
    d = rng.normal(0.0, 0.2, size=(h, inter)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(4, h)).astype(np.float32)

    def silu(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + np.exp(-z))

    dense_out = (silu(x @ g.T) * (x @ u.T)) @ d.T

    moef = moefy_ffn_weights(g, u, d, num_experts=4, seed=42)
    assert len(moef.expert_gates) == 4
    assert sum(moef.expert_sizes) == inter
    # When all experts are active with unit gating, MoEfied output MUST exactly equal Dense FFN output!
    moe_sum = np.zeros_like(dense_out)
    for eg, eu, ed in zip(moef.expert_gates, moef.expert_ups, moef.expert_downs):
        moe_sum += (silu(x @ eg.T) * (x @ eu.T)) @ ed.T
    np.testing.assert_allclose(moe_sum, dense_out, rtol=1e-4, atol=1e-4)

    # Full checkpoint MoEfication
    src = tmp_path / "dense_ckpt"
    create_synthetic_checkpoint(src, num_layers=2, hidden_size=32, intermediate_size=64, seed=5)
    m_res = moefy_checkpoint_streaming(src, tmp_path / "moe_ckpt", num_experts=4, active_experts=2, dtype="float32")
    assert m_res["num_experts"] == 4
    ckpt = SafetensorsCheckpoint(tmp_path / "moe_ckpt")
    assert ckpt.load_config()["num_local_experts"] == 4
    assert ckpt.has_key("model.layers.0.mlp.experts.3.down_proj.weight")

    # Expert similarity merging
    e_base = rng.normal(size=(16, 16)).astype(np.float32)
    experts = [e_base, e_base + 0.001, rng.normal(size=(16, 16)).astype(np.float32), rng.normal(size=(16, 16)).astype(np.float32)]
    merged_exps, pairs = merge_redundant_moe_experts(experts, target_num_experts=3)
    assert len(merged_exps) == 3
    assert pairs[0] == (0, 1)

    # MTP detection + external speculative draft adapter
    assert detect_mtp_tensors(["model.layers.0.weight", "model.mtp.0.proj.weight", "nextn_predict.0.weight"]) == [
        "model.mtp.0.proj.weight",
        "nextn_predict.0.weight",
    ]
    mtp_res = build_speculative_mtp_draft_adapter(
        tmp_path / "mtp_adapter", base_model_id="Qwen/Qwen3-14B", hidden_size=32, num_heads=3, dtype="float32"
    )
    assert mtp_res["num_mtp_heads"] == 3
    assert (tmp_path / "mtp_adapter" / "mtp_adapter_config.json").exists()


def test_storage_overflow_strategies_and_resumable_state(tmp_path: Path) -> None:
    # Ample multi-TB local storage -> fast local_workspace
    p1 = plan_storage_strategy("auto", tmp_path, estimated_peak_gb=180.0, free_local_override_gb=4500.0)
    assert p1.selected_mode == "local_workspace"

    # Tight local disk + ample external mount -> spillover
    p2 = plan_storage_strategy(
        "auto", tmp_path, estimated_peak_gb=120.0, external_mount_path="/mnt/vol", free_local_override_gb=40.0, free_external_override_gb=500.0
    )
    assert p2.selected_mode == "external_mount_spillover"

    # Tight everywhere -> zero-full-copy shard-by-shard streaming
    p3 = plan_storage_strategy(
        "auto", tmp_path, estimated_peak_gb=300.0, external_mount_path="/mnt/vol", free_local_override_gb=40.0, free_external_override_gb=15.0
    )
    assert p3.selected_mode == "streaming_shard_by_shard"

    st = ResumeCheckpointState(tmp_path / "resume_state.json")
    st.mark_stage_done("stage_full_prepare", "/out/full")
    st.mark_shard_done("model-00001-of-00010.safetensors")
    st2 = ResumeCheckpointState(tmp_path / "resume_state.json")
    assert st2.is_stage_done("stage_full_prepare") is True
    assert st2.is_shard_done("model-00001-of-00010.safetensors") is True


def test_phase1_recipes_cloud_notebooks_ast_hf_card_and_hardware_agnostic_audit(tmp_path: Path) -> None:
    import pytest
    from pydantic import ValidationError

    cat = get_full_quantization_catalog()
    assert len(cat["gpu_quants"]) >= 9
    assert len(cat["gguf_quants"]) >= 18

    yaml_files = sorted(Path("recipes").glob("*.yaml"))
    assert len(yaml_files) >= 3

    # Verify strict hub_repo_id validation rejects double slashes and colons
    with pytest.raises(ValidationError):
        ForgeRecipe.model_validate({
            "name": "bad_repo_test",
            "source": {"input": "org/model"},
            "publish": {"push_to_hub": True, "hub_repo_id": "example-user/nested-org/model:35b"},
        })
    ok_rec = ForgeRecipe.model_validate({
        "name": "good_repo_test",
        "source": {"input": "org/model"},
        "publish": {"push_to_hub": True, "hub_repo_id": "example-user/ultron-compressed-model"},
    })
    assert ok_rec.publish.hub_repo_id == "example-user/ultron-compressed-model"

    forbidden_device_phrases = ["laptop 14", "ram 14 gb", "colab l4", "nvidia l4"]
    forbidden_preset_models = ["qwen/", "deepseek-ai/", "meta-llama/", "moonshotai/"]
    for yf in yaml_files:
        raw_yaml_low = yf.read_text(encoding="utf-8").lower()
        for preset in forbidden_preset_models:
            assert preset not in raw_yaml_low, f"Hardcoded model preset '{preset}' found in {yf.name}"

        rec = ForgeRecipe.from_yaml(yf)
        meta = write_publish_bundle_metadata(tmp_path / rec.name, rec)
        card_text = Path(meta["readme_path"]).read_text(encoding="utf-8")
        assert card_text.startswith("---\nbase_model:")
        assert "quantized_by: UltronForge" in card_text

        if rec.compress.quantization.gguf_quants:
            cmds = build_gguf_pipeline_commands("./full", "./gguf", rec.compress.quantization.gguf_quants)
            assert any("convert_hf_to_gguf.py" in c for c in cmds)

        # Verify strict 1-to-1 single output enforcement!
        assert len(rec.compress.quantization.gpu_quants) + len(rec.compress.quantization.gguf_quants) + (1 if rec.compress.quantization.export_full_safetensors else 0) == 1

        # Verify BOTH GitHub-backed AND Standalone Cloud Notebooks parse cleanly!
        gh_nb_out = tmp_path / f"{rec.name}_github.ipynb"
        generate_github_colab_notebook(rec, gh_nb_out)
        gh_nb = nbformat.read(str(gh_nb_out), as_version=4)
        for cell in gh_nb.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
        assert "ultronforge.runner" in "\n".join(c.source for c in gh_nb.cells)

        nb_out = tmp_path / f"{rec.name}_cloud.ipynb"
        generate_colab_notebook(rec, nb_out)
        reloaded = nbformat.read(str(nb_out), as_version=4)
        full_nb_text = "\n".join(c.source for c in reloaded.cells)
        full_nb_low = full_nb_text.lower()
        for phrase in forbidden_device_phrases:
            assert phrase not in full_nb_low, f"Found hardcoded device string '{phrase}' in {yf.name}"
        # Verify anti-disconnect crash-safe download guards are present!
        assert "purge_file_and_blob" in full_nb_text
        assert "download_with_retry" in full_nb_text
        assert "max_workers=2" in full_nb_text

        for cell in reloaded.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)

        script = compile_cloud_python_script(rec)
        ast.parse(script)


def test_ide_backend_endpoints_and_security_guards(tmp_path: Path) -> None:
    client = TestClient(app)

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    assert len(r_sys.json()["quantization_catalog"]["gguf_quants"]) >= 18

    r_tree = client.get("/api/files/tree")
    assert r_tree.status_code == 200
    r_read = client.get("/api/files/read", params={"path": "recipes/01_balanced_compression.yaml"})
    assert r_read.status_code == 200
    yaml_text = r_read.json()["content"]

    # Path traversal MUST be blocked with 403!
    assert client.get("/api/files/read", params={"path": "../../Windows/win.ini"}).status_code == 403
    assert client.post("/api/files/write", json={"path": "src/ultronforge/cli.py", "content": "hack"}).status_code == 403
    assert client.post("/api/files/write", json={"path": "../evil.yaml", "content": "hack"}).status_code == 403

    # YAML live validation endpoint
    r_val = client.post("/api/yaml/validate", json={"yaml_text": yaml_text})
    assert r_val.status_code == 200
    assert r_val.json()["valid"] is True
    assert "base_model:" in r_val.json()["model_card"]

    # Inspect endpoint (offline unit check)
    r_insp = client.post("/api/inspect", json={"model_input": "ollama run qwen3:32b", "allow_network": False})
    assert r_insp.status_code == 200
    assert r_insp.json()["resolved"]["repo_or_path"] == "Qwen/Qwen3-32B"

    # CLI allowlist security: allowed command works, arbitrary/disallowed commands blocked with 403!
    r_ok = client.post("/api/cli/exec", json={"command": "info"})
    assert r_ok.status_code == 200
    assert r_ok.json()["exit_code"] == 0
    assert client.post("/api/cli/exec", json={"command": "rm -rf /"}).status_code == 403
    assert client.post("/api/cli/exec", json={"command": "studio"}).status_code == 403
