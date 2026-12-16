"""Core Platform Tests: Universal Resolver, Dynamic Introspector, FP8 Dequant,
3-Tier Storage, HF Model Card, Cloud Notebook AST + Hardware-Agnostic Audit,
and IDE API Security.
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
from ultronforge.compress.quantize import (
    build_gguf_pipeline_commands,
    get_full_quantization_catalog,
    quantize_groupwise_symmetric,
)
from ultronforge.config import ForgeRecipe
from ultronforge.core.storage import ResumeCheckpointState, plan_storage_strategy
from ultronforge.core.streaming import dequantize_fp8_blockwise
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


def test_groupwise_quantization_sanity() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 1.0, size=(48, 64)).astype(np.float32)
    _, sqnr, _, _, q_bytes = quantize_groupwise_symmetric(w, bits=4, group_size=64)
    assert sqnr > 14.0
    assert q_bytes < w.size * 2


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
