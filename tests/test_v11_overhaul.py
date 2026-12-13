"""UltronForge v1.1.0 Architectural Overhaul Tests (#1 #2 #3 #4):
#1 Real standalone `ultron_x_loader_standalone.py` module (zero string literal duplication)
#2 One-click crash-safe `auto_calibrate_hessian_for_checkpoint` (streaming + resume)
#3 Native CUDA C++ `ultron_x_fused.cu` kernel source + 3-tier `fused_sparse_and_base3_gemv` equivalence
#4 Modular Studio UI (`styles.css` + `app.js` + slim `index.html`), WebSocket live jobs & Chat Playground proxy
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from safetensors.torch import save_file


def test_overhaul_1_standalone_loader_real_module_and_copy(tmp_path: Path) -> None:
    import ultronforge.compress.ultron_x_loader_standalone as standalone_mod
    from ultronforge.compress.ultron_x_runtime import STANDALONE_LOADER_PATH, write_ultron_x_hf_loader

    assert STANDALONE_LOADER_PATH.exists()
    for sym in (
        "UltronXLinear",
        "UltronXShardedNgramEmbedding",
        "UltronXFusedMoEExperts",
        "UltronXDeltaMoESharedBank",
        "UltronXDeltaMoELinear",
        "unpack_ultron_x_state_dict",
        "load_ultron_x_model",
    ):
        assert hasattr(standalone_mod, sym), f"Missing symbol {sym} in standalone module"

    out = write_ultron_x_hf_loader(tmp_path)
    assert out.exists()
    assert out.read_bytes() == STANDALONE_LOADER_PATH.read_bytes()


def test_overhaul_2_auto_hessian_calib_streaming_and_resume(tmp_path: Path) -> None:
    from ultronforge.compress.hessian_calib import auto_calibrate_hessian_for_checkpoint

    torch.manual_seed(17)
    ckpt = tmp_path / "giant_ckpt"
    ckpt.mkdir()
    emb = torch.randn((512, 128), dtype=torch.bfloat16) * 0.1
    emb[:, 0] *= 20.0  # Strong channel-0 outlier energy
    save_file(
        {
            "model.embed_tokens.weight": emb,
            "model.layers.0.mlp.gate_proj.weight": torch.randn((256, 128), dtype=torch.bfloat16) * 0.05,
            "model.layers.0.mlp.experts.gate_up_proj": torch.randn((8, 128, 128), dtype=torch.bfloat16) * 0.05,
        },
        str(ckpt / "model.safetensors"),
    )

    h_path = tmp_path / "activation_hessian.safetensors"
    # Force out-of-core streaming path (`max_full_load_gb=-1.0`)
    hess = auto_calibrate_hessian_for_checkpoint(ckpt, save_path=h_path, max_full_load_gb=-1.0)
    assert h_path.exists()
    assert "model.layers.0.mlp.gate_proj.weight" in hess
    assert "model.layers.0.mlp.experts.gate_up_proj" in hess
    h_vec = hess["model.layers.0.mlp.gate_proj.weight"]
    assert float(h_vec[0].item()) > float(h_vec.median().item()) * 100.0

    # Second call reuses cached file immediately
    hess_cached = auto_calibrate_hessian_for_checkpoint(ckpt, save_path=h_path, max_full_load_gb=-1.0)
    assert torch.allclose(hess_cached["model.layers.0.mlp.gate_proj.weight"], h_vec)


def test_overhaul_3_native_cuda_cpp_source_and_3tier_fused_gemv() -> None:
    from ultronforge.compress.ultron_x_runtime import (
        _block_hadamard_runtime,
        _build_base3_lut_runtime,
        _unpack_ternary_planes_runtime,
    )
    from ultronforge.compress.ultron_x_stream_pt import _compress_2d_dense_pt
    from ultronforge.kernels.cuda_ext import (
        CUDA_SRC_PATH,
        fused_sparse_and_base3_gemv,
        get_kernel_backend_status,
    )

    assert CUDA_SRC_PATH.exists()
    cu_src = CUDA_SRC_PATH.read_text(encoding="utf-8")
    assert "ultron_x_base3_gemv_kernel" in cu_src
    assert "ultron_x_sparse_outlier_add_kernel" in cu_src
    assert "PYBIND11_MODULE" in cu_src

    status = get_kernel_backend_status()
    assert status["cuda_source_exists"] is True
    assert status["pytorch_factored_ready"] is True
    assert status["active_tier"] in ("cuda_cpp_ext", "triton_base3", "pytorch_factored")

    # Verify exact mathematical equivalence of 3-tier fused_sparse_and_base3_gemv
    torch.manual_seed(33)
    m, n = 128, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.05
    packed, meta = _compress_2d_dense_pt(
        w, core_rank_ratio=0.08, salient_fraction=0.015, num_planes=1, group_size=64, device="cpu"
    )
    lut = _build_base3_lut_runtime(torch.device("cpu"))
    x = torch.randn((4, n), dtype=torch.float32)
    x_rot = _block_hadamard_runtime(x, max_block=meta["hadamard_block"])
    y_base = torch.randn((4, m), dtype=torch.float32) * 0.2

    y_fused = fused_sparse_and_base3_gemv(
        y_base,
        x,
        oidx=packed["outlier_idx"],
        oval=packed["outlier_val"],
        out_features=m,
        in_features=n,
        x_rot=x_rot,
        planes_packed=[packed["plane0_packed"]],
        planes_scale=[packed["plane0_scale"]],
        group_size=meta["group_size"],
        lut=lut,
    )

    # Explicit dense reference
    t_mat = _unpack_ternary_planes_runtime([packed["plane0_packed"]], [packed["plane0_scale"]], (m, n), meta["group_size"], lut)
    s_mat = torch.zeros(m * n, dtype=torch.float32)
    s_mat.index_add_(0, packed["outlier_idx"].long(), packed["outlier_val"].float())
    s_mat = s_mat.reshape(m, n)
    y_ref = y_base + F.linear(x, s_mat) + F.linear(x_rot, t_mat)
    assert (y_fused - y_ref).abs().max().item() < 1e-4


def test_overhaul_4_modular_studio_assets_websocket_jobs_and_chat_proxy() -> None:
    from fastapi.testclient import TestClient

    from ultronforge.web.app import STATIC_DIR, app as studio_app

    client = TestClient(studio_app)

    # 1. Modularized frontend assets exist with zero inline <style> and slim index.html (<500 lines vs old 1,228!)
    idx_text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert len(idx_text.splitlines()) < 500
    assert "<style>" not in idx_text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    html = client.get("/").text
    assert "/static/styles.css" in html
    assert "/static/app.js" in html
    assert "Chat Playground" in html

    # 2. System API exposes fused kernel tier
    sys_info = client.get("/api/system").json()
    assert "kernel_backend" in sys_info
    assert "active_tier" in sys_info["kernel_backend"]

    # 3. Live WebSocket job streaming (`ultronforge info`) + security guard
    assert client.post("/api/jobs/start", json={"command": "info; whoami"}).status_code == 403
    assert client.post("/api/jobs/start", json={"command": "rm -rf /"}).status_code == 403

    r_start = client.post("/api/jobs/start", json={"command": "info"})
    assert r_start.status_code == 200
    job = r_start.json()
    assert job["ws_url"].startswith("/ws/jobs/")

    logs: list[str] = []
    done_evt = None
    with client.websocket_connect(job["ws_url"]) as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "log":
                logs.append(msg["line"])
            elif msg["type"] == "done":
                done_evt = msg
                break
    assert done_evt is not None and done_evt["exit_code"] == 0
    assert any("UltronForge" in ln for ln in logs)

    # 4. Chat proxy URL scheme validation
    r_bad = client.post(
        "/api/chat/proxy",
        json={"base_url": "file:///etc/passwd", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_bad.status_code == 400


def test_ultron_x_hyper_naming_hf_url_normalize_and_serve_notebook() -> None:
    import json

    from ultronforge.core.estimator import QUANT_BITS_PER_PARAM
    from ultronforge.serve.server import normalize_hf_target

    assert "ULTRON_X_HYPER" in QUANT_BITS_PER_PARAM
    assert QUANT_BITS_PER_PARAM["ULTRON_X_HYPER"] == QUANT_BITS_PER_PARAM["ULTRON_X_SUB10GB"]

    assert normalize_hf_target("https://huggingface.co/org/my-ultron-x-model") == "org/my-ultron-x-model"
    assert normalize_hf_target("https://huggingface.co/org/my-model/tree/main") == "org/my-model"
    assert normalize_hf_target("org/my-model/") == "org/my-model"

    root = Path(__file__).resolve().parents[1]
    serve_nb = root / "notebooks" / "serve_ultronforge_colab.ipynb"
    assert serve_nb.exists()
    nb_data = json.loads(serve_nb.read_text(encoding="utf-8"))
    assert len(nb_data["cells"]) == 3
    joined = "\n".join("".join(c.get("source", [])) for c in nb_data["cells"])
    assert "MODEL_TO_SERVE" in joined and "serve_model(" in joined and "HF_TOKEN" in joined


def test_concrete_pretrained_model_without_from_config_loads_cleanly(tmp_path: Path, monkeypatch) -> None:
    """Regression test: concrete PreTrainedModel classes (e.g. Qwen4MoeForConditionalGeneration) lack `.from_config`."""
    import json
    import sys
    import types
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    from ultronforge.compress.ultron_x_loader_standalone import load_ultron_x_model

    class _DummyRotary(nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            self.config = config
            self.register_buffer("inv_freq", torch.linspace(1.0, 0.1, 8), persistent=False)

    class _ConcreteQwen4LikeModel(nn.Module):
        # Deliberately NO `.from_config` classmethod — mirrors real HF PreTrainedModel subclasses!
        def __init__(self, config) -> None:
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(16, 8)
            self.rotary_emb = _DummyRotary(config)
            self.lm_head = nn.Linear(8, 16, bias=False)

        def tie_weights(self) -> None:
            self.lm_head.weight = self.embed_tokens.weight

    class _DummyCfg:
        architectures = ["ConcreteQwen4LikeModel"]
        tie_word_embeddings = True

    fake_tf = types.ModuleType("transformers")
    fake_tf.ConcreteQwen4LikeModel = _ConcreteQwen4LikeModel  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = object  # type: ignore[attr-defined]
    fake_tf.AutoConfig = types.SimpleNamespace(from_pretrained=lambda *a, **k: _DummyCfg())  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: "dummy_tok")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    ckpt = tmp_path / "qwen4_like"
    ckpt.mkdir()
    emb_w = torch.randn(16, 8, dtype=torch.bfloat16)
    save_file({"embed_tokens.weight": emb_w}, str(ckpt / "model.safetensors"))
    # Deliberately write a STALE raw HF index.json missing the actual keys to verify self-healing rescan!
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"wrong.stale.key": "model.safetensors"}}),
        encoding="utf-8",
    )
    (ckpt / "ultron_x_manifest.json").write_text(
        json.dumps({"embed_tokens.weight": {"codec": "bf16_protected", "shape": [16, 8]}}),
        encoding="utf-8",
    )

    model, tok = load_ultron_x_model(ckpt, device="cpu", torch_dtype=torch.bfloat16, low_vram=True)
    assert tok == "dummy_tok"
    assert model.embed_tokens.weight.device.type == "cpu"
    assert model.rotary_emb.inv_freq.device.type == "cpu"
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()


def test_ultron_x_v41_attention_protection_2plane_ngram_and_cline_stop_usage(tmp_path: Path) -> None:
    """Verify ULTRON-X v4.1 protects ultra-sparse MoE Attention+PLE in BF16, uses 2-plane N-gram, and supports Cline OpenAI stop/usage."""
    import json
    import torch
    from fastapi.testclient import TestClient
    from safetensors.torch import save_file

    from ultronforge.compress.ultron_x_stream_pt import stream_compress_hf_to_ultron_x
    from ultronforge.core.storage import ResumeCheckpointState
    from ultronforge.serve.server import InferenceBackend, create_openai_app

    src = tmp_path / "src_ultra_moe"
    src.mkdir()
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
            "model.language_model.layers.1.ple.key_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn(8000, 128, dtype=torch.bfloat16),
        },
        str(src / "model.safetensors"),
    )
    raw_cfg = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256}}
    (src / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    work = tmp_path / "work"
    stage = work / "stage"
    stream_compress_hf_to_ultron_x(
        repo_id="local/qwen4_v41",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=None,
        source_dir=src,
        active_root=work,
        staging_dir=stage,
        state=ResumeCheckpointState(work / "resume.json"),
        mode="ULTRON_X_HYPER",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, *a, **k: fn(*a, **k),
        purge_blob_fn=lambda p: None,
    )
    man = json.loads((stage / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    assert man["model.language_model.layers.0.self_attn.q_proj.weight"]["codec"] == "bf16_protected"
    assert man["model.language_model.layers.1.ple.key_proj.weight"]["codec"] == "bf16_protected"
    assert man["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["svq_dim"] == 3
    assert man["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["num_planes"] == 0

    # Cline OpenAI stop sequence + stream_options include_usage test
    backend = InferenceBackend(
        "qwen4-ultron-x",
        generate_fn=lambda msgs, t, p, m: ("<write_to_file>ok</write_to_file>TRAILING", 10, 8),
        stream_fn=lambda msgs, t, p, m: iter(["<write_to_file>", "ok", "</write_to_file>", "TRAILING"]),
    )
    client = TestClient(create_openai_app(backend))
    r_non = client.post(
        "/v1/chat/completions",
        json={"model": "qwen4-ultron-x", "messages": [{"role": "user", "content": "hi"}], "stop": ["</write_to_file>"]},
    )
    assert r_non.status_code == 200
    assert r_non.json()["choices"][0]["message"]["content"] == "<write_to_file>ok"

    r_str = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen4-ultron-x",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stop": ["</write_to_file>"],
            "stream_options": {"include_usage": True},
        },
    )
    assert r_str.status_code == 200
    assert "TRAILING" not in r_str.text
    assert '"usage"' in r_str.text and "[DONE]" in r_str.text
