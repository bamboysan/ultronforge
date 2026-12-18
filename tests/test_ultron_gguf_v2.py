"""ULTRON-GGUF v2 End-to-End Real PyTorch Verification Suite (Milestones 1-4):
- Milestone 1: Offline-Fusable Global Orthogonal Rotation (power-of-2 & non-power-of-2, exact logit invariance < 1e-4, kurtosis reduction, safety guards, streaming checkpoint rotation)
- Milestone 2: Universal Automated KL-Divergence Knapsack Mixed-Precision Solver (exact byte budget, router/boundary/attention protection, distortion reduction vs uniform, `--tensor-type` CLI flags)
- Milestone 3: Bit-Exact Native `ggml` Block Encoders (`Q8_0`, `Q4_K`, `IQ4_XS`, `Q2_K`), Cholesky Inverse-Hessian OBC + Zero-Overhead Superblock Scale Self-Distillation, and GGUF v3 Binary Parser & In-Place Patcher
- Milestone 4: End-to-End Integration (`ULTRON_GGUF_DYNAMIC`, Estimator, Ollama `Modelfile`, HF Model Card, Colab Notebook, and Head-to-Head `run_gguf_v2_benchmark`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def _build_synthetic_prermsnorm_checkpoint(
    *,
    hidden: int,
    inter: int,
    num_layers: int = 2,
    vocab: int = 128,
    tied_lm_head: bool = True,
    seed: int = 7,
) -> tuple[dict[str, torch.Tensor], dict]:
    gen = torch.Generator().manual_seed(seed)
    cfg = {
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab,
        "tie_word_embeddings": tied_lm_head,
    }
    state: dict[str, torch.Tensor] = {}
    emb = torch.randn((vocab, hidden), generator=gen) * 0.3
    emb[:, 0] *= 15.0
    emb[:, 7] *= 12.0
    state["model.embed_tokens.weight"] = emb

    for li in range(num_layers):
        p = f"model.layers.{li}"
        g1 = 0.7 + 0.8 * torch.rand((hidden,), generator=gen)
        g1[0] *= 5.0
        g2 = 0.7 + 0.8 * torch.rand((hidden,), generator=gen)
        g2[7] *= 4.0
        state[f"{p}.input_layernorm.weight"] = g1
        state[f"{p}.post_attention_layernorm.weight"] = g2
        for nm, (r, c) in [
            ("self_attn.q_proj.weight", (hidden, hidden)),
            ("self_attn.k_proj.weight", (hidden, hidden)),
            ("self_attn.v_proj.weight", (hidden, hidden)),
            ("self_attn.o_proj.weight", (hidden, hidden)),
            ("mlp.gate_proj.weight", (inter, hidden)),
            ("mlp.up_proj.weight", (inter, hidden)),
            ("mlp.down_proj.weight", (hidden, inter)),
        ]:
            w = torch.randn((r, c), generator=gen) * 0.05
            if c == hidden:
                w[:, 0] *= 8.0
                w[:, 7] *= 6.0
            state[f"{p}.{nm}"] = w
        state[f"{p}.self_attn.o_proj.bias"] = torch.randn((hidden,), generator=gen) * 0.02
        state[f"{p}.mlp.down_proj.bias"] = torch.randn((hidden,), generator=gen) * 0.02

    state["model.norm.weight"] = 0.8 + 0.5 * torch.rand((hidden,), generator=gen)
    if not tied_lm_head:
        state["lm_head.weight"] = torch.randn((vocab, hidden), generator=gen) * 0.08
    return state, cfg


def _run_prermsnorm_forward(state: dict[str, torch.Tensor], tokens: torch.Tensor, num_layers: int) -> torch.Tensor:
    def _rmsnorm(x: torch.Tensor, g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * g

    h = F.embedding(tokens, state["model.embed_tokens.weight"].float())
    bsz, seqlen, d = h.shape
    nh = 4
    hd = d // nh
    for li in range(num_layers):
        p = f"model.layers.{li}"
        hn = _rmsnorm(h, state[f"{p}.input_layernorm.weight"].float())
        q = F.linear(hn, state[f"{p}.self_attn.q_proj.weight"].float()).view(bsz, seqlen, nh, hd).transpose(1, 2)
        k = F.linear(hn, state[f"{p}.self_attn.k_proj.weight"].float()).view(bsz, seqlen, nh, hd).transpose(1, 2)
        v = F.linear(hn, state[f"{p}.self_attn.v_proj.weight"].float()).view(bsz, seqlen, nh, hd).transpose(1, 2)
        attn = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(float(hd)), dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, seqlen, d)
        h = h + F.linear(attn, state[f"{p}.self_attn.o_proj.weight"].float(), state.get(f"{p}.self_attn.o_proj.bias"))
        hn2 = _rmsnorm(h, state[f"{p}.post_attention_layernorm.weight"].float())
        mid = F.silu(F.linear(hn2, state[f"{p}.mlp.gate_proj.weight"].float())) * F.linear(hn2, state[f"{p}.mlp.up_proj.weight"].float())
        h = h + F.linear(mid, state[f"{p}.mlp.down_proj.weight"].float(), state.get(f"{p}.mlp.down_proj.bias"))
    hf = _rmsnorm(h, state["model.norm.weight"].float())
    lm_w = state.get("lm_head.weight", state["model.embed_tokens.weight"]).float()
    return F.linear(hf, lm_w)


@pytest.mark.parametrize("hidden,inter", [(128, 256), (192, 384)])
def test_milestone1_global_orthogonal_rotation_invariance_pow2_and_nonpow2(
    tmp_path: Path, hidden: int, inter: int
) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ultronforge.compress.gguf_rotation import (
        apply_global_orthogonal_pt,
        check_rotation_compatibility,
        fuse_orthogonal_rotation_state_dict,
        rotate_checkpoint_streaming,
    )

    # 1. Exact orthogonality & self-inverse property Q^T Q = I, Q = Q^T for BOTH pow2 and non-pow2!
    eye = torch.eye(hidden, dtype=torch.float32)
    q_mat = apply_global_orthogonal_pt(eye, axis=-1)
    assert (q_mat - q_mat.T).abs().max().item() < 1e-5
    assert (q_mat.T @ q_mat - eye).abs().max().item() < 1e-5

    # 2. Exact logit invariance & heavy outlier kurtosis reduction in-memory (including tied lm_head untying!)
    state, cfg = _build_synthetic_prermsnorm_checkpoint(hidden=hidden, inter=inter, num_layers=2, tied_lm_head=True)
    tokens = torch.tensor([[1, 5, 17, 42, 63, 19], [3, 8, 22, 91, 11, 4]], dtype=torch.long)
    logits_orig = _run_prermsnorm_forward(state, tokens, num_layers=2)

    rot_state, rot_cfg, report = fuse_orthogonal_rotation_state_dict(state, cfg, device="cpu")
    assert report["applied"] is True
    assert rot_cfg["tie_word_embeddings"] is False
    assert "lm_head.weight" in rot_state
    assert report["outlier_kurtosis_reduction"] > 2.0

    logits_rot = _run_prermsnorm_forward(rot_state, tokens, num_layers=2)
    max_diff = (logits_orig - logits_rot).abs().max().item()
    assert max_diff < 1e-4, f"Rotation broke logit invariance for hidden={hidden}: max_diff={max_diff}"

    # 3. 2-pass streaming shard-by-shard checkpoint rotation on disk matches identically!
    src_dir = tmp_path / f"src_{hidden}"
    dst_dir = tmp_path / f"rot_{hidden}"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    keys = sorted(state.keys())
    half = len(keys) // 2
    save_file({k: state[k] for k in keys[:half]}, str(src_dir / "model-00001-of-00002.safetensors"))
    save_file({k: state[k] for k in keys[half:]}, str(src_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: ("model-00001-of-00002.safetensors" if i < half else "model-00002-of-00002.safetensors") for i, k in enumerate(keys)}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8")

    s_rep = rotate_checkpoint_streaming(src_dir, dst_dir, device="cpu")
    assert s_rep["applied"] is True
    assert s_rep["outlier_kurtosis_reduction"] > 2.0

    loaded_rot: dict[str, torch.Tensor] = {}
    for sf in sorted(dst_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                loaded_rot[k] = f.get_tensor(k)
    logits_stream = _run_prermsnorm_forward(loaded_rot, tokens, num_layers=2)
    assert (logits_orig - logits_stream).abs().max().item() < 1e-4

    # 4. Strict safety guard cleanly rejects non-equivariant architectures!
    assert check_rotation_compatibility({"model_type": "qwen4_moe_text", "hidden_size": 2048}, []).compatible is False
    assert check_rotation_compatibility({"model_type": "gpt2", "hidden_size": 768}, []).compatible is False
    assert (
        check_rotation_compatibility(
            {"model_type": "llama", "hidden_size": 128},
            ["model.layers.0.input_layernorm.weight", "model.layers.0.input_layernorm.bias"],
        ).compatible
        is False
    )
    assert (
        check_rotation_compatibility(
            {"model_type": "qwen3_moe", "hidden_size": 128},
            ["model.layers.0.linear_attn.in_proj.weight"],
        ).compatible
        is False
    )


def test_milestone2_kl_knapsack_mixed_precision_solver(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from ultronforge.compress.gguf_knapsack import (
        GGML_RANK_MAP,
        profile_checkpoint_for_knapsack,
        solve_knapsack_mixed_precision,
    )

    ckpt_dir = tmp_path / "moe_knapsack_ckpt"
    ckpt_dir.mkdir()
    num_layers = 8
    d, inter = 256, 512
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "hidden_size": d, "num_hidden_layers": num_layers}),
        encoding="utf-8",
    )
    torch.manual_seed(11)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((512, d)) * 0.1,
        "lm_head.weight": torch.randn((512, d)) * 0.1,
        "model.norm.weight": torch.ones((d,)),
    }
    for li in range(num_layers):
        p = f"model.layers.{li}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((d,))
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn((d, d)) * 0.05
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn((d, d)) * 0.05
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn((d, d)) * 0.05
        tensors[f"{p}.mlp.gate.weight"] = torch.randn((64, d)) * 0.05  # MoE Router!
        tensors[f"{p}.mlp.experts.gate_up_proj.weight"] = torch.randn((8, 2 * inter, d)) * 0.04
        tensors[f"{p}.mlp.experts.down_proj.weight"] = torch.randn((8, d, inter)) * 0.04
    save_file(tensors, str(ckpt_dir / "model.safetensors"))

    items = profile_checkpoint_for_knapsack(ckpt_dir)
    plan = solve_knapsack_mixed_precision(items, target_bpw=2.85)

    assert plan.predicted_bytes <= plan.target_bytes
    assert plan.effective_bpw <= 2.90
    assert plan.distortion_reduction_ratio > 1.3, f"Expected Knapsack to beat uniform, got {plan.distortion_reduction_ratio}"

    # Routers MUST stay Q8_0 (protected!)
    for li in range(num_layers):
        assert plan.assignments[f"model.layers.{li}.mlp.gate.weight"] == "Q8_0"

    # Attention V/O MUST receive higher precision than middle MoE gate_up_proj!
    mid_attn_v = GGML_RANK_MAP[plan.assignments["model.layers.4.self_attn.v_proj.weight"]]
    mid_moe_gu = GGML_RANK_MAP[plan.assignments["model.layers.4.mlp.experts.gate_up_proj.weight"]]
    assert mid_attn_v > mid_moe_gu

    # CLI flags must be valid llama-quantize overrides
    flags = plan.to_llama_quantize_flags()
    assert any("--output-tensor-type" in fl for fl in flags)
    assert any("--token-embedding-type" in fl for fl in flags)
    assert any("--tensor-type" in fl for fl in flags)


def test_milestone3_direct_ggml_obc_scale_distill_and_inplace_patcher(tmp_path: Path) -> None:
    from ultronforge.compress.gguf_obc import (
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q4_K,
        inspect_gguf_tensors,
        pack_ggml_tensor,
        patch_gguf_tensors_inplace,
        quantize_obc_ggml,
        unpack_ggml_tensor,
        write_minimal_gguf_v3,
    )
    from ultronforge.core.storage import verify_gguf_file

    torch.manual_seed(99)
    m, n = 64, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.06
    # Realistic correlated + heavy-tailed outlier activation channels (where OBC + scale distillation shines!)
    x = torch.randn((192, n), dtype=torch.float32) * 0.5
    x[:, 0] *= 12.0
    x[:, 5] *= 9.0
    x[:, 17] = x[:, 0] * 0.85 + torch.randn((192,)) * 0.15
    h_mat = (x.T @ x) / float(x.shape[0])

    # 1. Exact bit-level block sizes & roundtrip sanity for all 4 native ggml formats
    expected_bytes = {
        "Q8_0": (m * n // 32) * 34,
        "Q4_K": (m * n // 256) * 144,
        "IQ4_XS": (m * n // 256) * 136,
        "Q2_K": (m * n // 256) * 84,
    }
    for qt, exp_b in expected_bytes.items():
        raw = pack_ggml_tensor(w, qt)
        assert len(raw) == exp_b
        w_rec = unpack_ggml_tensor(raw, (m, n), qt)
        assert tuple(w_rec.shape) == (m, n)
        assert torch.isfinite(w_rec).all()

    # 2. Cholesky Inverse-Hessian OBC + Zero-Overhead Scale Self-Distillation beats greedy at IDENTICAL bytes!
    obc_payloads: dict[str, tuple[int, bytes]] = {}
    for qt, g_id in [("Q2_K", GGML_TYPE_Q2_K), ("IQ4_XS", GGML_TYPE_IQ4_XS), ("Q4_K", GGML_TYPE_Q4_K)]:
        raw_opt, w_opt, metrics = quantize_obc_ggml(
            w,
            qt,
            calib_x=x,
            distill_steps=45,
            device="cpu",
        )
        assert len(raw_opt) == expected_bytes[qt], f"OBC changed byte length for {qt}!"
        assert metrics["mse_reduction_ratio"] > 1.25, f"Expected OBC+ScaleDistill to beat greedy on {qt}: {metrics}"
        assert metrics["sqnr_gain_db"] > 0.9, f"Expected >0.9 dB SQNR gain on {qt}: {metrics}"
        obc_payloads[f"blk.0.test_{qt.lower()}.weight"] = (g_id, raw_opt)

    # 3. Direct GGUF v3 binary write -> header parse -> in-place tensor patch -> exact readback!
    gguf_file = tmp_path / "ultron_v2_test.gguf"
    greedy_tensors = [
        ("blk.0.test_q2_k.weight", (n, m), GGML_TYPE_Q2_K, pack_ggml_tensor(w, "Q2_K")),
        ("blk.0.test_iq4_xs.weight", (n, m), GGML_TYPE_IQ4_XS, pack_ggml_tensor(w, "IQ4_XS")),
        ("blk.0.test_q4_k.weight", (n, m), GGML_TYPE_Q4_K, pack_ggml_tensor(w, "Q4_K")),
    ]
    write_minimal_gguf_v3(
        gguf_file,
        metadata={"general.architecture": "qwen2", "general.name": "ultron_test", "qwen2.block_count": 1},
        tensors=greedy_tensors,
    )
    assert verify_gguf_file(gguf_file, min_bytes=128) is True

    _, entries = inspect_gguf_tensors(gguf_file)
    assert len(entries) == 3
    assert entries["blk.0.test_q4_k.weight"].ggml_type == GGML_TYPE_Q4_K

    patch_res = patch_gguf_tensors_inplace(gguf_file, obc_payloads)
    assert patch_res["patched_tensors"] == 3
    assert verify_gguf_file(gguf_file, min_bytes=128) is True

    # Read patched raw bytes directly from disk and verify bit-for-bit equality with OBC output!
    with gguf_file.open("rb") as f:
        for tname, (_, exp_raw) in obc_payloads.items():
            f.seek(entries[tname].abs_offset)
            assert f.read(len(exp_raw)) == exp_raw


def test_milestone4_integration_modelfile_arena_and_colab() -> None:
    from ultronforge.compress.quantize import GGUF_QUANT_CATALOG, generate_ollama_modelfile
    from ultronforge.config import ForgeRecipe, GGUF_FORMAT_IDS, ModelSourceSpec, PublishConfig, QuantizationConfig
    from ultronforge.core.estimator import QUANT_BITS_PER_PARAM, estimate_recipe_resources
    from ultronforge.eval.arena import run_gguf_v2_benchmark
    from ultronforge.hub.publisher import generate_hf_model_card

    # 1. Config, Catalog & Estimator integration
    assert "ULTRON_GGUF_DYNAMIC" in GGUF_FORMAT_IDS
    assert "ULTRON_GGUF_DYNAMIC" in QUANT_BITS_PER_PARAM
    assert GGUF_QUANT_CATALOG[0]["id"] == "ULTRON_GGUF_DYNAMIC"

    recipe = ForgeRecipe(
        name="qwen_70b_ultron",
        source=ModelSourceSpec(input="Qwen/Qwen2.5-72B-Instruct", param_billions=72.0),
        publish=PublishConfig(push_to_hub=True, hub_repo_id="org/qwen72b-ultron-gguf"),
    )
    recipe.compress.quantization = QuantizationConfig(target_format="ULTRON_GGUF_DYNAMIC", target_size_gb=18.5)
    est = estimate_recipe_resources(recipe)
    assert est.artifact_sizes_gb["ULTRON_GGUF_DYNAMIC"] == pytest.approx(18.5, abs=0.01)

    # 2. Ollama Modelfile & HF Model Card integration
    mf = generate_ollama_modelfile("qwen_70b_ultron-ULTRON_GGUF_DYNAMIC.gguf", raw_cfg={"model_type": "qwen2"})
    assert "FROM ./qwen_70b_ultron-ULTRON_GGUF_DYNAMIC.gguf" in mf
    assert "<|im_start|>" in mf

    card = generate_hf_model_card(
        recipe,
        actual_artifact={
            "format": "ULTRON_GGUF_DYNAMIC",
            "size_gb": 18.42,
            "compression_ratio": 7.81,
            "rotation_report": {"applied": True, "rotated_tensors": 562, "outlier_kurtosis_reduction": 6.4},
            "knapsack_plan": {"effective_bpw": 2.15, "dominant_base_quant": "IQ2_XS", "distortion_reduction_vs_uniform": 2.41},
        },
    )
    assert "ollama run hf.co/org/qwen72b-ultron-gguf" in card
    assert "ULTRON_GGUF_DYNAMIC" in card
    assert "Compression Telemetry" in card

    # 3. Colab notebook exposes ULTRON_GGUF_DYNAMIC & TARGET_SIZE_GB
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "run_ultronforge_colab.ipynb"
    nb_txt = nb_path.read_text(encoding="utf-8")
    assert "ULTRON_GGUF_DYNAMIC" in nb_txt
    assert "TARGET_SIZE_GB" in nb_txt

    # 4. Head-to-head real PyTorch ULTRON-GGUF v2 Arena beats Stock Greedy llama.cpp at identical bytes!
    rep = run_gguf_v2_benchmark(seed=42, device="cpu")
    assert rep["rotation_invariance_kl"] < 1e-6
    by_m = {r["method"]: r for r in rep["results"]}
    assert by_m["ULTRON-GGUF v2 (Q2_K)"]["linear_bytes"] == by_m["Stock Q2_K (Greedy)"]["linear_bytes"]
    assert by_m["ULTRON-GGUF v2 (Q2_K)"]["kl_div"] < by_m["Stock Q2_K (Greedy)"]["kl_div"]
    assert by_m["ULTRON-GGUF v2 (Q4_K)"]["kl_div"] < by_m["Stock Q4_K (Greedy)"]["kl_div"]
    assert by_m["ULTRON-GGUF v2 (IQ4_XS)"]["kl_div"] < by_m["Stock IQ4_XS (Greedy)"]["kl_div"]
