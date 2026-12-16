"""HYPERION-GGUF Fase 3 (UltronForge v2.5.0) Real PyTorch Verification Suite:
1. REAP-OMP+ vs Standard REAP on 100% unseen held-out tokens (50% MoE pruning 16E -> 8E, both with and without shared expert):
   - Proves REAP-OMP+ covers far more unique functional prototypes and achieves >2.0x lower held-out MSE (+3.0 dB) vs Standard REAP!
2. Joint Structural + Precision Rate-Distortion Budget Solver (`solve_joint_reap_knapsack_budget`):
   - Keeps 100% of experts (0% pruning!) on 35B-80B models that fit cleanly at <= 20 GB!
   - Automatically triggers Pareto-optimal uniform `E_keep < E` on 235B-671B MoE models targeting <= 20 GB, lifting MoE BPW into the viable zone!
3. Streaming MoE + Zipfian PLE Compaction (`compact_moe_checkpoint_streaming` & `compact_ple_ngram_zipfian`):
   - Verifies BOTH 3D Fused MoE (`gate_up_proj` + `down_proj`) AND 2D Separated-Expert MoE (`experts.i.*`) + PLE N-Gram table compaction + updated `config.json` `num_local_experts`!
4. Empirical Layer-Wise KL-Distortion Profiling (`profile_empirical_kl_distortions`):
   - Measures real CausalLM Logit KL per tensor across native `ggml` anchors and feeds them directly into `solve_knapsack_mixed_precision`, proving it prioritizes empirically high-KL layers!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def test_fase3_reap_omp_plus_beats_standard_reap_on_unseen_heldout_tokens() -> None:
    from ultronforge.compress.gguf_reap import prune_moe_layer_reap_omp

    torch.manual_seed(42)
    b_tok, d, d_ff, e_tot, top_k = 256, 256, 256, 16, 4
    x_cal = torch.randn((b_tok, d)) * 0.6
    x_eval = torch.randn((b_tok, d)) * 0.6  # 100% unseen held-out evaluation batch!

    base_g = torch.randn((d_ff, d)) * 0.05
    base_u = torch.randn((d_ff, d)) * 0.05
    base_d = torch.randn((d, d_ff)) * 0.05
    protos = [
        (base_g + torch.randn((d_ff, d)) * 0.04, base_u + torch.randn((d_ff, d)) * 0.04, base_d + torch.randn((d, d_ff)) * 0.04)
        for _ in range(8)
    ]
    wg = torch.stack([protos[i % 8][0] + torch.randn((d_ff, d)) * (0.004 if i >= 8 else 0.0) for i in range(e_tot)])
    wu = torch.stack([protos[i % 8][1] + torch.randn((d_ff, d)) * (0.004 if i >= 8 else 0.0) for i in range(e_tot)])
    wd = torch.stack([protos[i % 8][2] + torch.randn((d, d_ff)) * (0.004 if i >= 8 else 0.0) for i in range(e_tot)])
    wr = torch.randn((e_tot, d)) * 0.15
    wr[:4] *= 1.5
    wr[8:12] = wr[:4] + torch.randn((4, d)) * 0.02

    wsg = torch.randn((d_ff, d)) * 0.05
    wsu = torch.randn((d_ff, d)) * 0.05
    wsd = torch.randn((d, d_ff)) * 0.05

    # 1. With shared expert (DeepSeek-V3/V4, Qwen4, Llama-4 style)
    res_sh = prune_moe_layer_reap_omp(
        wg, wu, wd, wr, x_cal,
        e_keep=8, top_k=top_k,
        w_sh_gate=wsg, w_sh_up=wsu, w_sh_down=wsd,
        eval_x=x_eval, device="cpu",
    )
    assert res_sh["w_gate"].shape == (8, d_ff, d)
    assert res_sh["w_router"].shape == (8, d)
    assert res_sh["w_sh_down"].shape == (d, d_ff)
    assert res_sh["metrics"]["mse_reduction_vs_reap"] > 2.0, f"Expected >2.0x lower held-out MSE vs Standard REAP: {res_sh['metrics']}"
    assert res_sh["metrics"]["sqnr_gain_db_vs_reap"] > 3.0
    assert res_sh["metrics"]["cosine_reap_omp_plus"] > 0.93

    # 2. Without shared expert (Mixtral / Qwen3-MoE style)
    res_nosh = prune_moe_layer_reap_omp(
        wg, wu, wd, wr, x_cal,
        e_keep=8, top_k=top_k,
        eval_x=x_eval, device="cpu",
    )
    assert res_nosh["w_sh_down"] is None
    assert res_nosh["metrics"]["mse_reduction_vs_reap"] > 1.8


def test_fase3_joint_reap_knapsack_budget_planner_across_scales() -> None:
    from ultronforge.compress.gguf_knapsack import TensorSensitivityItem
    from ultronforge.compress.gguf_reap import solve_joint_reap_knapsack_budget

    # Case A: 35B MoE + 33GB PLE N-Gram targeting 19.5 GB -> MUST keep 100% of experts (0% pruning!)
    items_35b = [
        TensorSensitivityItem("model.embed_tokens.weight", "token_embd.weight", 400_000_000, (150000, 2560), 10.0, 3.0, "Q4_K", role="embed"),
        TensorSensitivityItem("model.layers.0.self_attn.v_proj.weight", "blk.0.attn_v.weight", 3_000_000_000, (2560, 2560), 8.0, 3.0, "IQ4_XS", role="attn_vo"),
        TensorSensitivityItem("model.layers.1.ple.ple_embedding.ngram_embedding.weight", "ple", 16_500_000_000, (1000000, 16500), 1.0, 3.0, "IQ2_XXS", role="ngram"),
        TensorSensitivityItem("model.layers.0.mlp.experts.gate_up_proj.weight", "blk.0.ffn_gate_up_exps.weight", 30_000_000_000, (256, 2048, 2560), 1.0, 3.0, "IQ2_XXS", role="ffn_gate_up"),
    ]
    plan_35b = solve_joint_reap_knapsack_budget(items_35b, target_gb=19.5, num_experts=256, top_k=8)
    assert plan_35b.should_prune_moe is False
    assert plan_35b.target_experts == 256

    # Case B: 235B MoE (128 experts, top-8) targeting 19.5 GB -> MUST activate Pareto REAP-OMP+ pruning!
    items_235b = [
        TensorSensitivityItem("model.embed_tokens.weight", "token_embd.weight", 600_000_000, (150000, 4096), 10.0, 3.0, "Q4_K", role="embed"),
        TensorSensitivityItem("model.layers.0.self_attn.v_proj.weight", "blk.0.attn_v.weight", 8_000_000_000, (4096, 4096), 8.0, 3.0, "IQ4_XS", role="attn_vo"),
        TensorSensitivityItem("model.layers.0.mlp.experts.gate_up_proj.weight", "blk.0.ffn_gate_up_exps.weight", 226_000_000_000, (128, 4096, 4096), 1.0, 3.0, "IQ1_M", role="ffn_gate_up"),
    ]
    plan_235b = solve_joint_reap_knapsack_budget(items_235b, target_gb=19.5, num_experts=128, top_k=8)
    assert plan_235b.should_prune_moe is True
    assert 32 <= plan_235b.target_experts < 128
    assert plan_235b.estimated_moe_bpw_after > plan_235b.estimated_moe_bpw_before * 1.5
    assert plan_235b.estimated_moe_bpw_after >= 1.55


def test_fase3_streaming_moe_and_zipfian_ple_compaction_3d_and_2d(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ultronforge.compress.gguf_reap import compact_moe_checkpoint_streaming, compact_ple_ngram_zipfian

    torch.manual_seed(55)
    # 1. Zipfian PLE compaction retains >98% energy while zeroing low-energy tail rows
    ple_w = torch.randn((512, 64)) * 0.05
    ple_w[:100] *= 6.0  # Hot Zipfian head rows!
    ple_w[400:] *= 0.05  # Cold tail rows!
    ple_c, ple_rep = compact_ple_ngram_zipfian(ple_w, zero_floor_percentile=20.0)
    assert ple_rep["applied"] is True
    assert ple_rep["zeroed_rows"] >= 100
    assert ple_rep["retained_energy_pct"] > 99.0
    assert (ple_c[:100] - ple_w[:100]).abs().max().item() == 0.0

    # 2. Streaming checkpoint compaction on BOTH 3D Fused MoE (Layer 0) + PLE AND 2D Separated MoE (Layer 1)!
    d, d_ff, vocab, e_orig, e_keep = 64, 64, 64, 8, 4
    src_dir = tmp_path / "moe_src"
    dst_dir = tmp_path / "moe_dst"
    src_dir.mkdir()
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": d,
        "num_hidden_layers": 2,
        "num_experts": e_orig,
        "num_experts_per_tok": 2,
        "vocab_size": vocab,
    }
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    st: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((vocab, d)) * 0.4,
        "model.norm.weight": torch.ones((d,)),
        "lm_head.weight": torch.randn((vocab, d)) * 0.1,
        # Layer 0: 3D Fused MoE + Shared Expert + PLE N-Gram!
        "model.layers.0.post_attention_layernorm.weight": torch.ones((d,)),
        "model.layers.0.ple.ple_embedding.ngram_embedding.weight": ple_w,
        "model.layers.0.mlp.gate.weight": torch.randn((e_orig, d)) * 0.15,
        "model.layers.0.mlp.experts.gate_up_proj.weight": torch.randn((e_orig, 2 * d_ff, d)) * 0.05,
        "model.layers.0.mlp.experts.down_proj.weight": torch.randn((e_orig, d, d_ff)) * 0.05,
        "model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn((d_ff, d)) * 0.05,
        "model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn((d_ff, d)) * 0.05,
        "model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn((d, d_ff)) * 0.05,
        # Layer 1: 2D Separated-Expert MoE!
        "model.layers.1.post_attention_layernorm.weight": torch.ones((d,)),
        "model.layers.1.mlp.gate.weight": torch.randn((e_orig, d)) * 0.15,
    }
    for ei in range(e_orig):
        st[f"model.layers.1.mlp.experts.{ei}.gate_proj.weight"] = torch.randn((d_ff, d)) * 0.05
        st[f"model.layers.1.mlp.experts.{ei}.up_proj.weight"] = torch.randn((d_ff, d)) * 0.05
        st[f"model.layers.1.mlp.experts.{ei}.down_proj.weight"] = torch.randn((d, d_ff)) * 0.05
    save_file(st, str(src_dir / "model.safetensors"))

    rep = compact_moe_checkpoint_streaming(src_dir, dst_dir, e_keep=e_keep, device="cpu")
    assert rep["applied"] is True
    assert rep["compacted_moe_layers"] == 2
    assert rep["compacted_ple_tables"] == 1

    new_cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    assert new_cfg["num_experts"] == e_keep

    with safe_open(str(dst_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert f.get_tensor("model.layers.0.mlp.gate.weight").shape == (e_keep, d)
        assert f.get_tensor("model.layers.0.mlp.experts.gate_up_proj.weight").shape == (e_keep, 2 * d_ff, d)
        assert f.get_tensor("model.layers.0.mlp.experts.down_proj.weight").shape == (e_keep, d, d_ff)
        assert f.get_tensor("model.layers.1.mlp.gate.weight").shape == (e_keep, d)
        assert "model.layers.1.mlp.experts.3.gate_proj.weight" in keys
        assert "model.layers.1.mlp.experts.4.gate_proj.weight" not in keys


def test_fase3_empirical_layer_kl_distortion_guides_knapsack_solver() -> None:
    from ultronforge.compress.gguf_knapsack import (
        GGML_RANK_MAP,
        TensorSensitivityItem,
        profile_empirical_kl_distortions,
        solve_knapsack_mixed_precision,
    )

    torch.manual_seed(91)
    vocab, d = 64, 256
    toks = torch.randint(0, vocab, (2, 12))
    emb = torch.randn((vocab, d)) * 0.5
    lm_head = torch.randn((vocab, d)) * 0.15

    # Two identically sized matrices, BUT `layer_critical` has 12x larger contribution to final logits!
    w_crit = torch.randn((d, d)) * 0.18
    w_mild = torch.randn((d, d)) * 0.015
    state = {"w_crit": w_crit, "w_mild": w_mild}

    def _fwd(sd: dict[str, torch.Tensor]) -> torch.Tensor:
        h = F.embedding(toks, emb)
        h = h + F.linear(h, sd["w_crit"]) + F.linear(h, sd["w_mild"])
        return F.linear(h, lm_head)

    # Give BOTH items identical blind priors -> ONLY empirical KL profiling can tell which one is critical!
    items = [
        TensorSensitivityItem("w_crit", "blk.0.ffn_down.weight", d * d, (d, d), 1.0, 3.0, "Q2_K", "Q8_0", True),
        TensorSensitivityItem("w_mild", "blk.1.ffn_down.weight", d * d, (d, d), 1.0, 3.0, "Q2_K", "Q8_0", True),
    ]
    measured = profile_empirical_kl_distortions(items, state, _fwd, anchor_types=("Q2_K", "IQ4_XS", "Q4_K", "Q8_0"), device="cpu")
    assert measured["w_crit"]["Q2_K"] > measured["w_mild"]["Q2_K"] * 10.0

    # Solve Knapsack at mid-budget 4.0 bpw -> MUST allocate higher precision to `w_crit` than `w_mild`!
    plan = solve_knapsack_mixed_precision(items, target_bpw=4.0, allowed_types=("Q2_K", "IQ4_XS", "Q4_K", "Q8_0"))
    assert GGML_RANK_MAP[plan.assignments["w_crit"]] > GGML_RANK_MAP[plan.assignments["w_mild"]]
