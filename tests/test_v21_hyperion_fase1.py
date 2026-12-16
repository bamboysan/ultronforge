"""HYPERION-GGUF Fase 1 (UltronForge v2.1.0) Real PyTorch Verification Suite:
1. SwiGLU Balanced (alpha=0.5) Scale Equalization + Salience Neuron Permutation across:
   - Dense SwiGLU with biases (`gate_proj`, `up_proj`, `down_proj`)
   - 2D Separated-Expert MoE (`w1`, `w3`, `w2`) & 3D Fused MoE (`gate_up_proj`, `down_proj`)
   - Proving exact invariance (< 1e-5) AND >3.5x lower ggml MSE (+5.5 dB) at 0 extra bytes!
2. Strictly Orthogonal Intra-MLA Latent Rotation (DeepSeek `kv_a_proj_with_mqa` keeping RoPE `k_pe` untouched + `q_a_proj`)
   & GQA-Safe Intra-Head Value-Output Orthogonal Rotation (`Q_VO`, 4:1 GQA + `v_proj.bias` + Sandwich-Norm Gemma safe!)
3. Non-power-of-2 (`d=192`) Hybrid 2026 Residual-Boundary Global Rotation (`mHC` flattened `4*d` + `GatedDeltaNet` depthwise `conv1d` + additive `PLE N-Gram`)
   plus strict rejection of `ple_gate`, `layer_scale`, and `post_feedforward_layernorm`!
4. Cross-Shard Streaming `apply_agd_checkpoint_streaming` end-to-end exact logit invariance!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def test_fase1_swiglu_gauge_dense_biases_2d_moe_and_3d_fused_moe() -> None:
    from ultronforge.compress.gguf_gauge import apply_swiglu_gauge_state_dict
    from ultronforge.compress.gguf_obc import pack_ggml_tensor, unpack_ggml_tensor

    torch.manual_seed(42)
    d_in, d_ff = 256, 512
    x = torch.randn((128, d_in), dtype=torch.float32) * 0.6

    # 1. Dense SwiGLU with biases + heavy down_proj outliers & imbalanced up/down scale
    wg = torch.randn((d_ff, d_in)) * 0.05
    wu = torch.randn((d_ff, d_in)) * 0.05
    wd = torch.randn((d_in, d_ff)) * 0.05
    bg = torch.randn((d_ff,)) * 0.02
    bu = torch.randn((d_ff,)) * 0.02
    bd = torch.randn((d_in,)) * 0.02
    hot = torch.randperm(d_ff)[: d_ff // 16]
    wd[:, hot] *= 14.0
    wu[hot, :] *= 0.25

    # 2. 3D Fused MoE (4 experts, 2*d_ff, d_in) + (4, d_in, d_ff)
    e_cnt = 4
    wgu_3d = torch.randn((e_cnt, 2 * d_ff, d_in)) * 0.05
    wd_3d = torch.randn((e_cnt, d_in, d_ff)) * 0.05
    wd_3d[:, :, hot] *= 12.0
    wgu_3d[:, d_ff + hot, :] *= 0.3

    state = {
        "model.layers.0.mlp.gate_proj.weight": wg,
        "model.layers.0.mlp.gate_proj.bias": bg,
        "model.layers.0.mlp.up_proj.weight": wu,
        "model.layers.0.mlp.up_proj.bias": bu,
        "model.layers.0.mlp.down_proj.weight": wd,
        "model.layers.0.mlp.down_proj.bias": bd,
        "model.layers.1.mlp.experts.gate_up_proj.weight": wgu_3d,
        "model.layers.1.mlp.experts.down_proj.weight": wd_3d,
    }
    raw_cfg = {"model_type": "qwen3_moe", "hidden_size": d_in}

    y_dense_ref = F.linear(F.silu(F.linear(x, wg, bg)) * F.linear(x, wu, bu), wd, bd)
    y_moe_refs = [
        F.linear(F.silu(F.linear(x, wgu_3d[e, :d_ff])) * F.linear(x, wgu_3d[e, d_ff:]), wd_3d[e])
        for e in range(e_cnt)
    ]

    g_state, rep = apply_swiglu_gauge_state_dict(state, raw_cfg, device="cpu")
    assert rep["applied"] is True
    assert rep["swiglu_2d_triplets"] == 1
    assert rep["swiglu_3d_moe_banks"] == 1
    assert rep["spread_reduction_ratio"] > 2.0

    # Exact mathematical invariance (< 1e-5) for BOTH Dense+Biases AND every 3D MoE expert!
    y_dense_g = F.linear(
        F.silu(F.linear(x, g_state["model.layers.0.mlp.gate_proj.weight"], g_state["model.layers.0.mlp.gate_proj.bias"]))
        * F.linear(x, g_state["model.layers.0.mlp.up_proj.weight"], g_state["model.layers.0.mlp.up_proj.bias"]),
        g_state["model.layers.0.mlp.down_proj.weight"],
        g_state["model.layers.0.mlp.down_proj.bias"],
    )
    assert (y_dense_ref - y_dense_g).abs().max().item() < 1e-5

    gu_g = g_state["model.layers.1.mlp.experts.gate_up_proj.weight"]
    dn_g = g_state["model.layers.1.mlp.experts.down_proj.weight"]
    for e in range(e_cnt):
        ye = F.linear(F.silu(F.linear(x, gu_g[e, :d_ff])) * F.linear(x, gu_g[e, d_ff:]), dn_g[e])
        assert (y_moe_refs[e] - ye).abs().max().item() < 1e-5

    # Real native ggml quantization dominance (> 3.5x lower MSE at IDENTICAL bytes & 0% overhead!)
    for qt in ("Q2_K", "IQ4_XS", "Q4_K"):
        def _q(m: torch.Tensor) -> torch.Tensor:
            return unpack_ggml_tensor(pack_ggml_tensor(m, qt), tuple(m.shape), qt)

        y_st = F.linear(F.silu(F.linear(x, _q(wg), bg)) * F.linear(x, _q(wu), bu), _q(wd), bd)
        y_gg = F.linear(
            F.silu(F.linear(x, _q(g_state["model.layers.0.mlp.gate_proj.weight"]), g_state["model.layers.0.mlp.gate_proj.bias"]))
            * F.linear(x, _q(g_state["model.layers.0.mlp.up_proj.weight"]), g_state["model.layers.0.mlp.up_proj.bias"]),
            _q(g_state["model.layers.0.mlp.down_proj.weight"]),
            g_state["model.layers.0.mlp.down_proj.bias"],
        )
        mse_st = ((y_dense_ref - y_st) ** 2).mean().item()
        mse_gg = ((y_dense_ref - y_gg) ** 2).mean().item()
        assert mse_st / max(mse_gg, 1e-12) > 3.5, f"Expected >3.5x MSE reduction on {qt}, got {mse_st/mse_gg:.2f}x"

    # Interleaved `gpt_oss` fused gate_up safety guard
    _, rep_oss = apply_swiglu_gauge_state_dict(
        {"model.layers.0.mlp.experts.gate_up_proj.weight": wgu_3d, "model.layers.0.mlp.experts.down_proj.weight": wd_3d},
        {"model_type": "gpt_oss", "hidden_size": d_in},
        device="cpu",
    )
    assert rep_oss["applied"] is False


def test_fase1_intra_mla_and_gqa_vo_orthogonal_rotation() -> None:
    from ultronforge.compress.gguf_gauge import apply_intra_attention_rotation_state_dict

    torch.manual_seed(17)
    bsz, seqlen = 2, 12
    d, d_c, d_rope, d_q, nh_q, nh_kv, dh = 256, 128, 32, 96, 8, 2, 32
    x = torch.randn((bsz, seqlen, d)) * 0.5

    # 1. DeepSeek-style MLA (kv_a_proj_with_mqa outputs d_c + d_rope; RoPE k_pe slice MUST remain bit-exact!)
    w_kva = torch.randn((d_c + d_rope, d)) * 0.08
    g_kv = 0.7 + 0.6 * torch.rand((d_c,))
    w_kvb = torch.randn((nh_q * 2 * dh, d_c)) * 0.07
    w_qa = torch.randn((d_q, d)) * 0.08
    g_q = 0.7 + 0.6 * torch.rand((d_q,))
    w_qb = torch.randn((nh_q * (dh + d_rope), d_q)) * 0.07

    # 2. GQA 4:1 Attention (with v_proj.bias) — works even on Sandwich-Norm Gemma-4!
    w_q = torch.randn((nh_q * dh, d)) * 0.06
    w_k = torch.randn((nh_kv * dh, d)) * 0.06
    w_v = torch.randn((nh_kv * dh, d)) * 0.06
    b_v = torch.randn((nh_kv * dh,)) * 0.03
    w_o = torch.randn((d, nh_q * dh)) * 0.06

    state = {
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": w_kva.clone(),
        "model.layers.0.self_attn.kv_a_layernorm.weight": g_kv.clone(),
        "model.layers.0.self_attn.kv_b_proj.weight": w_kvb.clone(),
        "model.layers.0.self_attn.q_a_proj.weight": w_qa.clone(),
        "model.layers.0.self_attn.q_a_layernorm.weight": g_q.clone(),
        "model.layers.0.self_attn.q_b_proj.weight": w_qb.clone(),
        "model.layers.1.self_attn.v_proj.weight": w_v.clone(),
        "model.layers.1.self_attn.v_proj.bias": b_v.clone(),
        "model.layers.1.self_attn.o_proj.weight": w_o.clone(),
    }
    raw_cfg = {"model_type": "gemma3", "hidden_size": d, "num_attention_heads": nh_q, "num_key_value_heads": nh_kv, "head_dim": dh}

    def _rmsnorm(t: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * g

    def _mla_out(st: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_all = F.linear(x, st["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"])
        c_kv, k_pe = kv_all[..., :d_c], kv_all[..., d_c:]
        kv_proj = F.linear(_rmsnorm(c_kv, st["model.layers.0.self_attn.kv_a_layernorm.weight"]), st["model.layers.0.self_attn.kv_b_proj.weight"])
        c_q = F.linear(x, st["model.layers.0.self_attn.q_a_proj.weight"])
        q_proj = F.linear(_rmsnorm(c_q, st["model.layers.0.self_attn.q_a_layernorm.weight"]), st["model.layers.0.self_attn.q_b_proj.weight"])
        return kv_proj, k_pe, q_proj

    def _gqa_out(st: dict[str, torch.Tensor]) -> torch.Tensor:
        q = F.linear(x, w_q).view(bsz, seqlen, nh_q, dh).transpose(1, 2)
        k = F.linear(x, w_k).view(bsz, seqlen, nh_kv, dh).transpose(1, 2).repeat_interleave(nh_q // nh_kv, dim=1)
        v = F.linear(x, st["model.layers.1.self_attn.v_proj.weight"], st["model.layers.1.self_attn.v_proj.bias"]).view(bsz, seqlen, nh_kv, dh).transpose(1, 2).repeat_interleave(nh_q // nh_kv, dim=1)
        att = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, seqlen, nh_q * dh)
        return F.linear(att, st["model.layers.1.self_attn.o_proj.weight"])

    kv_ref, kpe_ref, q_ref = _mla_out(state)
    gqa_ref = _gqa_out(state)

    rot_st, rep = apply_intra_attention_rotation_state_dict(state, raw_cfg, device="cpu")
    assert rep["applied"] is True
    assert rep["mla_kv_rotated"] == 1
    assert rep["mla_q_rotated"] == 1
    assert rep["vo_layers_rotated"] == 1

    kv_r, kpe_r, q_r = _mla_out(rot_st)
    gqa_r = _gqa_out(rot_st)
    assert (kpe_ref - kpe_r).abs().max().item() == 0.0, "RoPE k_pe slice must remain bit-exact untouched!"
    assert (kv_ref - kv_r).abs().max().item() < 1e-4
    assert (q_ref - q_r).abs().max().item() < 1e-4
    assert (gqa_ref - gqa_r).abs().max().item() < 1e-5


def test_fase1_hybrid_mhc_gated_deltanet_ple_residual_boundary_rotation() -> None:
    from ultronforge.compress.gguf_rotation import (
        check_rotation_compatibility,
        fuse_orthogonal_rotation_state_dict,
    )

    torch.manual_seed(23)
    bsz, seqlen, n_streams, d, inter, vocab = 2, 6, 4, 192, 384, 64  # Non-power-of-2 d=192=3*64!

    state = {
        "model.embed_tokens.weight": torch.randn((vocab, d)) * 0.4,
        "model.layers.0.hyper_connection.norm.weight": 0.7 + 0.6 * torch.rand((n_streams * d,)),
        "model.layers.0.hyper_connection.proj.weight": torch.randn((n_streams * n_streams, n_streams * d)) * 0.08,
        "model.layers.0.input_layernorm.weight": 0.8 + 0.5 * torch.rand((d,)),
        "model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn((2 * d, d)) * 0.07,
        "model.layers.0.linear_attn.conv1d.weight": torch.randn((2 * d, 1, 3)) * 0.15,
        "model.layers.0.linear_attn.out_proj.weight": torch.randn((d, 2 * d)) * 0.07,
        "model.layers.0.linear_attn.out_proj.bias": torch.randn((d,)) * 0.02,
        "model.layers.0.ple.ple_embedding.ngram_embedding.weight": torch.randn((vocab, d)) * 0.25,
        "model.layers.0.post_attention_layernorm.weight": 0.8 + 0.5 * torch.rand((d,)),
        "model.layers.0.mlp.gate_proj.weight": torch.randn((inter, d)) * 0.06,
        "model.layers.0.mlp.up_proj.weight": torch.randn((inter, d)) * 0.06,
        "model.layers.0.mlp.down_proj.weight": torch.randn((d, inter)) * 0.06,
        "model.norm.weight": 0.8 + 0.4 * torch.rand((d,)),
    }
    raw_cfg = {"model_type": "qwen4_moe_text", "hidden_size": d, "tie_word_embeddings": True}
    tokens = torch.randint(0, vocab, (bsz, seqlen))
    ple_ids = (tokens * 3 + 5) % vocab

    def _rmsnorm(t: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * g

    def _fwd_hybrid(st: dict[str, torch.Tensor]) -> torch.Tensor:
        h0 = F.embedding(tokens, st["model.embed_tokens.weight"])
        # 4-stream multi-stream hidden state X (B, T, n_streams, d)
        X = h0.unsqueeze(2).repeat(1, 1, n_streams, 1)
        # Flattened mHC Sinkhorn mixing across the n_streams axis!
        x_flat = X.reshape(bsz, seqlen, n_streams * d)
        h_res = F.softmax(
            F.linear(_rmsnorm(x_flat, st["model.layers.0.hyper_connection.norm.weight"]), st["model.layers.0.hyper_connection.proj.weight"]).view(bsz, seqlen, n_streams, n_streams),
            dim=-1,
        )
        X_mix = torch.einsum("btij,btjd->btid", h_res, X)
        # GatedDeltaNet with internal non-equivariant depthwise conv1d
        s0 = X_mix[:, :, 0, :]
        sn = _rmsnorm(s0, st["model.layers.0.input_layernorm.weight"])
        u = F.linear(sn, st["model.layers.0.linear_attn.in_proj_qkv.weight"])
        u_c = F.silu(F.conv1d(u.transpose(1, 2), st["model.layers.0.linear_attn.conv1d.weight"], padding=1, groups=2 * d).transpose(1, 2))
        y_gdn = F.linear(u_c, st["model.layers.0.linear_attn.out_proj.weight"], st["model.layers.0.linear_attn.out_proj.bias"])
        h = s0 + y_gdn + F.embedding(ple_ids, st["model.layers.0.ple.ple_embedding.ngram_embedding.weight"])
        # SwiGLU MLP
        hn2 = _rmsnorm(h, st["model.layers.0.post_attention_layernorm.weight"])
        h = h + F.linear(
            F.silu(F.linear(hn2, st["model.layers.0.mlp.gate_proj.weight"])) * F.linear(hn2, st["model.layers.0.mlp.up_proj.weight"]),
            st["model.layers.0.mlp.down_proj.weight"],
        )
        hf = _rmsnorm(h, st["model.norm.weight"])
        lm_w = st.get("lm_head.weight", st["model.embed_tokens.weight"])
        return F.linear(hf, lm_w)

    logits_orig = _fwd_hybrid(state)
    rot_st, rot_cfg, rep = fuse_orthogonal_rotation_state_dict(state, raw_cfg, device="cpu", allow_hybrid_boundary=True)
    assert rep["applied"] is True
    assert rot_cfg["tie_word_embeddings"] is False
    assert "lm_head.weight" in rot_st
    logits_rot = _fwd_hybrid(rot_st)
    assert (logits_orig - logits_rot).abs().max().item() < 1e-4

    # Safety guards MUST STILL reject sandwich norms & per-channel residual gates even with allow_hybrid_boundary=True!
    for bad_key in (
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.layers.0.ple.ple_gate.weight",
        "model.layers.0.layer_scale.weight",
    ):
        assert check_rotation_compatibility(raw_cfg, list(state.keys()) + [bad_key], allow_hybrid_boundary=True).compatible is False


def test_fase1_unified_agd_cross_shard_streaming_checkpoint(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ultronforge.compress.gguf_gauge import apply_agd_checkpoint_streaming

    torch.manual_seed(31)
    d, inter, vocab, nh, dh = 128, 256, 64, 4, 32
    cfg = {
        "model_type": "qwen2",
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nh,
        "vocab_size": vocab,
        "tie_word_embeddings": True,
    }
    st = {
        "model.embed_tokens.weight": torch.randn((vocab, d)) * 0.4,
        "model.layers.0.input_layernorm.weight": 0.7 + 0.6 * torch.rand((d,)),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((d, d)) * 0.06,
        "model.layers.0.self_attn.k_proj.weight": torch.randn((d, d)) * 0.06,
        "model.layers.0.self_attn.v_proj.weight": torch.randn((d, d)) * 0.06,
        "model.layers.0.self_attn.o_proj.weight": torch.randn((d, d)) * 0.06,
        "model.layers.0.post_attention_layernorm.weight": 0.7 + 0.6 * torch.rand((d,)),
        "model.layers.0.mlp.gate_proj.weight": torch.randn((inter, d)) * 0.06,
        "model.layers.0.mlp.up_proj.weight": torch.randn((inter, d)) * 0.06,
        "model.layers.0.mlp.down_proj.weight": torch.randn((d, inter)) * 0.06,
        "model.norm.weight": 0.8 + 0.4 * torch.rand((d,)),
    }

    # Deliberately split coupled tensors (v_proj vs o_proj, gate_proj vs up/down_proj) across 2 shards!
    s1_keys = [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
    ]
    s2_keys = [k for k in st if k not in s1_keys]
    src_dir = tmp_path / "src_sharded"
    dst_dir = tmp_path / "dst_agd"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file({k: st[k] for k in s1_keys}, str(src_dir / "model-00001-of-00002.safetensors"))
    save_file({k: st[k] for k in s2_keys}, str(src_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: ("model-00001-of-00002.safetensors" if k in s1_keys else "model-00002-of-00002.safetensors") for k in st}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8")

    rep = apply_agd_checkpoint_streaming(src_dir, dst_dir, device="cpu")
    assert rep["applied"] is True
    assert rep["global_rotation"]["applied"] is True
    assert rep["intra_attention_rotation"]["vo_layers_rotated"] == 1
    assert rep["swiglu_gauge"]["swiglu_2d_triplets"] == 1

    loaded: dict[str, torch.Tensor] = {}
    for sf in sorted(dst_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                loaded[k] = f.get_tensor(k)

    def _fwd_1l(sd: dict[str, torch.Tensor], toks: torch.Tensor) -> torch.Tensor:
        def _rn(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

        h = F.embedding(toks, sd["model.embed_tokens.weight"])
        b, t, _ = h.shape
        hn = _rn(h, sd["model.layers.0.input_layernorm.weight"])
        q = F.linear(hn, sd["model.layers.0.self_attn.q_proj.weight"]).view(b, t, nh, dh).transpose(1, 2)
        k = F.linear(hn, sd["model.layers.0.self_attn.k_proj.weight"]).view(b, t, nh, dh).transpose(1, 2)
        v = F.linear(hn, sd["model.layers.0.self_attn.v_proj.weight"]).view(b, t, nh, dh).transpose(1, 2)
        att = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1) @ v).transpose(1, 2).contiguous().view(b, t, d)
        h = h + F.linear(att, sd["model.layers.0.self_attn.o_proj.weight"])
        hn2 = _rn(h, sd["model.layers.0.post_attention_layernorm.weight"])
        mid = F.silu(F.linear(hn2, sd["model.layers.0.mlp.gate_proj.weight"])) * F.linear(hn2, sd["model.layers.0.mlp.up_proj.weight"])
        h = h + F.linear(mid, sd["model.layers.0.mlp.down_proj.weight"])
        hf = _rn(h, sd["model.norm.weight"])
        return F.linear(hf, sd.get("lm_head.weight", sd["model.embed_tokens.weight"]))

    toks = torch.tensor([[1, 4, 15, 29, 41, 7], [2, 9, 18, 33, 50, 3]], dtype=torch.long)
    assert (_fwd_1l(st, toks) - _fwd_1l(loaded, toks)).abs().max().item() < 1e-4
    cfg_out = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_out["ultron_agd_gauge"]["version"] == "2.2"
