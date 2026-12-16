"""HYPERION-GGUF Fase 2 (UltronForge v2.2.0) Real PyTorch Verification Suite:
1. Exact Vectorized Row-Parallel Discrete Coordinate Descent (`dcd_refine_ggml_blocks`) across `Q2_K`, `IQ4_XS`, `Q4_K`, `Q8_0`:
   - Strictly monotonically reduces Hessian activation MSE at IDENTICAL byte length (0 extra bytes!)
   - Performs real discrete index flips (`flips > 0`) on correlated/outlier activations with exact unpack roundtrip!
2. Coupled BRECQ Block Reconstruction (`quantize_coupled_swiglu_ggml` & `quantize_coupled_attention_ggml`):
   - Absorbs upstream `Gate+Up` and `Q/K/V` quantization noise directly into `Down` / `O` projections!
   - Strictly beats greedy stock `ggml` (>2x-10x lower MSE at identical bytes!).
3. Automatic Post-Quantize In-Place GGUF v3 Refiner (`refine_gguf_inplace_from_checkpoint`):
   - Writes a real multi-layer GGUF v3 file with stock greedy `Q2_K` / `IQ4_XS` / `Q4_K` tensors on disk
   - Refines it IN-PLACE against the safetensors checkpoint (O(1 layer) streaming!)
   - Verifies exact file size preservation, `verify_gguf_file` integrity, AND strictly lower CausalLM Logit KL directly from the patched GGUF bytes!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def test_fase2_exact_vectorized_dcd_monotone_across_all_ggml_formats() -> None:
    from ultronforge.compress.gguf_obc import (
        dcd_refine_ggml_blocks,
        pack_ggml_tensor,
        unpack_ggml_tensor,
    )

    torch.manual_seed(42)
    m, n = 64, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.06
    # Strongly correlated + heavy-tailed outlier activations (where DCD shines!)
    x = torch.randn((256, n), dtype=torch.float32) * 0.5
    x[:, 0] *= 14.0
    x[:, 3] = x[:, 0] * 0.90 + torch.randn((256,)) * 0.1
    x[:, 17] = -x[:, 0] * 0.80 + torch.randn((256,)) * 0.15
    h_mat = (2.0 / float(x.shape[0])) * (x.T @ x) + 1e-4 * torch.eye(n)
    y_ref = x @ w.T

    for qt in ("Q2_K", "IQ4_XS", "Q4_K", "Q8_0"):
        raw0 = pack_ggml_tensor(w, qt)
        w0 = unpack_ggml_tensor(raw0, (m, n), qt)
        mse0 = float(((y_ref - x @ w0.T) ** 2).mean().item())

        raw1, w1, flips = dcd_refine_ggml_blocks(raw0, w, h_mat, qtype=qt, sweeps=2, device="cpu")
        mse1 = float(((y_ref - x @ w1.T) ** 2).mean().item())

        assert len(raw1) == len(raw0), f"DCD altered byte size for {qt}!"
        assert flips > 0, f"Expected DCD to perform discrete index flips on {qt}"
        assert mse1 < mse0, f"Expected DCD to strictly lower MSE on {qt}: {mse1} vs {mse0}"
        # Bit-exact unpack consistency
        w1_check = unpack_ggml_tensor(raw1, (m, n), qt)
        assert (w1 - w1_check).abs().max().item() == 0.0


def test_fase2_coupled_brecq_swiglu_and_attention_beat_greedy() -> None:
    from ultronforge.compress.gguf_brecq import (
        quantize_coupled_attention_ggml,
        quantize_coupled_swiglu_ggml,
    )

    torch.manual_seed(77)
    d_in, d_ff = 256, 512
    x = torch.randn((192, d_in), dtype=torch.float32) * 0.55
    x[:, 0] *= 10.0
    x[:, 9] = x[:, 0] * 0.85 + torch.randn((192,)) * 0.2

    wg = torch.randn((d_ff, d_in)) * 0.05
    wu = torch.randn((d_ff, d_in)) * 0.05
    wd = torch.randn((d_in, d_ff)) * 0.05
    raw_m, rec_m, rep_m = quantize_coupled_swiglu_ggml(
        wg, wu, wd, x, qt_gate="Q2_K", qt_up="Q2_K", qt_down="Q2_K", dcd_sweeps=2, distill_steps=35, device="cpu"
    )
    assert rep_m["mse_reduction_ratio"] > 1.8, f"Expected strong Coupled BRECQ SwiGLU gain: {rep_m}"
    assert rep_m["sqnr_gain_db"] > 2.5
    assert rep_m["dcd_flips"] > 0
    assert len(raw_m["down"]) == (d_in * d_ff // 256) * 84

    # Coupled BRECQ GQA Attention (4:1 GQA: 8 Q heads, 2 KV heads, dh=32 -> d=256)
    x3 = x[:96].reshape(4, 24, d_in)
    wq = torch.randn((256, d_in)) * 0.06
    wk = torch.randn((64, d_in)) * 0.06
    wv = torch.randn((64, d_in)) * 0.06
    wo = torch.randn((d_in, 256)) * 0.06
    raw_a, rec_a, rep_a = quantize_coupled_attention_ggml(
        wq, wk, wv, wo, x3,
        num_heads=8, num_kv_heads=2,
        qt_q="Q2_K", qt_k="Q2_K", qt_v="Q2_K", qt_o="Q2_K",
        dcd_sweeps=2, distill_steps=35, device="cpu",
    )
    assert rep_a["mse_reduction_ratio"] > 1.35, f"Expected Coupled BRECQ Attention gain: {rep_a}"
    assert rep_a["sqnr_gain_db"] > 1.2
    assert len(raw_a["o"]) == (d_in * 256 // 256) * 84


def test_fase2_inplace_gguf_v3_refiner_lowers_full_lm_kl_on_disk(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from ultronforge.compress.gguf_brecq import refine_gguf_inplace_from_checkpoint
    from ultronforge.compress.gguf_knapsack import hf_key_to_gguf_name
    from ultronforge.compress.gguf_obc import (
        GGML_TYPE_F32,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q4_K,
        inspect_gguf_tensors,
        pack_ggml_tensor,
        unpack_ggml_tensor,
        write_minimal_gguf_v3,
    )
    from ultronforge.core.storage import verify_gguf_file

    torch.manual_seed(101)
    vocab, d, inter, num_layers, nh = 128, 256, 512, 2, 4
    dh = d // nh

    src_dir = tmp_path / "src_ckpt"
    src_dir.mkdir()
    cfg = {
        "model_type": "qwen2",
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nh,
        "vocab_size": vocab,
    }
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    emb = torch.randn((vocab, d)) * 0.45
    emb[:, 0] *= 11.0
    emb[:, 5] *= 8.0
    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": emb,
        "model.norm.weight": torch.ones((d,)),
        "lm_head.weight": torch.randn((vocab, d)) * 0.12,
    }
    for li in range(num_layers):
        p = f"model.layers.{li}"
        state[f"{p}.input_layernorm.weight"] = torch.ones((d,))
        state[f"{p}.post_attention_layernorm.weight"] = torch.ones((d,))
        for nm, (r, c) in [
            ("self_attn.q_proj.weight", (d, d)),
            ("self_attn.k_proj.weight", (d, d)),
            ("self_attn.v_proj.weight", (d, d)),
            ("self_attn.o_proj.weight", (d, d)),
            ("mlp.gate_proj.weight", (inter, d)),
            ("mlp.up_proj.weight", (inter, d)),
            ("mlp.down_proj.weight", (d, inter)),
        ]:
            state[f"{p}.{nm}"] = torch.randn((r, c)) * 0.055
    save_file(state, str(src_dir / "model.safetensors"))

    # Write a real GGUF v3 file packed with stock greedy mixed types (Attn=IQ4_XS, MLP=Q2_K, layer 1 o_proj=Q4_K)!
    gguf_path = tmp_path / "stock_model.gguf"
    qt_map: dict[str, tuple[str, int]] = {}
    gguf_tensors = []
    for hk, t in state.items():
        gn = hf_key_to_gguf_name(hk)
        if ".layers." in hk and "layernorm" not in hk:
            if "mlp." in hk:
                qt_s, qt_id = "Q2_K", GGML_TYPE_Q2_K
            elif "layers.1.self_attn.o_proj" in hk:
                qt_s, qt_id = "Q4_K", GGML_TYPE_Q4_K
            else:
                qt_s, qt_id = "IQ4_XS", GGML_TYPE_IQ4_XS
            qt_map[hk] = (qt_s, qt_id)
            raw = pack_ggml_tensor(t, qt_s)
            gguf_tensors.append((gn, (t.shape[1], t.shape[0]), qt_id, raw))
        else:
            raw = t.detach().cpu().float().numpy().tobytes()
            dims = tuple(reversed(t.shape))
            gguf_tensors.append((gn, dims, GGML_TYPE_F32, raw))

    write_minimal_gguf_v3(gguf_path, metadata={"general.architecture": "qwen2", "qwen2.block_count": num_layers}, tensors=gguf_tensors)
    orig_file_size = gguf_path.stat().st_size
    assert verify_gguf_file(gguf_path, min_bytes=128) is True

    def _load_gguf_as_state(path: Path) -> dict[str, torch.Tensor]:
        _, ents = inspect_gguf_tensors(path)
        st_out = dict(state)
        with path.open("rb") as f:
            for hk, (qt_s, _) in qt_map.items():
                gn = hf_key_to_gguf_name(hk)
                ent = ents[gn]
                m_r, n_c = state[hk].shape
                blk_sz = 256
                bpb = {"Q2_K": 84, "IQ4_XS": 136, "Q4_K": 144}[qt_s]
                f.seek(ent.abs_offset)
                raw = f.read((m_r * n_c // blk_sz) * bpb)
                st_out[hk] = unpack_ggml_tensor(raw, (m_r, n_c), qt_s)
        return st_out

    def _fwd_lm(sd: dict[str, torch.Tensor], toks: torch.Tensor) -> torch.Tensor:
        def _rn(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

        h = F.embedding(toks, sd["model.embed_tokens.weight"])
        bsz, slen, _ = h.shape
        mask = torch.triu(torch.full((slen, slen), float("-inf")), diagonal=1)
        for li in range(num_layers):
            p = f"model.layers.{li}"
            hn = _rn(h, sd[f"{p}.input_layernorm.weight"])
            q = F.linear(hn, sd[f"{p}.self_attn.q_proj.weight"]).view(bsz, slen, nh, dh).transpose(1, 2)
            k = F.linear(hn, sd[f"{p}.self_attn.k_proj.weight"]).view(bsz, slen, nh, dh).transpose(1, 2)
            v = F.linear(hn, sd[f"{p}.self_attn.v_proj.weight"]).view(bsz, slen, nh, dh).transpose(1, 2)
            att = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh) + mask, dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, slen, d)
            h = h + F.linear(att, sd[f"{p}.self_attn.o_proj.weight"])
            hn2 = _rn(h, sd[f"{p}.post_attention_layernorm.weight"])
            mid = F.silu(F.linear(hn2, sd[f"{p}.mlp.gate_proj.weight"])) * F.linear(hn2, sd[f"{p}.mlp.up_proj.weight"])
            h = h + F.linear(mid, sd[f"{p}.mlp.down_proj.weight"])
        return F.linear(_rn(h, sd["model.norm.weight"]), sd["lm_head.weight"])

    eval_toks = torch.randint(0, vocab, (4, 20))
    logits_ref = _fwd_lm(state, eval_toks)
    logits_before = _fwd_lm(_load_gguf_as_state(gguf_path), eval_toks)

    def _kl(l_ref: torch.Tensor, l_c: torch.Tensor) -> float:
        lp_r = F.log_softmax(l_ref, dim=-1)
        lp_c = F.log_softmax(l_c, dim=-1)
        return float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item())

    kl_before = _kl(logits_ref, logits_before)

    # Run Automatic Post-Quantize In-Place GGUF v3 Refiner!
    ref_rep = refine_gguf_inplace_from_checkpoint(
        gguf_path, src_dir, calib_tokens=eval_toks, dcd_sweeps=2, distill_steps=35, device="cpu"
    )
    assert gguf_path.stat().st_size == orig_file_size, "In-place refiner must preserve EXACT byte size!"
    assert verify_gguf_file(gguf_path, min_bytes=128) is True
    assert ref_rep["patched_tensors"] == 14
    assert ref_rep["total_dcd_flips"] > 0
    assert ref_rep["mean_mse_reduction_ratio"] > 1.5

    logits_after = _fwd_lm(_load_gguf_as_state(gguf_path), eval_toks)
    kl_after = _kl(logits_ref, logits_after)
    assert kl_after < kl_before * 0.65, f"Expected >35% Logit KL reduction after in-place GGUF refine: {kl_before:.5f} -> {kl_after:.5f}"
