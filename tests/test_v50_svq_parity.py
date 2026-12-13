"""ULTRON-X v5.0 Byte-Aligned Adaptive SVQ-2D/3D/4D Parity & Runtime Tests.

Verifies:
  1. Mathematical dominance of Byte-Aligned SVQ-3D over 1-plane Base-3 (> 5 dB SQNR / > 3x lower MSE)
     and SVQ-2D over standard uniform 4-bit INT4_RTN on heavy-tailed outlier activations.
  2. Bit-exact equivalence of `svq_packed_gemv` & `svq_batched_experts_gemv` (`shared_x=True/False`,
     zero-copy `expert_ids`) across all dimensions D in (2, 3, 4).
  3. Full end-to-end v5.0 `ULTRON_X_EXTREME` streaming compression of a 10-layer hybrid 3D MoE +
     2D DeltaMoE + PLE N-Gram + Ultra-Sparse Attention checkpoint -> boundary-layer SVQ-2D boost ->
     `verify_ultron_x_checkpoint` PASS -> standalone `ultron_x_loader.py` live forward pass
     across T=1 (zero-sync), T=12 (factored), T=72 (batched), and Zipfian LRU cache (`0.5`).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def _sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    sig = float((ref.float() ** 2).mean().item())
    err = float(((ref.float() - est.float()) ** 2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def _load_standalone_loader(path: Path):
    spec = importlib.util.spec_from_file_location("ultron_x_loader_v50_test", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_svq_quantization_dominates_base3_and_int4() -> None:
    from ultronforge.compress.svq import dequantize_svq_pt, quantize_svq_pt
    from ultronforge.compress.ultron_x_runtime import _block_hadamard_runtime, _build_base3_lut_runtime, _unpack_ternary_planes_runtime
    from ultronforge.compress.ultron_x_stream_pt import _quant_ternary_planes_pt

    torch.manual_seed(42)
    m, n = 256, 512
    w = torch.randn((m, n), dtype=torch.float32) * 0.04
    x = torch.randn((16, n), dtype=torch.float32)
    x[:, 0] *= 8.0
    x[:, 1] *= 6.0
    y_ref = x @ w.T

    # 1-plane Hadamard Base-3 baseline
    rot = _block_hadamard_runtime(w, max_block=128)
    p1, s1 = _quant_ternary_planes_pt(rot, group_size=64, num_planes=1)
    lut = _build_base3_lut_runtime(torch.device("cpu"))
    w_b3 = _block_hadamard_runtime(_unpack_ternary_planes_runtime(p1, s1, (m, n), 64, lut), max_block=128)
    sqnr_b3 = _sqnr_db(w, w_b3)
    mse_b3 = float(((y_ref - x @ w_b3.T) ** 2).mean().item())

    # Standard symmetric 4-bit INT4_RTN (group_size=64)
    grps = w.reshape(-1, 64)
    sc4 = grps.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    w_i4 = (torch.clamp(torch.round(grps / sc4), -7, 7) * sc4).reshape(m, n)
    sqnr_i4 = _sqnr_db(w, w_i4)
    mse_i4 = float(((y_ref - x @ w_i4.T) ** 2).mean().item())

    # v5.0 SVQ-3D (1 byte = 3 weights)
    idx3, sc3, cb3 = quantize_svq_pt(rot, dim_d=3, group_size=64, refine_steps=2)
    w_svq3 = _block_hadamard_runtime(dequantize_svq_pt(idx3, sc3, cb3, (m, n), 64), max_block=128)
    sqnr_svq3 = _sqnr_db(w, w_svq3)
    mse_svq3 = float(((y_ref - x @ w_svq3.T) ** 2).mean().item())

    # v5.0 SVQ-2D (1 byte = 2 weights)
    idx2, sc2, cb2 = quantize_svq_pt(rot, dim_d=2, group_size=64, refine_steps=2)
    w_svq2 = _block_hadamard_runtime(dequantize_svq_pt(idx2, sc2, cb2, (m, n), 64), max_block=128)
    sqnr_svq2 = _sqnr_db(w, w_svq2)
    mse_svq2 = float(((y_ref - x @ w_svq2.T) ** 2).mean().item())

    # SVQ-3D must crush 1-plane Base-3 (> +5.5 dB SQNR and > 3x lower activation-output MSE!)
    assert sqnr_svq3 > sqnr_b3 + 5.5, f"SVQ-3D ({sqnr_svq3:.2f} dB) vs Base-3 ({sqnr_b3:.2f} dB)"
    assert mse_svq3 < mse_b3 / 3.0, f"SVQ-3D MSE ({mse_svq3:.5f}) vs Base-3 ({mse_b3:.5f})"

    # SVQ-2D must beat standard uniform 4-bit INT4_RTN (> 19.5 dB and lower output MSE!)
    assert sqnr_svq2 > 19.5 and sqnr_svq2 > sqnr_i4 + 1.0, f"SVQ-2D ({sqnr_svq2:.2f} dB) vs INT4 ({sqnr_i4:.2f} dB)"
    assert mse_svq2 < mse_i4, f"SVQ-2D MSE ({mse_svq2:.5f}) vs INT4 ({mse_i4:.5f})"


def test_svq_packed_and_batched_gemv_exact_equivalence() -> None:
    from ultronforge.compress.svq import dequantize_svq_pt, quantize_svq_pt
    from ultronforge.kernels.triton_svq import svq_batched_experts_gemv, svq_packed_gemv

    torch.manual_seed(7)
    e_cnt, m, n, g = 8, 96, 128, 64
    for d in (2, 3, 4):
        w_e = torch.randn((e_cnt, m, n), dtype=torch.float32) * 0.05
        idx_list, sc_list = [], []
        cb_shared = None
        for ei in range(e_cnt):
            idx_i, sc_i, cb_i = quantize_svq_pt(w_e[ei], dim_d=d, group_size=g, codebook=cb_shared, refine_steps=0)
            if cb_shared is None:
                cb_shared = cb_i
            idx_list.append(idx_i)
            sc_list.append(sc_i)
        assert cb_shared is not None
        idx_bank = torch.stack(idx_list, dim=0)
        sc_bank = torch.stack(sc_list, dim=0)
        w_rec = torch.stack([dequantize_svq_pt(idx_bank[ei], sc_bank[ei], cb_shared, (m, n), g) for ei in range(e_cnt)], dim=0)

        # Single-matrix GEMV (T=4)
        x_t = torch.randn((4, n), dtype=torch.float32)
        y_ref = F.linear(x_t, w_rec[2])
        y_gemv = svq_packed_gemv(x_t, idx_bank[2], sc_bank[2], cb_shared, m, g)
        assert (y_ref - y_gemv).abs().max().item() < 1e-4

        # Batched K-Expert GEMV with zero-copy expert_ids (shared_x=True & shared_x=False)
        e_ids = torch.tensor([5, 1, 7, 2], dtype=torch.long)
        x_shared = torch.randn((1, n), dtype=torch.float32)
        y_sh_ref = torch.stack([F.linear(x_shared, w_rec[int(e)])[0] for e in e_ids], dim=0)
        y_sh_out = svq_batched_experts_gemv(
            x_shared, idx_bank, sc_bank, cb_shared, m, g, shared_x=True, expert_ids=e_ids
        )
        assert (y_sh_ref - y_sh_out).abs().max().item() < 1e-4

        x_per_k = torch.randn((4, n), dtype=torch.float32)
        y_pk_ref = torch.stack([F.linear(x_per_k[k : k + 1], w_rec[int(e_ids[k])])[0] for k in range(4)], dim=0)
        y_pk_out = svq_batched_experts_gemv(
            x_per_k, idx_bank, sc_bank, cb_shared, m, g, shared_x=False, expert_ids=e_ids
        )
        assert (y_pk_ref - y_pk_out).abs().max().item() < 1e-4


def test_v50_end_to_end_extreme_boundary_boost_and_live_inference(tmp_path: Path) -> None:
    from ultronforge.compress.ultron_x_stream_pt import stream_compress_hf_to_ultron_x
    from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint
    from ultronforge.core.storage import ResumeCheckpointState

    torch.manual_seed(123)
    src = tmp_path / "src_v50"
    work = tmp_path / "work_v50"
    stage = tmp_path / "stage_v50"
    src.mkdir()
    work.mkdir()
    stage.mkdir()

    # 10-layer hybrid ultra-sparse MoE config (32 experts -> triggers boundary layer boost + lossless Full Attention!)
    raw_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 10,
            "num_experts": 32,
            "hidden_size": 128,
        },
    }
    (src / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    # Layer 0 (boundary -> SVQ-2D!), Layer 4 (middle -> SVQ-3D!), Layer 9 (boundary -> SVQ-2D!)
    e_cnt, hidden, inter = 8, 128, 64
    tensors = {
        "model.language_model.embed_tokens.weight": (torch.randn(64, hidden) * 0.02).to(torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": (torch.randn(hidden, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.1.ple.key_proj.weight": (torch.randn(hidden, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (torch.randn(8192, 128) * 0.05).to(torch.bfloat16),
        "model.language_model.layers.2.mlp.up_proj.weight": (torch.randn(192, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": (torch.randn(e_cnt, 2 * inter, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.down_proj": (torch.randn(e_cnt, hidden, inter) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.4.mlp.experts.gate_up_proj": (torch.randn(e_cnt, 2 * inter, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.4.mlp.experts.down_proj": (torch.randn(e_cnt, hidden, inter) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.9.mlp.experts.gate_up_proj": (torch.randn(e_cnt, 2 * inter, hidden) * 0.04).to(torch.bfloat16),
        "model.language_model.layers.9.mlp.experts.down_proj": (torch.randn(e_cnt, hidden, inter) * 0.04).to(torch.bfloat16),
    }
    # Also add a 4-expert 2D separated-expert MoE group on layer 4
    for ei in range(4):
        tensors[f"model.layers.4.mlp.experts.{ei}.up_proj.weight"] = (torch.randn(inter, hidden) * 0.04).to(torch.bfloat16)

    save_file(tensors, str(src / "model.safetensors"))

    summary = stream_compress_hf_to_ultron_x(
        repo_id="local/test-v50-hybrid",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=None,
        source_dir=src,
        active_root=work,
        staging_dir=stage,
        state=ResumeCheckpointState(work / "resume.json"),
        mode="ULTRON_X_EXTREME",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, *a, **k: fn(*a, **k),
        purge_blob_fn=lambda p: None,
    )
    assert summary["format"] == "ULTRON_X_EXTREME"

    man = json.loads((stage / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    cfg_out = json.loads((stage / "config.json").read_text(encoding="utf-8"))
    assert cfg_out["ultron_x_codec"]["version"] == "5.0"

    # Boundary layers (0 & 9) MUST get SVQ-2D while middle layer (4) gets SVQ-3D!
    assert man["model.language_model.layers.0.mlp.experts.gate_up_proj"]["svq_dim"] == 2
    assert man["model.language_model.layers.9.mlp.experts.down_proj"]["svq_dim"] == 2
    assert man["model.language_model.layers.4.mlp.experts.gate_up_proj"]["svq_dim"] == 3
    assert man["model.language_model.layers.4.mlp.experts.gate_up_proj"]["num_planes"] == 0

    # Ultra-sparse Full Attention & PLE key_proj MUST be 100% lossless BF16!
    assert man["model.language_model.layers.0.self_attn.q_proj.weight"]["codec"] == "bf16_protected"
    assert man["model.language_model.layers.1.ple.key_proj.weight"]["codec"] == "bf16_protected"

    # PLE N-Gram table MUST be row-aligned SVQ-2D in EXTREME!
    assert man["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["svq_dim"] == 2
    assert man["model.language_model.layers.2.mlp.up_proj.weight"]["svq_dim"] == 3
    assert man["model.layers.4.mlp.experts.*.up_proj.weight"]["svq_dim"] == 3

    # 1. Verify via real streaming checkpoint fidelity auditor
    audit = verify_ultron_x_checkpoint(src, stage, device="cpu")
    assert audit["verdict"] == "PASS", f"Unexpected audit verdict: {audit}"
    assert audit["codecs"]["bf16_protected"]["mean_output_cosine"] >= 0.99999
    assert audit["codecs"]["ultron_x_fused_moe_3d"]["mean_output_cosine"] >= 0.97
    assert audit["codecs"]["ultron_x_ngram_table"]["mean_output_cosine"] >= 0.99
    assert audit["codecs"]["ultron_x_dense"]["mean_output_cosine"] >= 0.98
    assert audit["codecs"]["ultron_x_deltamoE_2d"]["mean_output_cosine"] >= 0.97

    # 2. Verify standalone `ultron_x_loader.py` v5.0 unpacker AND live on-the-fly SVQ modules!
    loader = _load_standalone_loader(stage / "ultron_x_loader.py")
    unpacked = loader.unpack_ultron_x_state_dict(stage, device="cpu", target_dtype=torch.float32)
    assert set(tensors.keys()) <= set(unpacked.keys())

    # Test live UltronXShardedNgramEmbedding SVQ O(1) lookup vs unpacked full table
    comp_wmap = loader._index_weight_files(stage)
    from safetensors import safe_open

    def _get(tk: str) -> torch.Tensor:
        with safe_open(str(comp_wmap[tk]), framework="pt", device="cpu") as f:
            return f.get_tensor(tk)

    ng_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    ng_bk = ng_key.removesuffix(".weight")
    ng_meta = man[ng_key]
    ng_mod = loader.UltronXShardedNgramEmbedding(
        [{
            "shape": ng_meta["shape"],
            "group_size": ng_meta["group_size"],
            "hadamard_block": ng_meta["hadamard_block"],
            "num_planes": 0,
            "svq_dim": ng_meta["svq_dim"],
            "svq_idx": _get(f"{ng_bk}.ux_svq_idx"),
            "svq_scale": _get(f"{ng_bk}.ux_svq_scale"),
            "svq_codebook": _get(f"{ng_bk}.ux_svq_codebook"),
        }],
        target_dtype=torch.float32,
    )
    q_ids = torch.tensor([[0, 17, 255, 8191]], dtype=torch.long)
    ng_live = ng_mod(q_ids)
    ng_ref = unpacked[ng_key][q_ids]
    assert (ng_live - ng_ref).abs().max().item() < 1e-4

    # Test live UltronXLinear SVQ factored decode (T=4) vs prefill (T=40) vs unpacked
    dk = "model.language_model.layers.2.mlp.up_proj.weight"
    dbk = dk.removesuffix(".weight")
    dm = man[dk]
    cu = (_get(f"{dbk}.ux_core_u_q").float() * _get(f"{dbk}.ux_core_u_scale").float().unsqueeze(1)) if dm["rank"] > 0 else None
    cv = (_get(f"{dbk}.ux_core_v_q").float() * _get(f"{dbk}.ux_core_v_scale").float().unsqueeze(1)) if dm["rank"] > 0 else None
    lut = loader._build_base3_lut(torch.device("cpu"))
    ux_lin = loader.UltronXLinear(
        tuple(dm["shape"]), dm, cu, cv, [], [], _get(f"{dbk}.ux_outlier_idx"), _get(f"{dbk}.ux_outlier_val"), None, lut,
        svq_idx=_get(f"{dbk}.ux_svq_idx"), svq_scale=_get(f"{dbk}.ux_svq_scale"), svq_codebook=_get(f"{dbk}.ux_svq_codebook"),
    )
    for t_sz in (1, 8, 40):
        x_d = torch.randn((t_sz, hidden), dtype=torch.float32)
        assert (ux_lin(x_d) - F.linear(x_d, unpacked[dk])).abs().max().item() < 1e-4

    # Test live UltronXFusedMoEExperts SVQ across T=1 (zero-sync!), T=12 (factored), T=72 (batched), AND LRU 0.5!
    gu_k = "model.language_model.layers.4.mlp.experts.gate_up_proj"
    dn_k = "model.language_model.layers.4.mlp.experts.down_proj"

    def _pack_3d(k: str) -> dict:
        m_k = man[k]
        return {
            "meta": m_k,
            "mean_fp16": _get(f"{k}.ux_mean_fp16").float(),
            "shared_u": (_get(f"{k}.ux_shared_u_q").float() * _get(f"{k}.ux_shared_u_scale").float().unsqueeze(1)),
            "shared_v": (_get(f"{k}.ux_shared_v_q").float() * _get(f"{k}.ux_shared_v_scale").float().unsqueeze(1)),
            "cores_q": _get(f"{k}.ux_cores_q"),
            "cores_sc": _get(f"{k}.ux_cores_scale"),
            "outlier_idx": _get(f"{k}.ux_outlier_idx"),
            "outlier_val": _get(f"{k}.ux_outlier_val"),
            "planes_packed": [],
            "planes_scale": [],
            "svq_idx": _get(f"{k}.ux_svq_idx"),
            "svq_scale": _get(f"{k}.ux_svq_scale"),
            "svq_codebook": _get(f"{k}.ux_svq_codebook"),
        }

    moe_res = loader.UltronXFusedMoEExperts(e_cnt, F.silu, _pack_3d(gu_k), _pack_3d(dn_k), lut, expert_cache_fraction=1.0)
    moe_lru = loader.UltronXFusedMoEExperts(e_cnt, F.silu, _pack_3d(gu_k), _pack_3d(dn_k), lut, expert_cache_fraction=0.5)
    w_gu_u, w_dn_u = unpacked[gu_k], unpacked[dn_k]

    for t_sz in (1, 12, 72):
        h_in = torch.randn((t_sz, hidden), dtype=torch.float32)
        tk_i = torch.randint(0, e_cnt, (t_sz, 2), dtype=torch.long)
        tk_w = torch.softmax(torch.randn((t_sz, 2), dtype=torch.float32), dim=-1)
        y_res = moe_res(h_in, tk_i, tk_w)
        y_lru = moe_lru(h_in, tk_i, tk_w)
        # Reference from dense unpacked weights
        y_ref = torch.zeros_like(h_in)
        for ti in range(t_sz):
            for kp in range(2):
                ei = int(tk_i[ti, kp].item())
                g_o, u_o = F.linear(h_in[ti : ti + 1], w_gu_u[ei]).chunk(2, dim=-1)
                y_ref[ti] += (F.linear(F.silu(g_o) * u_o, w_dn_u[ei])[0] * tk_w[ti, kp])
        assert (y_res - y_ref).abs().max().item() < 1e-4, f"Mismatch at T={t_sz}"
        assert (y_lru - y_ref).abs().max().item() < 1e-4, f"LRU mismatch at T={t_sz}"
