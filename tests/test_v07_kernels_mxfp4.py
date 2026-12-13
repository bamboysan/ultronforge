"""Milestone 1 (v0.7.0) Real PyTorch Tests:
- Zero-Materialization Factored MoE GEMV mathematical exactness (0-plane & 1-plane Hadamard Base-3)
- Measurable decode speedup vs matrix materialization
- OCP Microscaling MXFP4 (flat & blocked layouts) and NVFP4 dequantization & end-to-end streaming compression
- Introspector MXFP4/NVFP4 auto-detection
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from ultronforge.arch.introspector import analyze_config_and_index  # noqa: E402
from ultronforge.compress.mxfp4 import (  # noqa: E402
    dequantize_mxfp4_pt,
    dequantize_nvfp4_pt,
    quantize_mxfp4_pt,
)
from ultronforge.compress.ultron_x_runtime import ULTRON_X_LOADER_SOURCE  # noqa: E402
from ultronforge.compress.ultron_x_stream_pt import (  # noqa: E402
    _compress_3d_fused_moe_pt,
    stream_compress_hf_to_ultron_x,
)
from ultronforge.core.storage import ResumeCheckpointState  # noqa: E402
from ultronforge.kernels.triton_base3 import base3_packed_gemv  # noqa: E402


def _to_pack(p: dict, meta: dict) -> dict:
    return {
        "meta": meta,
        "mean_fp16": p["mean_fp16"],
        "shared_u": (p["shared_u_q"].float() * p["shared_u_scale"].float().unsqueeze(1)).to(torch.float16),
        "shared_v": (p["shared_v_q"].float() * p["shared_v_scale"].float().unsqueeze(1)).to(torch.float16),
        "cores_q": p["cores_q"],
        "cores_sc": p["cores_scale"],
        "outlier_idx": p["outlier_idx"],
        "outlier_val": p["outlier_val"],
        "planes_packed": [p[f"plane{i}_packed"] for i in range(meta["num_planes"])],
        "planes_scale": [p[f"plane{i}_scale"] for i in range(meta["num_planes"])],
    }


def test_zero_materialization_factored_moe_exact_equivalence_and_speedup() -> None:
    torch.manual_seed(42)
    ns: dict[str, object] = {}
    exec(ULTRON_X_LOADER_SOURCE, ns)  # noqa: S102
    lut = ns["_build_base3_lut"](torch.device("cpu"))  # type: ignore[operator]

    # 1. Exact equivalence AND real speedup on 0-plane decode (M=512, N=1024, top-8, T=1)
    e_cnt, m_gu, n = 16, 512, 1024
    base_gu = torch.randn(m_gu, n) * 0.03
    w_gu = torch.stack([base_gu + torch.randn(m_gu, n) * 0.004 for _ in range(e_cnt)])
    base_dn = torch.randn(n, m_gu // 2) * 0.03
    w_dn = torch.stack([base_dn + torch.randn(n, m_gu // 2) * 0.004 for _ in range(e_cnt)])

    p_gu, meta_gu = _compress_3d_fused_moe_pt(w_gu, basis_rank_ratio=0.18, salient_fraction=0.01, num_planes=0, group_size=128, device="cpu")
    p_dn, meta_dn = _compress_3d_fused_moe_pt(w_dn, basis_rank_ratio=0.18, salient_fraction=0.01, num_planes=0, group_size=128, device="cpu")
    mod = ns["UltronXFusedMoEExperts"](e_cnt, torch.nn.functional.silu, _to_pack(p_gu, meta_gu), _to_pack(p_dn, meta_dn), lut)  # type: ignore[operator]

    x = torch.randn(1, n)
    topk_idx = torch.tensor([[0, 2, 4, 6, 8, 10, 12, 14]], dtype=torch.long)
    topk_w = torch.softmax(torch.randn(1, 8), dim=-1)

    def _run_materialized() -> torch.Tensor:
        out = torch.zeros_like(x)
        w_gu_b = mod._reconstruct_batch("gu", topk_idx[0], x.dtype)
        w_dn_b = mod._reconstruct_batch("dn", topk_idx[0], x.dtype)
        for j in range(8):
            g, u = torch.nn.functional.linear(x, w_gu_b[j]).chunk(2, dim=-1)
            h = torch.nn.functional.silu(g) * u
            out += torch.nn.functional.linear(h, w_dn_b[j]) * topk_w[0, j]
        return out

    y_ref = _run_materialized()
    y_fac = mod(x, topk_idx, topk_w)
    assert (y_ref - y_fac).abs().max().item() < 1e-4

    def _best_of(fn, repeats: int = 3) -> float:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(3):
                fn()
            best = min(best, time.perf_counter() - t0)
        return best

    t_mat = _best_of(_run_materialized)
    t_fac = _best_of(lambda: mod(x, topk_idx, topk_w))
    # Zero-materialization factored path must be dramatically faster than materializing 8 full matrices!
    assert t_fac < t_mat * 0.55

    # 2. Exact equivalence WITH 1-plane Hadamard Base-3 residual + base3_packed_gemv!
    w_gu1 = torch.randn(8, 128, 256) * 0.04
    w_dn1 = torch.randn(8, 256, 64) * 0.04
    p_gu1, m_gu1 = _compress_3d_fused_moe_pt(w_gu1, basis_rank_ratio=0.20, salient_fraction=0.01, num_planes=1, group_size=128, device="cpu")
    p_dn1, m_dn1 = _compress_3d_fused_moe_pt(w_dn1, basis_rank_ratio=0.20, salient_fraction=0.01, num_planes=1, group_size=128, device="cpu")
    mod1 = ns["UltronXFusedMoEExperts"](8, torch.nn.functional.silu, _to_pack(p_gu1, m_gu1), _to_pack(p_dn1, m_dn1), lut)  # type: ignore[operator]
    x1 = torch.randn(3, 256)
    ti1 = torch.randint(0, 8, (3, 3))
    tw1 = torch.softmax(torch.randn(3, 3), dim=-1)

    out1_ref = torch.zeros_like(x1)
    em = torch.nn.functional.one_hot(ti1, num_classes=9).permute(2, 1, 0)
    for ei in range(8):
        pos, tid = torch.where(em[ei])
        if tid.numel() == 0:
            continue
        wg = mod1._reconstruct_one("gu", ei, x1.dtype)
        wd = mod1._reconstruct_one("dn", ei, x1.dtype)
        g, u = torch.nn.functional.linear(x1[tid], wg).chunk(2, dim=-1)
        h = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, wd) * tw1[tid, pos, None]
        out1_ref.index_add_(0, tid, h)

    out1_fac = mod1(x1, ti1, tw1)
    assert (out1_ref - out1_fac).abs().max().item() < 1e-4

    # Direct kernel API sanity check
    b3_out = base3_packed_gemv(x1, [p_gu1["plane0_packed"][0]], [p_gu1["plane0_scale"][0]], 128, 128)
    assert b3_out.shape == (3, 128) and torch.isfinite(b3_out).all()


def test_ocp_mxfp4_nvfp4_roundtrip_and_end_to_end_ultron_x_stream(tmp_path: Path) -> None:
    torch.manual_seed(7)
    w_3d = torch.randn(8, 128, 256) * 0.05
    blk_flat, sc_flat = quantize_mxfp4_pt(w_3d, block_size=32, blocked_layout=False)
    blk_4d, sc_4d = quantize_mxfp4_pt(w_3d, block_size=32, blocked_layout=True)

    rec_flat = dequantize_mxfp4_pt(blk_flat, sc_flat)
    rec_4d = dequantize_mxfp4_pt(blk_4d, sc_4d)
    assert rec_flat.shape == w_3d.shape
    assert torch.allclose(rec_flat, rec_4d, atol=1e-7)
    cos = torch.nn.functional.cosine_similarity(w_3d.reshape(-1), rec_flat.reshape(-1), dim=0).item()
    assert cos > 0.96

    # NVFP4 check (FP8/float block scales + global tensor scale)
    nv_sc = torch.ones((8, 128, 16), dtype=torch.float16) * 0.02
    nv_deq = dequantize_nvfp4_pt(blk_flat, nv_sc, tensor_scale=torch.tensor([1.5]))
    assert nv_deq.shape == w_3d.shape and torch.isfinite(nv_deq).all()

    # Introspector detects MXFP4 checkpoints cleanly
    prof = analyze_config_and_index(
        "org/frontier-mxfp4-moe",
        "huggingface",
        {
            "model_type": "kimi_moe",
            "hidden_size": 7168,
            "num_hidden_layers": 93,
            "num_experts": 896,
            "num_experts_per_tok": 16,
            "quantization_config": {"quant_method": "mxfp4"},
        },
        weight_index={
            "metadata": {"total_size": 1_400_000_000_000},
            "weight_map": {
                "model.layers.0.mlp.experts.gate_up_proj_blocks": "model-00001.safetensors",
                "model.layers.0.mlp.experts.gate_up_proj_scales": "model-00001.safetensors",
            },
        },
    )
    assert prof.is_moe is True and prof.num_experts == 896
    assert any("MXFP4" in w for w in prof.warnings)

    # End-to-end streaming compression directly from an MXFP4 `_blocks`/`_scales` checkpoint!
    orig_d = tmp_path / "mxfp4_src"
    work_d = tmp_path / "work"
    stg_d = tmp_path / "staging"
    orig_d.mkdir()
    w_dense = torch.randn(128, 256) * 0.05
    d_blk, d_sc = quantize_mxfp4_pt(w_dense, block_size=32, blocked_layout=False)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(128, 128, dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": d_blk,
            "model.layers.0.self_attn.q_proj.weight_scale": d_sc,
            "model.layers.0.mlp.experts.gate_up_proj_blocks": blk_4d,
            "model.layers.0.mlp.experts.gate_up_proj_scales": sc_4d,
        },
        str(orig_d / "model.safetensors"),
    )
    (orig_d / "config.json").write_text(json.dumps({"model_type": "mxfp4_moe", "quantization_config": {"quant_method": "mxfp4"}}), encoding="utf-8")

    st = ResumeCheckpointState(work_d / "resume.json")
    res = stream_compress_hf_to_ultron_x(
        repo_id="local",
        revision="main",
        raw_cfg={"model_type": "mxfp4_moe"},
        weight_index=None,
        source_dir=orig_d,
        active_root=work_d,
        staging_dir=stg_d,
        state=st,
        mode="ULTRON_X_SUB10GB",
        group_size=128,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, *a, **k: fn(*a, **k),
        purge_blob_fn=lambda p: None,
    )
    manifest = json.loads((stg_d / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    assert "model.layers.0.mlp.experts.gate_up_proj" in manifest
    assert manifest["model.layers.0.mlp.experts.gate_up_proj"]["codec"] == "ultron_x_fused_moe_3d"
    assert "model.layers.0.self_attn.q_proj.weight" in manifest
    assert manifest["model.layers.0.self_attn.q_proj.weight"]["codec"] == "ultron_x_dense"
    assert res["size_gb"] >= 0.0
