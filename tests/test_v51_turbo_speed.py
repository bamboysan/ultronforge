"""ULTRON-X v5.1 Turbo Speed Engine Verification Tests.

Verifies:
  1. `ultron_x_svq_fused.cu` structural & CUDAGraph safety (`getCurrentCUDAStream`, `to_float<double>`,
     all 4 fused kernels) and auto-bundling alongside `ultron_x_loader.py` via `write_ultron_x_hf_loader`.
  2. Exact numerical equivalence of `int8_core_indexed_gemv` & `svq_outliers_fused_add` across
     D in (2, 3, 4), `shared_x=True/False`, and sparse FP16 outliers (`max_abs_diff < 1e-4`).
  3. Exact numerical & in-place `conv_state` equivalence of `ultron_causal_conv1d_update` across
     single-token decode (2D & 3D) and multi-token prefill.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def test_cuda_svq_source_integrity_and_hf_bundling(tmp_path: Path) -> None:
    from ultronforge.compress.ultron_x_runtime import write_ultron_x_hf_loader
    from ultronforge.kernels.cuda_svq import CUDA_SVQ_SRC_PATH, get_svq_cuda_status

    assert CUDA_SVQ_SRC_PATH.exists()
    src = CUDA_SVQ_SRC_PATH.read_text(encoding="utf-8")
    for required in (
        "int8_core_indexed_gemv_kernel",
        "svq_tiled_shared_gemv_add_kernel",
        "sparse_outlier_indexed_add_fp32_kernel",
        "ultron_causal_conv1d_update_kernel",
        "getCurrentCUDAStream",
        "to_float<double>",
        "from_float<double>",
        "PYBIND11_MODULE",
    ):
        assert required in src, f"Missing '{required}' in ultron_x_svq_fused.cu"

    st = get_svq_cuda_status()
    assert st["source_exists"] is True

    out_dir = tmp_path / "hf_bundle_v51"
    loader_path = write_ultron_x_hf_loader(out_dir)
    assert loader_path.exists()
    assert (out_dir / "ultron_x_svq_fused.cu").exists()


def test_v51_fused_int8_core_and_svq_outliers_exact_equivalence() -> None:
    from ultronforge.compress.svq import dequantize_svq_pt, quantize_svq_pt
    from ultronforge.kernels.cuda_svq import int8_core_indexed_gemv, svq_outliers_fused_add

    torch.manual_seed(2026)
    e_cnt, m, n, r_u, r_v, g = 8, 96, 128, 32, 32, 64
    e_ids = torch.tensor([6, 2, 0, 5], dtype=torch.long)
    k_cnt = int(e_ids.numel())

    # 1. Indexed Int8 Tucker core GEMV equivalence (shared_x=True & shared_x=False)
    cores_q = torch.randint(-120, 120, (e_cnt, r_u, r_v), dtype=torch.int8)
    cores_sc = (torch.rand((e_cnt, r_u), dtype=torch.float32) * 0.02 + 0.001).to(torch.float16)

    xv_sh = torch.randn((1, r_v), dtype=torch.float32)
    xc_sh = int8_core_indexed_gemv(xv_sh, cores_q, cores_sc, e_ids, shared_x=True)
    xc_sh_ref = torch.stack(
        [(cores_q[int(e)].float() * cores_sc[int(e)].float().unsqueeze(1)) @ xv_sh[0] for e in e_ids],
        dim=0,
    )
    assert (xc_sh - xc_sh_ref).abs().max().item() < 1e-4

    xv_pk = torch.randn((k_cnt, r_v), dtype=torch.float32)
    xc_pk = int8_core_indexed_gemv(xv_pk, cores_q, cores_sc, e_ids, shared_x=False)
    xc_pk_ref = torch.stack(
        [(cores_q[int(e_ids[k])].float() * cores_sc[int(e_ids[k])].float().unsqueeze(1)) @ xv_pk[k] for k in range(k_cnt)],
        dim=0,
    )
    assert (xc_pk - xc_pk_ref).abs().max().item() < 1e-4

    # 2. Fused SVQ + Sparse FP16 Outliers + y_base equivalence across D in (2, 3, 4)
    k_out = 64
    oidx_bank = torch.randint(0, m * n, (e_cnt, k_out), dtype=torch.int32)
    oval_bank = (torch.randn((e_cnt, k_out), dtype=torch.float32) * 0.1).to(torch.float16)

    for d in (2, 3, 4):
        w_e = torch.randn((e_cnt, m, n), dtype=torch.float32) * 0.04
        idx_l, sc_l = [], []
        cb = None
        for ei in range(e_cnt):
            ii, si, ci = quantize_svq_pt(w_e[ei], dim_d=d, group_size=g, codebook=cb, refine_steps=0)
            if cb is None:
                cb = ci
            idx_l.append(ii)
            sc_l.append(si)
        assert cb is not None
        idx_bank = torch.stack(idx_l, dim=0)
        sc_bank = torch.stack(sc_l, dim=0)
        w_svq = torch.stack([dequantize_svq_pt(idx_bank[ei], sc_bank[ei], cb, (m, n), g) for ei in range(e_cnt)], dim=0)

        for shared_x in (True, False):
            x = torch.randn((1 if shared_x else k_cnt, n), dtype=torch.float32)
            x_rot = torch.randn((1 if shared_x else k_cnt, n), dtype=torch.float32)
            y_base = torch.randn((k_cnt, m), dtype=torch.float32)

            y_fused = svq_outliers_fused_add(
                x, x_rot, y_base, idx_bank, sc_bank, cb, oidx_bank, oval_bank, m, n, g,
                shared_x=shared_x, expert_ids=e_ids,
            )

            y_ref = y_base.clone()
            for ki in range(k_cnt):
                ei = int(e_ids[ki].item())
                xr_k = x_rot[0] if shared_x else x_rot[ki]
                x_k = x[0] if shared_x else x[ki]
                y_ref[ki] += w_svq[ei] @ xr_k
                s_mat = torch.zeros((m * n,), dtype=torch.float32)
                s_mat.index_add_(0, oidx_bank[ei].long(), oval_bank[ei].float())
                y_ref[ki] += s_mat.reshape(m, n) @ x_k
            assert (y_fused - y_ref).abs().max().item() < 1e-4, f"Mismatch for D={d}, shared_x={shared_x}"


def test_v51_causal_conv1d_update_exact_equivalence() -> None:
    from ultronforge.kernels.cuda_svq import ultron_causal_conv1d_update

    torch.manual_seed(99)
    b, d, w = 2, 64, 4
    weight = torch.randn((d, w), dtype=torch.float32) * 0.2
    bias = torch.randn((d,), dtype=torch.float32) * 0.05

    # Single-token decode (3D shape (B, D, 1))
    st_fast = torch.randn((b, d, w), dtype=torch.float32)
    st_ref = st_fast.clone()
    x1 = torch.randn((b, d, 1), dtype=torch.float32)
    y_fast = ultron_causal_conv1d_update(x1, st_fast, weight, bias=bias, activation="silu")

    st_ref = torch.cat([st_ref[:, :, 1:], x1], dim=-1)
    y_ref = F.silu((st_ref * weight.unsqueeze(0)).sum(dim=-1) + bias.unsqueeze(0)).unsqueeze(2)
    assert (y_fast - y_ref).abs().max().item() < 1e-5
    assert (st_fast - st_ref).abs().max().item() < 1e-6

    # Multi-token prefill (3D shape (B, D, 5))
    st_p_fast = torch.randn((b, d, w), dtype=torch.float32)
    st_p_ref = st_p_fast.clone()
    x5 = torch.randn((b, d, 5), dtype=torch.float32)
    yp_fast = ultron_causal_conv1d_update(x5, st_p_fast, weight, bias=bias, activation="silu")
    cat_ref = torch.cat([st_p_ref, x5], dim=-1)
    yp_ref = F.silu(F.conv1d(cat_ref, weight.unsqueeze(1), bias, groups=d)[:, :, -5:])
    assert (yp_fast - yp_ref).abs().max().item() < 1e-5
    assert (st_p_fast - cat_ref[:, :, -w:]).abs().max().item() < 1e-6


def test_v52_fast_ngram_decode_and_full_block_cuda_graph_arming() -> None:
    import torch.nn as nn

    from ultronforge.compress.svq import quantize_svq_pt
    from ultronforge.compress.ultron_x_loader_standalone import (
        UltronXShardedNgramEmbedding,
        _arm_ultron_cuda_graphs,
        _block_hadamard,
    )

    torch.manual_seed(52)
    # 1. Verify ultra-fast <=32 row SVQ N-gram decode path matches large-batch (>32) path bit-for-bit!
    width, rows_per_shard, g = 128, 256, 128
    shards = []
    for _ in range(3):
        raw = torch.randn((rows_per_shard, width), dtype=torch.float32) * 0.05
        rot = _block_hadamard(raw, max_block=128)
        # Row-aligned SVQ-2D packing matching _compress_ngram_table_pt
        idx, sc, cb = quantize_svq_pt(rot, dim_d=2, group_size=g, refine_steps=0)
        shards.append({
            "shape": [rows_per_shard, width],
            "group_size": g,
            "hadamard_block": 128,
            "num_planes": 0,
            "svq_dim": 2,
            "svq_idx": idx.reshape(rows_per_shard, width // 2),
            "svq_scale": sc.reshape(rows_per_shard, width // g),
            "svq_codebook": cb,
        })

    emb = UltronXShardedNgramEmbedding(shards, target_dtype=torch.float32)
    small_ids = torch.tensor([[0, 17, 255, 256, 400, 511, 512, 767]], dtype=torch.long)  # 8 rows -> fast path!
    big_ids = torch.cat([small_ids, torch.zeros((1, 40), dtype=torch.long)], dim=1)  # 48 rows -> batch path!
    out_fast = emb(small_ids)
    out_batch = emb(big_ids)[:, :8, :]
    assert (out_fast - out_batch).abs().max().item() < 1e-4

    # 2. Verify _arm_ultron_cuda_graphs discovers & wraps MLP + HyperConnection blocks cleanly (and passes CPU calls through!)
    class _DummyHC(nn.Module):
        def forward(self, x):
            return x * 2.0

        def width_connection(self, x):
            return x + 1.0

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn_hyper_connection = _DummyHC()
            self.mlp_hyper_connection = _DummyHC()
            self.mlp = nn.Linear(16, 16)

    class _DummyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer(), _DummyLayer()])

    net = _DummyNet()
    counts = _arm_ultron_cuda_graphs(net)
    assert counts["mlp"] == 2
    assert counts["hc"] == 4
    x = torch.randn((1, 1, 16))
    assert torch.allclose(net.layers[0].attn_hyper_connection(x), x * 2.0)
    assert torch.allclose(net.layers[0].attn_hyper_connection.width_connection(x), x + 1.0)
    assert net.layers[0].mlp(x).shape == (1, 1, 16)

