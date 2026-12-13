"""Real PyTorch end-to-end runtime tests for ULTRON-X v3.0 streaming codec, Adaptive Fidelity Guard,
Batched MoE reconstruction, O(1) sharded N-gram embedding, and fidelity verifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from ultronforge.compress.ultron_x_runtime import (  # noqa: E402
    ULTRON_X_LOADER_SOURCE,
    _block_hadamard_runtime,
    _build_base3_lut_runtime,
    _unpack_ngram_rows_runtime,
    _unpack_ternary_planes_runtime,
)
from ultronforge.compress.ultron_x_stream_pt import (  # noqa: E402
    _compress_3d_fused_moe_pt,
    _compress_ngram_table_pt,
    stream_compress_hf_to_ultron_x,
)
from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint  # noqa: E402
from ultronforge.core.storage import ResumeCheckpointState  # noqa: E402


def test_adaptive_fidelity_guard_protects_high_rank_moe_layers() -> None:
    torch.manual_seed(42)
    e_cnt, m, n = 24, 96, 192
    # Correlated / shared-subspace experts -> 0-plane passes fidelity floor cleanly
    base = torch.randn(m, n) * 0.04
    u_t = torch.randn(m, 12) * 0.1
    v_t = torch.randn(12, n) * 0.1
    w_corr = torch.stack([base + u_t @ (torch.randn(12, 12) * 0.15) @ v_t + torch.randn(m, n) * 0.006 for _ in range(e_cnt)])
    _, m_corr = _compress_3d_fused_moe_pt(
        w_corr, basis_rank_ratio=0.20, salient_fraction=0.01, num_planes=0, group_size=128, device="cpu"
    )
    assert m_corr["num_planes"] == 0
    assert m_corr["adaptive_escalated"] is False
    assert m_corr["probe_cosine_0plane"] >= 0.90

    # High-rank independent experts -> auto-escalates from 0 planes to 1 plane so cosine stays >= 0.90!
    w_indep = torch.randn(e_cnt, m, n) * 0.04
    _, m_indep = _compress_3d_fused_moe_pt(
        w_indep, basis_rank_ratio=0.20, salient_fraction=0.01, num_planes=0, group_size=128, device="cpu"
    )
    assert m_indep["num_planes"] == 1
    assert m_indep["adaptive_escalated"] is True
    assert m_indep["probe_cosine_0plane"] < 0.90


def test_batched_moe_and_sharded_ngram_runtime_modules_execute_cleanly() -> None:
    torch.manual_seed(7)
    ns: dict[str, object] = {}
    exec(ULTRON_X_LOADER_SOURCE, ns)  # noqa: S102
    lut = ns["_build_base3_lut"](torch.device("cpu"))  # type: ignore[operator]

    # 1. Batched UltronXFusedMoEExperts forward
    e_cnt, m_gu, n = 16, 128, 256
    w_gu = torch.randn(e_cnt, m_gu, n) * 0.04
    w_dn = torch.randn(e_cnt, n, m_gu // 2) * 0.04
    p_gu, meta_gu = _compress_3d_fused_moe_pt(w_gu, basis_rank_ratio=0.25, salient_fraction=0.01, num_planes=1, group_size=128, device="cpu")
    p_dn, meta_dn = _compress_3d_fused_moe_pt(w_dn, basis_rank_ratio=0.25, salient_fraction=0.01, num_planes=1, group_size=128, device="cpu")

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

    moe_mod = ns["UltronXFusedMoEExperts"](e_cnt, torch.nn.functional.silu, _to_pack(p_gu, meta_gu), _to_pack(p_dn, meta_dn), lut)  # type: ignore[operator]
    x = torch.randn(12, n)
    topk_idx = torch.randint(0, e_cnt, (12, 4))
    topk_w = torch.softmax(torch.randn(12, 4), dim=-1)
    y = moe_mod(x, topk_idx, topk_w)
    assert y.shape == (12, n)
    assert torch.isfinite(y).all()

    # 2. Chunked (>5000 rows) N-gram O(1) lookup matches full decompression bit-for-bit!
    ng = torch.randn(5203, 128) * 0.05
    ng_p, _ = _compress_ngram_table_pt(ng, num_planes=1, group_size=128, device="cpu")
    ids = torch.tensor([0, 1, 4999, 5000, 5001, 5202], dtype=torch.long)
    lut_rt = _build_base3_lut_runtime(torch.device("cpu"))
    o1 = _unpack_ngram_rows_runtime([ng_p["plane0_packed"]], [ng_p["plane0_scale"]], ids, 128, 128, 128, lut_rt)
    full = _block_hadamard_runtime(_unpack_ternary_planes_runtime([ng_p["plane0_packed"]], [ng_p["plane0_scale"]], (5203, 128), 128, lut_rt), 128)
    assert torch.allclose(o1, full[ids], atol=1e-6)

    # 3. Sharded UltronXShardedNgramEmbedding spanning multiple shards
    ng2 = torch.randn(1500, 128) * 0.05
    ng2_p, _ = _compress_ngram_table_pt(ng2, num_planes=1, group_size=128, device="cpu")
    emb = ns["UltronXShardedNgramEmbedding"]([  # type: ignore[operator]
        {"shape": [5203, 128], "group_size": 128, "hadamard_block": 128, "num_planes": 1, "planes_packed": [ng_p["plane0_packed"]], "planes_scale": [ng_p["plane0_scale"]]},
        {"shape": [1500, 128], "group_size": 128, "hadamard_block": 128, "num_planes": 1, "planes_packed": [ng2_p["plane0_packed"]], "planes_scale": [ng2_p["plane0_scale"]]},
    ])
    assert emb.weight.device.type == "cpu"
    out_emb = emb(torch.tensor([[0, 5202, 5203, 6702]], dtype=torch.long))
    assert out_emb.shape == (1, 4, 128)
    assert torch.isfinite(out_emb).all()


def test_end_to_end_pytorch_stream_compress_and_verify(tmp_path: Path) -> None:
    torch.manual_seed(11)
    orig_d = tmp_path / "orig"
    work_d = tmp_path / "work"
    stg_d = tmp_path / "staging"
    orig_d.mkdir()

    e_cnt, m, n = 16, 128, 256
    base = torch.randn(m, n) * 0.04
    w_corr = torch.stack([base + torch.randn(m, n) * 0.005 for _ in range(e_cnt)])
    w_indep = torch.randn(e_cnt, m, n) * 0.04
    # >= 1M elements so it triggers the auxiliary ngram table codec!
    ng_big = torch.randn(8200, 128) * 0.05

    save_file(
        {
            "model.embed_tokens.weight": torch.randn(256, 128, dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj": w_corr.to(torch.bfloat16),
            "model.layers.1.mlp.experts.gate_up_proj": w_indep.to(torch.bfloat16),
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ng_big.to(torch.bfloat16),
        },
        str(orig_d / "model.safetensors"),
    )
    (orig_d / "config.json").write_text(json.dumps({"model_type": "synthetic_moe"}), encoding="utf-8")

    st = ResumeCheckpointState(work_d / "resume.json")
    res = stream_compress_hf_to_ultron_x(
        repo_id="local",
        revision="main",
        raw_cfg={"model_type": "synthetic_moe"},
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
    assert res["compression_ratio"] > 2.5
    assert (stg_d / "ultron_x_loader.py").exists()

    ver = verify_ultron_x_checkpoint(orig_d, stg_d)
    assert ver["verdict"] == "PASS"
    assert ver["codecs"]["bf16_protected"]["mean_output_cosine"] > 0.9999
    assert ver["codecs"]["ultron_x_fused_moe_3d"]["min_output_cosine"] > 0.90
    assert ver["codecs"]["ultron_x_ngram_table"]["mean_output_cosine"] > 0.90
    assert ver["codecs"]["ultron_x_dense"]["mean_output_cosine"] > 0.90
