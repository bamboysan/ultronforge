"""Milestone 2 (v0.8.0) Real PyTorch End-to-End Tests:
- Zipfian Hot-Expert LRU Cache + Async Prefetch + LookaheadExpertPredictor
- 1-Pass Activation Hessian Diagonal Calibration + Hessian-Weighted Salience
- Universal Cross-Shard 2D Separated-Expert DeltaMoE Streaming (Mixtral / DeepSeek / Qwen3-MoE / Kimi)
- Standalone `ultron_x_loader.py` v3.1 (UltronXDeltaMoESharedBank / UltronXDeltaMoELinear + Zipfian LRU)
- Real Checkpoint Fidelity Verification (`verify_ultron_x_checkpoint`) for `ultron_x_deltamoE_2d`
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file


def _load_generated_loader_module(loader_path: Path):
    spec = importlib.util.spec_from_file_location("ultron_x_loader_v31_test", str(loader_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zipfian_expert_cache_hit_rate_lru_and_lookahead() -> None:
    from ultronforge.kernels.expert_cache import LookaheadExpertPredictor, ZipfianExpertCache

    num_experts = 64
    cpu_bank = {
        "cores_q": torch.randint(-120, 120, (num_experts, 16, 16), dtype=torch.int8),
        "cores_sc": torch.rand((num_experts, 16), dtype=torch.float16),
        "outlier_idx": torch.randint(0, 1024, (num_experts, 32), dtype=torch.int32),
        "outlier_val": torch.randn((num_experts, 32), dtype=torch.float16),
        "planes_packed": [torch.randint(0, 242, (num_experts, 64), dtype=torch.uint8)],
        "planes_scale": [torch.rand((num_experts, 16), dtype=torch.float16)],
    }

    cache = ZipfianExpertCache(cpu_bank, num_experts=num_experts, max_cached_experts=16, device="cpu")

    # Warm prefetch on cold experts 40, 41 -> verify prefetch_hits counter works
    cache.prefetch_async([40, 41])
    sl40 = cache.get(40)
    assert torch.equal(sl40["cores_q"], cpu_bank["cores_q"][40])
    assert cache.stats.prefetch_hits == 1

    # Simulate realistic Zipfian routing: 82% of calls hit top-10 hot experts, 18% cold tail
    gen = torch.Generator().manual_seed(7)
    for step in range(250):
        if step % 5 == 0:
            ei = int(torch.randint(10, num_experts, (1,), generator=gen).item())
        else:
            ei = int(torch.randint(0, 10, (1,), generator=gen).item())
        sl = cache.get(ei)
        assert torch.equal(sl["cores_q"], cpu_bank["cores_q"][ei])
        assert len(cache._cache) <= 16

    assert cache.stats.hit_rate_pct >= 65.0
    assert cache.stats.evictions > 0

    # LookaheadExpertPredictor matches exact top-(k + oversample) of Layer L+1 router
    router_w = torch.randn((num_experts, 32), generator=gen)
    h = torch.randn((2, 32), generator=gen)
    pred = LookaheadExpertPredictor.predict_next_experts(h, router_w, top_k=4, oversample=2)
    expected_top = torch.unique(torch.topk(F.linear(h, router_w), k=6, dim=-1).indices).tolist()
    assert set(pred) == set(expected_top)


def test_activation_hessian_calibrator_and_outlier_protection(tmp_path: Path) -> None:
    from ultronforge.compress.hessian_calib import (
        collect_activation_hessian_pt,
        load_activation_hessian,
        save_activation_hessian,
    )
    from ultronforge.compress.ultron_x_stream_pt import _compress_2d_dense_pt
    from ultronforge.compress.ultron_x_runtime import (
        _block_hadamard_runtime,
        _build_base3_lut_runtime,
        _unpack_ternary_planes_runtime,
    )

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(128, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    torch.manual_seed(11)
    mod = TinyBlock().eval()
    # Heavy-tailed activation spike strictly in channels 0 and 7 (25x larger std!)
    batches = []
    for _ in range(4):
        x = torch.randn((16, 128))
        x[:, 0] *= 25.0
        x[:, 7] *= 20.0
        batches.append(x)

    hess = collect_activation_hessian_pt(mod, batches)
    assert "proj.weight" in hess
    ref_h = torch.cat(batches, dim=0).pow(2).mean(dim=0)
    assert torch.allclose(hess["proj.weight"], ref_h, rtol=1e-4, atol=1e-4)

    # Save & load safetensors roundtrip
    h_file = tmp_path / "hessian.safetensors"
    save_activation_hessian(hess, h_file)
    loaded_h = load_activation_hessian(h_file)
    assert torch.allclose(loaded_h["proj.weight"], ref_h, rtol=1e-4, atol=1e-4)

    # Verify Hessian-weighted salience actively protects the spiked activation channels!
    w = torch.randn((128, 128), dtype=torch.float32) * 0.05

    def _reconstruct_dense(packed: dict, meta: dict) -> torch.Tensor:
        lut = _build_base3_lut_runtime(torch.device("cpu"))
        m, n = meta["shape"]
        out = torch.zeros((m, n), dtype=torch.float32)
        if meta["rank"] > 0:
            u = packed["core_u_q"].float() * packed["core_u_scale"].float().unsqueeze(1)
            v = packed["core_v_q"].float() * packed["core_v_scale"].float().unsqueeze(1)
            out = out + (u @ v)
        if meta["num_planes"] > 0:
            rot = _unpack_ternary_planes_runtime(
                [packed[f"plane{pi}_packed"] for pi in range(meta["num_planes"])],
                [packed[f"plane{pi}_scale"] for pi in range(meta["num_planes"])],
                (m, n),
                meta["group_size"],
                lut,
            )
            out = out + _block_hadamard_runtime(rot, max_block=meta["hadamard_block"])
        if packed["outlier_idx"].numel() > 0:
            out.reshape(-1).index_add_(0, packed["outlier_idx"].long(), packed["outlier_val"].float())
        return out

    pk_no_h, meta_no_h = _compress_2d_dense_pt(
        w, core_rank_ratio=0.04, salient_fraction=0.02, num_planes=1, group_size=64, device="cpu", hessian_diag=None
    )
    pk_with_h, meta_with_h = _compress_2d_dense_pt(
        w, core_rank_ratio=0.04, salient_fraction=0.02, num_planes=1, group_size=64, device="cpu", hessian_diag=ref_h
    )
    w_no_h = _reconstruct_dense(pk_no_h, meta_no_h)
    w_with_h = _reconstruct_dense(pk_with_h, meta_with_h)

    x_eval = batches[0]
    y_ref = F.linear(x_eval, w)
    y_no_h = F.linear(x_eval, w_no_h)
    y_with_h = F.linear(x_eval, w_with_h)

    cos_no_h = float(F.cosine_similarity(y_ref.reshape(-1), y_no_h.reshape(-1), dim=0).item())
    cos_with_h = float(F.cosine_similarity(y_ref.reshape(-1), y_with_h.reshape(-1), dim=0).item())
    err_no_h = float(((y_ref - y_no_h) ** 2).mean().item())
    err_with_h = float(((y_ref - y_with_h) ** 2).mean().item())

    assert cos_with_h > cos_no_h, f"Expected Hessian salience ({cos_with_h:.5f}) > blind ({cos_no_h:.5f})"
    assert err_with_h < err_no_h * 0.5, f"Expected Hessian MSE ({err_with_h:.5f}) < 0.5x blind ({err_no_h:.5f})"


def test_cross_shard_2d_deltamoE_streaming_verify_and_runtime_loader(tmp_path: Path) -> None:
    from ultronforge.compress.ultron_x_stream_pt import stream_compress_hf_to_ultron_x
    from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint
    from ultronforge.core.storage import ResumeCheckpointState

    torch.manual_seed(2026)
    src_dir = tmp_path / "mixtral_style_src"
    stage_dir = tmp_path / "ultron_x_out"
    active_dir = tmp_path / "work"
    src_dir.mkdir(parents=True)
    active_dir.mkdir(parents=True)

    # Synthetic 16-expert 2D Separated-Expert MoE split across 2 safetensors shards (8 experts per shard!)
    m, n, num_experts = 128, 256, 16
    base_gate = torch.randn((m, n)) * 0.04
    u_true = torch.randn((m, 12)) * 0.08
    v_true = torch.randn((12, n)) * 0.08

    shard1: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((256, n), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": torch.randn((num_experts, n), dtype=torch.bfloat16),
    }
    shard2: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn((256, n), dtype=torch.bfloat16),
    }
    hess_map: dict[str, torch.Tensor] = {}

    for ei in range(num_experts):
        core = torch.randn((12, 12)) * 0.35
        w_e = (base_gate + (u_true @ core) @ v_true + torch.randn((m, n)) * 0.004).to(torch.bfloat16)
        k = f"model.layers.0.mlp.experts.{ei}.gate_proj.weight"
        if ei < 8:
            shard1[k] = w_e
        else:
            shard2[k] = w_e
        h_e = torch.ones(n, dtype=torch.float32)
        h_e[0] = 36.0
        hess_map[k] = h_e

    sf1 = "model-00001-of-00002.safetensors"
    sf2 = "model-00002-of-00002.safetensors"
    save_file(shard1, str(src_dir / sf1))
    save_file(shard2, str(src_dir / sf2))

    wmap = {k: sf1 for k in shard1}
    wmap.update({k: sf2 for k in shard2})
    index_obj = {"metadata": {"total_size": 0}, "weight_map": wmap}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    raw_cfg = {"model_type": "mixtral", "architectures": ["MixtralForCausalLM"], "num_local_experts": num_experts}
    (src_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    state = ResumeCheckpointState(active_dir / "resume.json")
    summary = stream_compress_hf_to_ultron_x(
        repo_id="local/mixtral-test",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=index_obj,
        source_dir=src_dir,
        active_root=active_dir,
        staging_dir=stage_dir,
        state=state,
        mode="ULTRON_X_SUB10GB",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, **kw: fn(**kw),
        purge_blob_fn=lambda p: None,
        activation_hessians=hess_map,
    )
    assert summary["format"] == "ULTRON_X_SUB10GB"

    manifest = json.loads((stage_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    grp_key = "model.layers.0.mlp.experts.*.gate_proj.weight"
    assert grp_key in manifest
    meta = manifest[grp_key]
    assert meta["codec"] == "ultron_x_deltamoE_2d"
    assert meta["expert_indices"] == list(range(num_experts))
    assert meta["shape"] == [num_experts, m, n]

    cfg_out = json.loads((stage_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_out["ultron_x_codec"]["version"] == "5.0"
    assert cfg_out["ultron_x_codec"]["salience"] == "activation_hessian"

    # 1. Verify via streaming real-checkpoint fidelity auditor
    audit = verify_ultron_x_checkpoint(src_dir, stage_dir, device="cpu")
    assert audit["verdict"] == "PASS", f"Unexpected audit verdict: {audit}"
    assert audit["codecs"]["bf16_protected"]["mean_output_cosine"] >= 0.99999
    assert "ultron_x_deltamoE_2d" in audit["codecs"]
    assert audit["codecs"]["ultron_x_deltamoE_2d"]["mean_output_cosine"] >= 0.90

    # 2. Verify standalone `ultron_x_loader.py` v3.1 unpacker & DeltaMoE runtime modules
    loader = _load_generated_loader_module(stage_dir / "ultron_x_loader.py")
    unpacked = loader.unpack_ultron_x_state_dict(stage_dir, device="cpu", target_dtype=torch.float32)
    for ei in range(num_experts):
        ek = f"model.layers.0.mlp.experts.{ei}.gate_proj.weight"
        assert ek in unpacked
        assert tuple(unpacked[ek].shape) == (m, n)

    # Construct UltronXDeltaMoESharedBank directly from saved shard tensors (both resident & 25% Zipfian LRU cache!)
    stor_pref = meta["storage_prefix"]
    comp_wmap = loader._index_weight_files(stage_dir)
    from safetensors import safe_open

    def _get_comp(tk: str) -> torch.Tensor:
        with safe_open(str(comp_wmap[tk]), framework="pt", device="cpu") as f:
            return f.get_tensor(tk)

    u_full = (_get_comp(f"{stor_pref}.ux_shared_u_q").float() * _get_comp(f"{stor_pref}.ux_shared_u_scale").float().unsqueeze(1)).to(torch.float16)
    v_full = (_get_comp(f"{stor_pref}.ux_shared_v_q").float() * _get_comp(f"{stor_pref}.ux_shared_v_scale").float().unsqueeze(1)).to(torch.float16)
    svq_dim = int(meta.get("svq_dim", 0))
    pack = {
        "meta": meta,
        "mean_fp16": _get_comp(f"{stor_pref}.ux_mean_fp16"),
        "shared_u": u_full,
        "shared_v": v_full,
        "cores_q": _get_comp(f"{stor_pref}.ux_cores_q"),
        "cores_sc": _get_comp(f"{stor_pref}.ux_cores_scale"),
        "outlier_idx": _get_comp(f"{stor_pref}.ux_outlier_idx"),
        "outlier_val": _get_comp(f"{stor_pref}.ux_outlier_val"),
        "planes_packed": [_get_comp(f"{stor_pref}.ux_plane{pi}_packed") for pi in range(meta.get("num_planes", 0))],
        "planes_scale": [_get_comp(f"{stor_pref}.ux_plane{pi}_scale") for pi in range(meta.get("num_planes", 0))],
        "svq_idx": _get_comp(f"{stor_pref}.ux_svq_idx") if svq_dim > 0 else None,
        "svq_scale": _get_comp(f"{stor_pref}.ux_svq_scale") if svq_dim > 0 else None,
        "svq_codebook": _get_comp(f"{stor_pref}.ux_svq_codebook") if svq_dim > 0 else None,
    }
    lut = loader._build_base3_lut(torch.device("cpu"))
    bank_full = loader.UltronXDeltaMoESharedBank(pack, lut, expert_cache_fraction=1.0)
    bank_lru = loader.UltronXDeltaMoESharedBank(pack, lut, expert_cache_fraction=0.25)

    bias = torch.randn(m, dtype=torch.float32) * 0.1
    lin_full = loader.UltronXDeltaMoELinear(bank_full, slot_idx=5, bias=bias, owns_bank=True)
    lin_lru = loader.UltronXDeltaMoELinear(bank_lru, slot_idx=5, bias=bias, owns_bank=True)
    w5 = unpacked["model.layers.0.mlp.experts.5.gate_proj.weight"]

    # Decode fast-path (Zero-Materialization Factored GEMV, T=3)
    x_dec = torch.randn((3, n), dtype=torch.float32)
    y_ref_dec = F.linear(x_dec, w5, bias)
    y_full_dec = lin_full(x_dec)
    bank_lru.prefetch_experts([5])
    y_lru_dec = lin_lru(x_dec)
    y_lru_dec_hit = lin_lru(x_dec)

    assert (y_ref_dec - y_full_dec).abs().max().item() < 5e-3
    assert torch.allclose(y_full_dec, y_lru_dec, atol=1e-5)
    assert torch.allclose(y_full_dec, y_lru_dec_hit, atol=1e-5)
    assert bank_lru._cache.stats["prefetch_hits"] == 1
    assert bank_lru._cache.stats["hits"] == 1

    # Prefill path (T=80 > 64)
    x_pre = torch.randn((80, n), dtype=torch.float32)
    y_ref_pre = F.linear(x_pre, w5, bias)
    y_full_pre = lin_full(x_pre)
    assert (y_ref_pre - y_full_pre).abs().max().item() < 5e-3


def test_3d_fused_moe_with_zipfian_lru_cache_equivalence(tmp_path: Path) -> None:
    from ultronforge.compress.ultron_x_runtime import write_ultron_x_hf_loader
    from ultronforge.compress.ultron_x_stream_pt import _compress_3d_fused_moe_pt

    torch.manual_seed(99)
    e_cnt, hidden, inter = 16, 128, 64
    w_gu = torch.randn((e_cnt, 2 * inter, hidden)) * 0.04
    w_dn = torch.randn((e_cnt, hidden, inter)) * 0.04

    pk_gu, meta_gu = _compress_3d_fused_moe_pt(w_gu, basis_rank_ratio=0.25, salient_fraction=0.01, num_planes=1, group_size=64, device="cpu")
    pk_dn, meta_dn = _compress_3d_fused_moe_pt(w_dn, basis_rank_ratio=0.25, salient_fraction=0.01, num_planes=1, group_size=64, device="cpu")

    def _to_rt_pack(pk: dict, meta: dict) -> dict:
        u = (pk["shared_u_q"].float() * pk["shared_u_scale"].float().unsqueeze(1)).to(torch.float16)
        v = (pk["shared_v_q"].float() * pk["shared_v_scale"].float().unsqueeze(1)).to(torch.float16)
        return {
            "meta": meta,
            "mean_fp16": pk["mean_fp16"],
            "shared_u": u,
            "shared_v": v,
            "cores_q": pk["cores_q"],
            "cores_sc": pk["cores_scale"],
            "outlier_idx": pk["outlier_idx"],
            "outlier_val": pk["outlier_val"],
            "planes_packed": [pk[f"plane{pi}_packed"] for pi in range(meta["num_planes"])],
            "planes_scale": [pk[f"plane{pi}_scale"] for pi in range(meta["num_planes"])],
        }

    loader_path = write_ultron_x_hf_loader(tmp_path)
    loader = _load_generated_loader_module(loader_path)
    lut = loader._build_base3_lut(torch.device("cpu"))

    rt_gu, rt_dn = _to_rt_pack(pk_gu, meta_gu), _to_rt_pack(pk_dn, meta_dn)
    mod_full = loader.UltronXFusedMoEExperts(e_cnt, F.silu, rt_gu, rt_dn, lut, expert_cache_fraction=1.0)
    mod_lru = loader.UltronXFusedMoEExperts(e_cnt, F.silu, rt_gu, rt_dn, lut, expert_cache_fraction=0.25)

    x = torch.randn((4, hidden), dtype=torch.float32)
    top_k_idx = torch.tensor([[0, 3], [1, 3], [0, 7], [2, 3]], dtype=torch.long)
    top_k_w = torch.full((4, 2), 0.5, dtype=torch.float32)

    mod_lru.prefetch_experts([0, 3])
    out_full = mod_full(x, top_k_idx, top_k_w)
    out_lru = mod_lru(x, top_k_idx, top_k_w)
    assert torch.allclose(out_full, out_lru, atol=1e-5)
    assert mod_lru._caches["gu"].stats["prefetch_hits"] == 2
    assert mod_lru._caches["dn"].stats["prefetch_hits"] == 2
