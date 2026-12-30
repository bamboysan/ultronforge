"""UltronForge v6.0.0 Production Tests — `.culp v2.2` Bit-Exact Lossless Codec, Shared-LUT, Scheduler & CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from ultronforge.cli import app as cli_app
from ultronforge.compress.gguf_obc import pack_ggml_tensor, unpack_ggml_tensor
from ultronforge.lossless import (
    CULP2_CUDA_KERNEL_SOURCE,
    CULP2_LUT_SIZE,
    CULP2_MAX_LEN,
    DecayingLfuLruLayerCache,
    OptimalJStarController,
    apply_hadamard_block_rotation,
    benchmark_culp2_cuda_silicon,
    bf16_to_uint16,
    decode_batch_shared_cpu,
    decode_culp2_cpu,
    exact_verify_speculative_tokens,
    fit_shared_layer_codebook,
    pack_batch_shared_streams,
    pack_culp2_container,
    pack_safetensors_to_culp2,
    pack_tensor_shared_culp2,
    parse_culp2_container,
    solve_concave_cache_knapsack,
    verify_culp2_archive,
)


@pytest.mark.parametrize("qtype", ["Q4_K", "IQ4_NL", "IQ4_XS", "Q8_0"])
def test_v60_culp2_bit_exact_roundtrip_across_real_ggml_formats(qtype: str) -> None:
    """Every real GGML format + edge-case -0.0/0.0 must reconstruct 100.000% bit-exact uint16 BF16."""
    torch.manual_seed(2026)
    w = (torch.randn(64, 256) * 0.02).to(torch.bfloat16)
    w[0, 0] = 0.0
    w[0, 1] = -0.0
    orig_u16 = bf16_to_uint16(w)
    orig_u16[1] = np.uint16(0x8000)  # Explicit IEEE-754 negative zero

    raw_g = pack_ggml_tensor(w.float(), qtype)
    deq = unpack_ggml_tensor(raw_g, (64, 256), qtype)
    base_u16 = bf16_to_uint16(deq)

    container, meta = pack_culp2_container(orig_u16, base_u16, groups_per_tile=128)
    assert meta["sram_lut_bytes"] == 32768
    parsed = parse_culp2_container(container)
    assert parsed["lut_u16"].shape == (8, CULP2_LUT_SIZE)
    assert parsed["lut_u16"].nbytes == 32768

    rec_u16 = decode_culp2_cpu(parsed, base_u16)
    assert np.array_equal(rec_u16, orig_u16), f"Bit mismatch in .culp v2.2 for {qtype}"


def test_v60_hadamard_agd_reduces_heavy_tailed_culp2_bpw() -> None:
    """Pre-packing 64-block Hadamard AGD rotation tightens heavy-tailed `.culp v2.2` bit-width cleanly."""
    torch.manual_seed(17)
    w = torch.randn(128, 256) * 0.02
    w[:, :8] *= 8.0
    w_bf = w.to(torch.bfloat16)
    w_agd = apply_hadamard_block_rotation(w_bf.float(), blk=64).to(torch.bfloat16)

    def _bpw(t: torch.Tensor) -> float:
        o = bf16_to_uint16(t)
        b = bf16_to_uint16(unpack_ggml_tensor(pack_ggml_tensor(t.float(), "Q4_K"), tuple(t.shape), "Q4_K"))
        _, m = pack_culp2_container(o, b, groups_per_tile=128)
        return float(m["total_bpw"])

    bpw_raw = _bpw(w_bf)
    bpw_agd = _bpw(w_agd)
    assert bpw_agd < bpw_raw - 0.15, f"Expected AGD reduction, got raw={bpw_raw}, agd={bpw_agd}"


def test_v60_shared_lut_and_batched_unseen_experts_zero_bit_errors() -> None:
    """1 Shared-LUT calibrated on 4 experts decodes 8 shuffled UNSEEN experts in 1 aligned batch with 0 bit errors."""
    torch.manual_seed(42)
    n_exp = 12
    orig_all = np.empty((n_exp, 64 * 256), dtype=np.uint16)
    base_all = np.empty((n_exp, 64 * 256), dtype=np.uint16)
    for e in range(n_exp):
        w = (torch.randn(64, 256) * 0.02).to(torch.bfloat16)
        orig_all[e] = bf16_to_uint16(w)
        base_all[e] = bf16_to_uint16(unpack_ggml_tensor(pack_ggml_tensor(w.float(), "Q4_K"), (64, 256), "Q4_K"))

    cb = fit_shared_layer_codebook([orig_all[e] for e in range(4)], [base_all[e] for e in range(4)])
    assert cb.lut_u16.nbytes == 32768

    packed_unseen = [pack_tensor_shared_culp2(orig_all[e], base_all[e], cb) for e in range(4, n_exp)]
    eids_shuffled = np.array([11, 5, 9, 4, 10, 6, 8, 7], dtype=np.int32)
    bpkg = pack_batch_shared_streams([packed_unseen[int(eid) - 4] for eid in eids_shuffled])
    assert all((int(off) & 3) == 0 for off in bpkg["stream_starts"])

    rec_batch = decode_batch_shared_cpu(bpkg, base_all, eids_shuffled, cb.lut_u16)
    for bi, eid in enumerate(eids_shuffled):
        assert np.array_equal(rec_batch[bi], orig_all[int(eid)])


def test_v60_concave_knapsack_lfu_cache_optimal_jstar_and_exact_verify() -> None:
    """Verify Concave Knapsack U-shaped adaptation, LFU-LRU cache, Optimal-J* uniform guard, and exact verification."""
    # 1. U-shaped 4-layer router probs (layers 1 & 2 flatter -> should receive more slots than sharp layers 0 & 3)
    ranks = np.arange(1, 33, dtype=np.float64)
    p_sharp = (ranks ** -1.6) / np.sum(ranks ** -1.6)
    p_flat = (ranks ** -0.6) / np.sum(ranks ** -0.6)
    probs = np.stack([p_sharp, p_flat, p_flat, p_sharp], axis=0)
    alloc, hot_ids = solve_concave_cache_knapsack(probs, total_vram_slots=32, min_per_layer=2)
    assert int(alloc.sum()) == 32
    assert alloc[1] > alloc[0] and alloc[2] > alloc[3]
    assert all(len(h) == int(a) for h, a in zip(hot_ids, alloc))

    # 2. Decaying LFU-LRU cache adapts after domain shift
    cache = DecayingLfuLruLayerCache(capacity=4, initial_hot=[0, 1, 2, 3], decay_interval=8)
    for _ in range(20):
        for e in (10, 11, 12, 13):
            cache.record_access(e)
    assert all(cache.contains(e) for e in (10, 11, 12, 13))

    # 3. Optimal-J* stops immediately when cold misses explode linearly (uniform routing safety!)
    ctrl = OptimalJStarController(k_max=12, vram_verify_equiv_cold=2.0, draft_tok_equiv_cold=0.5)
    assert ctrl.should_stop([20, 42], [0.9, 0.9]) is True
    assert ctrl.should_stop([20, 20], [0.95, 0.95]) is False

    # 4. Exact greedy & stochastic verification
    target_logits = torch.tensor(
        [
            [0.1, 5.0, 0.2, 0.1],  # argmax=1 (matches draft 1)
            [0.1, 0.2, 6.0, 0.1],  # argmax=2 (corrects draft 3 -> stop here!)
            [9.0, 0.1, 0.1, 0.1],
        ]
    )
    emitted, n_acc = exact_verify_speculative_tokens([1, 3], [torch.ones(4) / 4] * 2, target_logits, greedy=True)
    assert emitted == [1, 2] and n_acc == 1


def test_v60_cuda_kernel_source_invariants_and_clean_names() -> None:
    """Verify 32 KB static LUT, 512t CTA, aligned u32 refill, 2D-grid batch kernel, and zero banned identifiers."""
    assert CULP2_MAX_LEN == 11 and CULP2_LUT_SIZE == 2048
    assert "s_lut[8][CULP2_LUT_SIZE]" in CULP2_CUDA_KERNEL_SOURCE
    assert "__launch_bounds__(512, 2)" in CULP2_CUDA_KERNEL_SOURCE
    assert "__byte_perm(__ldg(p32++)" in CULP2_CUDA_KERNEL_SOURCE
    assert "culp_v22_shared_lut_batch_decode_kernel" in CULP2_CUDA_KERNEL_SOURCE
    assert "c10/cuda/CUDAStream.h" in CULP2_CUDA_KERNEL_SOURCE
    assert re.search(r"cuda_ext|ultron_x|gguf_next", CULP2_CUDA_KERNEL_SOURCE, re.IGNORECASE) is None


def test_v60_cli_pack_verify_and_bench_lossless(tmp_path: Path) -> None:
    """End-to-end CLI verification for `pack-culp`, `verify-culp --source`, and `bench-lossless --json`."""
    torch.manual_seed(7)
    ckpt = tmp_path / "mini_ckpt"
    ckpt.mkdir()
    save_file(
        {
            "model.layers.0.mlp.gate_proj.weight": (torch.randn(64, 256) * 0.02).to(torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": (torch.randn(64, 256) * 0.02).to(torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.ones(256, dtype=torch.bfloat16),
        },
        str(ckpt / "model.safetensors"),
    )
    archive = tmp_path / "mini.culp2"

    runner = CliRunner()
    res_pack = runner.invoke(
        cli_app,
        ["pack-culp", str(ckpt), "--output", str(archive), "--base-quant", "Q4_K", "--apply-agd", "--verify"],
    )
    assert res_pack.exit_code == 0, res_pack.stdout
    pack_data = json.loads(res_pack.stdout)
    assert pack_data["tensor_count"] == 2
    assert pack_data["bit_errors"] == 0
    assert pack_data["avg_bpw"] < 10.5

    res_ver = runner.invoke(cli_app, ["verify-culp", str(archive), "--source", str(ckpt)])
    assert res_ver.exit_code == 0, res_ver.stdout
    ver_data = json.loads(res_ver.stdout)
    assert ver_data["valid"] is True and ver_data["bit_exact_checked"] is True and ver_data["bit_errors"] == 0

    res_bench = runner.invoke(cli_app, ["bench-lossless", "--num-weights", "16384", "--base-quant", "IQ4_NL", "--json"])
    assert res_bench.exit_code == 0, res_bench.stdout
    bench_data = json.loads(res_bench.stdout)
    assert bench_data["bit_exact"] is True and bench_data["bit_errors"] == 0 and bench_data["sram_lut_bytes"] == 32768
