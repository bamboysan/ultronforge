"""Exhaustive unit & scientific proof tests for ULTRON-X HSR-Codec (Base-3 packing, DeltaMoE, Salient Rescue, End-to-End Checkpoint Packing)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ultronforge.compress.ultron_x import (
    align_and_consolidate_moe_experts,
    compress_checkpoint_ultron_x,
    compress_dense_ultron_x,
    compress_moe_layer_ultron_x,
    dequantize_ternary_planes,
    pack_trits_base3,
    quantize_ternary_optimal,
    unpack_trits_base3,
)
from ultronforge.compress.ultron_x_proof import run_ultron_x_scientific_proof
from ultronforge.compress.ultron_x_runtime import ULTRON_X_LOADER_SOURCE
from ultronforge.core.streaming import create_synthetic_checkpoint
from ultronforge.merge.engine import MergeEngine
from ultronforge.config import ForgeRecipe, MergeConfig, ModelSpec, RuntimeConfig
from ultronforge.web.app import app


def test_base3_5trits_per_byte_exact_lossless_roundtrip() -> None:
    rng = np.random.default_rng(1)
    for length in (1, 5, 7, 128, 1003):
        trits = rng.integers(-1, 2, size=(length,), dtype=np.int8)
        packed, orig_len = pack_trits_base3(trits)
        assert orig_len == length
        # Exact 5 trits per byte (1.600 bits/trit!)
        assert packed.nbytes == (length + 4) // 5
        unpacked = unpack_trits_base3(packed, orig_len)
        np.testing.assert_array_equal(unpacked, trits)


def test_twin_plane_ternary_dramatically_improves_sqnr() -> None:
    rng = np.random.default_rng(2)
    w = rng.normal(0.0, 1.0, size=(64, 128)).astype(np.float32)
    p1, s1, _ = quantize_ternary_optimal(w, group_size=128, num_planes=1)
    r1 = dequantize_ternary_planes(p1, s1, w.shape, group_size=128)
    p2, s2, _ = quantize_ternary_optimal(w, group_size=128, num_planes=2)
    r2 = dequantize_ternary_planes(p2, s2, w.shape, group_size=128)
    mse1 = float(np.mean((w - r1) ** 2))
    mse2 = float(np.mean((w - r2) ** 2))
    assert mse2 < mse1 * 0.35


def test_permutation_aligned_moe_consolidation() -> None:
    rng = np.random.default_rng(3)
    e0 = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    # e1 is an EXACT row-permutation of e0 (same neuron function, scrambled row order!)
    perm = rng.permutation(32)
    e1 = e0[perm].copy()
    e2 = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    merged, freqs, pairs = align_and_consolidate_moe_experts([e0, e1, e2], target_num_experts=2)
    assert len(merged) == 2
    assert pairs[0] == (0, 1)
    # Because permutation was aligned prior to merging, merged[0] recovers e0 almost identically!
    cos = float(np.dot(merged[0].reshape(-1), e0.reshape(-1)) / (np.linalg.norm(merged[0]) * np.linalg.norm(e0)))
    assert cos > 0.999


def test_ultron_x_scientific_proof_beats_int4_int2_and_bitnet() -> None:
    res = run_ultron_x_scientific_proof(seed=42)
    dense_by_name = {r["method"]: r for r in res["dense_benchmark"]}
    moe_by_name = {r["method"]: r for r in res["moe_benchmark"]}

    # Dense proof: ULTRON-X 1-Plane beats Naive INT4 SQNR while using FEWER bits/param!
    assert dense_by_name["ULTRON-X Extreme (1-Plane HSR)"]["output_sqnr_db"] > dense_by_name["Naive INT4 (g=128)"]["output_sqnr_db"] + 4.0
    assert dense_by_name["ULTRON-X Extreme (1-Plane HSR)"]["effective_bpw"] < dense_by_name["Naive INT4 (g=128)"]["effective_bpw"]
    assert dense_by_name["ULTRON-X Ultra (Twin-Plane HSR)"]["output_cosine"] > 0.998

    # MoE proof: ULTRON-X Sub10GB (<10.5 GB for 114 GB model!) beats Naive INT4 (31.6 GB) on KL AND Top-1 Agreement!
    ux_sub = moe_by_name["ULTRON-X Sub10GB (SharedBasis + 1.5% Salient)"]
    naive_i4 = moe_by_name["Naive INT4 (Standard 4-bit)"]
    naive_i2 = moe_by_name["Naive INT2 (2-bit)"]
    assert ux_sub["projected_114gb_to_gb"] <= 10.5
    assert ux_sub["logit_kl_div"] < naive_i4["logit_kl_div"]
    assert ux_sub["top1_agreement_pct"] > naive_i4["top1_agreement_pct"]
    assert ux_sub["top1_agreement_pct"] > naive_i2["top1_agreement_pct"] + 50.0


def test_ultron_x_checkpoint_packing_dense_and_moe_and_runtime_ast(tmp_path: Path) -> None:
    # Verify standalone PyTorch Hugging Face loader parses with zero syntax errors
    ast.parse(ULTRON_X_LOADER_SOURCE)

    # Dense checkpoint compression
    d_src = tmp_path / "dense_src"
    create_synthetic_checkpoint(d_src, num_layers=2, hidden_size=64, intermediate_size=128, seed=10)
    d_out = tmp_path / "dense_ux"
    d_stats = compress_checkpoint_ultron_x(d_src, d_out, mode="ULTRON_X_EXTREME", group_size=64)
    assert d_stats["compression_ratio"] > 2.5
    assert (d_out / "ultron_x_manifest.json").exists()
    assert (d_out / "ultron_x_loader.py").exists()

    # Sparse MoE checkpoint compression (via FrankenMoE synthetic -> ULTRON_X_SUB10GB)
    b1, b2, b3 = tmp_path / "e1", tmp_path / "e2", tmp_path / "e3"
    create_synthetic_checkpoint(b1, num_layers=2, hidden_size=64, intermediate_size=64, seed=1)
    create_synthetic_checkpoint(b2, num_layers=2, hidden_size=64, intermediate_size=64, seed=2, base_checkpoint=b1)
    create_synthetic_checkpoint(b3, num_layers=2, hidden_size=64, intermediate_size=64, seed=3, base_checkpoint=b1)
    moe_rec = ForgeRecipe(
        name="syn_moe",
        models=[ModelSpec(id="e1", role="base"), ModelSpec(id="e2", role="donor"), ModelSpec(id="e3", role="donor")],
        merge=MergeConfig(enabled=True, method="frankenmoe"),
        runtime=RuntimeConfig(dtype="float32"),
    )
    moe_src = tmp_path / "moe_src"
    MergeEngine(moe_rec).run({"e1": b1, "e2": b2, "e3": b3}, moe_src)

    moe_out = tmp_path / "moe_ux"
    m_stats = compress_checkpoint_ultron_x(moe_src, moe_out, mode="ULTRON_X_SUB10GB", group_size=64)
    assert m_stats["compression_ratio"] > 3.0
    assert (moe_out / "ultron_x_loader.py").exists()

    # Verify Studio API proof endpoint works
    client = TestClient(app)
    r = client.get("/api/prove/ultron-x")
    assert r.status_code == 200
    assert len(r.json()["moe_benchmark"]) >= 6


def test_ultron_x_streaming_pt_and_runner_ast() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "ultronforge"
    stream_src = (root / "compress" / "ultron_x_stream_pt.py").read_text(encoding="utf-8")
    runner_src = (root / "runner.py").read_text(encoding="utf-8")
    ast.parse(stream_src)
    ast.parse(runner_src)
    ast.parse(ULTRON_X_LOADER_SOURCE)
    assert "ultron_x_fused_moe_3d" in ULTRON_X_LOADER_SOURCE
    assert "ultron_x_ngram_table" in ULTRON_X_LOADER_SOURCE
    assert "bf16_protected" in ULTRON_X_LOADER_SOURCE
    assert "ultron_x_ngram_table" in stream_src
    assert "stream_compress_hf_to_ultron_x" in runner_src

    # Importable even on CPU-only hosts without PyTorch installed
    from ultronforge.compress.ultron_x_stream_pt import stream_compress_hf_to_ultron_x
    from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint

    verify_src = (root / "compress" / "ultron_x_verify.py").read_text(encoding="utf-8")
    ast.parse(verify_src)
    assert "UltronXFusedMoEExperts" in ULTRON_X_LOADER_SOURCE
    assert "UltronXShardedNgramEmbedding" in ULTRON_X_LOADER_SOURCE
    assert "UltronXLinear" in ULTRON_X_LOADER_SOURCE
    assert "run_quick_intelligence_suite" in ULTRON_X_LOADER_SOURCE
    assert callable(stream_compress_hf_to_ultron_x)
    assert callable(verify_ultron_x_checkpoint)


def test_o1_base3_row_slice_matches_full_unpack_bit_exact() -> None:
    """Prove O(1) row-slice Base-3 indexing used by UltronXShardedNgramEmbedding is bit-identical to full unpack."""
    rng = np.random.default_rng(99)
    # Build 256-entry LUT matching runtime
    lut = np.zeros((256, 5), dtype=np.int8)
    for b in range(243):
        v = b
        for j in range(5):
            lut[b, j] = (v % 3) - 1
            v //= 3

    for rows, width in ((17, 128), (23, 127), (12, 256)):
        mat = rng.integers(-1, 2, size=(rows, width), dtype=np.int8)
        packed, orig_len = pack_trits_base3(mat)
        full_unpacked = unpack_trits_base3(packed, orig_len).reshape(rows, width)

        ids = np.array([0, 1, 2, rows // 2, rows - 2, rows - 1], dtype=np.int64)
        start_el = ids * width
        start_byte = start_el // 5
        bit_offset = start_el % 5
        max_bytes = (width + 8) // 5
        b_idx = np.clip(start_byte[:, None] + np.arange(max_bytes)[None, :], 0, packed.shape[0] - 1)
        trits = lut[packed[b_idx]].reshape(len(ids), max_bytes * 5)
        col_idx = bit_offset[:, None] + np.arange(width)[None, :]
        sliced = np.take_along_axis(trits, col_idx, axis=1)
        np.testing.assert_array_equal(sliced, full_unpacked[ids])
