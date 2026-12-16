"""Unit & runtime integrity tests for ULTRON-X streaming engine, Base-3 O(1) indexing, and standalone loader."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from ultronforge.compress.ultron_x_runtime import ULTRON_X_LOADER_SOURCE


def _pack_trits_base3_np(trits: np.ndarray) -> tuple[np.ndarray, int]:
    flat = trits.reshape(-1).astype(np.int8)
    orig_len = int(flat.size)
    pad = (-orig_len) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])
    groups = (flat.reshape(-1, 5).astype(np.int32) + 1)
    weights = np.array([1, 3, 9, 27, 81], dtype=np.int32)
    packed = (groups * weights[None, :]).sum(axis=1).astype(np.uint8)
    return packed, orig_len


def _unpack_trits_base3_np(packed: np.ndarray, orig_len: int) -> np.ndarray:
    lut = np.zeros((256, 5), dtype=np.int8)
    for b in range(243):
        v = b
        for j in range(5):
            lut[b, j] = (v % 3) - 1
            v //= 3
    return lut[packed].reshape(-1)[:orig_len]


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
    lut = np.zeros((256, 5), dtype=np.int8)
    for b in range(243):
        v = b
        for j in range(5):
            lut[b, j] = (v % 3) - 1
            v //= 3

    for rows, width in ((17, 128), (23, 127), (12, 256)):
        mat = rng.integers(-1, 2, size=(rows, width), dtype=np.int8)
        packed, orig_len = _pack_trits_base3_np(mat)
        assert packed.nbytes == (rows * width + 4) // 5
        full_unpacked = _unpack_trits_base3_np(packed, orig_len).reshape(rows, width)
        np.testing.assert_array_equal(full_unpacked, mat)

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
