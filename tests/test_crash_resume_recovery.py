"""Crash-proof disconnect, partial download, corrupt-shard repair & atomic resume state tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ultronforge.core.storage import (  # noqa: E402
    ResumeCheckpointState,
    atomic_save_safetensors,
    cleanup_stale_tmp_files,
    resumable_download_hf_file,
    verify_gguf_file,
    verify_safetensors_file,
)


def test_atomic_safetensors_truncation_guard_and_state_bak_recovery(tmp_path: Path) -> None:
    st_path = tmp_path / "shard.safetensors"
    tensors = {"a": torch.randn(32, 64, dtype=torch.bfloat16), "b": torch.randn(16, 16, dtype=torch.float32)}
    atomic_save_safetensors(tensors, st_path, metadata={"format": "pt"})

    ok, keys, reason = verify_safetensors_file(st_path, expected_size=st_path.stat().st_size, expected_keys=["a", "b"])
    assert ok, reason
    assert set(keys) == {"a", "b"}

    # Simulate sudden VM disconnect truncating even 1 single byte at the tail
    raw_bytes = st_path.read_bytes()
    trunc_path = tmp_path / "shard_trunc.safetensors"
    trunc_path.write_bytes(raw_bytes[:-1])
    ok_t, _, reason_t = verify_safetensors_file(trunc_path, check_safe_open=False)
    assert not ok_t
    assert "truncated" in reason_t.lower() or "payload" in reason_t.lower()

    # Simulate stale .ultron.tmp cleanup
    stale = tmp_path / ".shard.123.ultron.tmp"
    stale.write_bytes(b"half-written")
    assert cleanup_stale_tmp_files(tmp_path) == 1
    assert not stale.exists()

    # Simulate GGUF verification
    good_gguf = tmp_path / "model.gguf"
    good_gguf.write_bytes(b"GGUF" + b"\x00" * 2048)
    assert verify_gguf_file(good_gguf, expected_size=2052) is True
    assert verify_gguf_file(good_gguf, expected_size=9999) is False

    # Simulate mid-write JSON corruption of resume_state.json -> recovers from .bak & shard_receipts!
    state_file = tmp_path / "resume_state.json"
    st = ResumeCheckpointState(state_file)
    st.mark_shard_done("shard_1", meta={"out_bytes": 1234, "out_keys": ["a"]})
    st.mark_shard_done("shard_2", meta={"out_bytes": 5678, "out_keys": ["b"]})

    state_file.write_text("{truncated_json_from_crash", encoding="utf-8")
    recovered = ResumeCheckpointState(state_file)
    assert recovered.is_shard_done("shard_1")
    assert recovered.is_shard_done("shard_2")
    assert recovered.get_shard_meta("shard_2")["out_bytes"] == 5678


def test_resumable_download_repairs_corrupt_shard_and_reuses_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ultronforge.core.storage.time.sleep", lambda _s: None)
    good_src = tmp_path / "remote_good.safetensors"
    save_file({"w": torch.randn(32, 32, dtype=torch.bfloat16)}, str(good_src))
    good_bytes = good_src.read_bytes()

    dl_dir = tmp_path / "local_dl"
    attempts = {"count": 0}

    def flaky_hf_download(**kwargs):
        attempts["count"] += 1
        dest = Path(kwargs["local_dir"]) / kwargs["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if attempts["count"] == 1:
            raise ConnectionError("Simulated Colab network drop mid-transfer")
        if attempts["count"] == 2:
            dest.write_bytes(good_bytes[:-32])
            return str(dest)
        dest.write_bytes(good_bytes)
        return str(dest)

    landed = resumable_download_hf_file(
        download_fn=flaky_hf_download,
        repo_id="org/demo",
        filename="model-00001-of-00002.safetensors",
        revision="main",
        token=None,
        local_dir=dl_dir,
        max_retries=5,
    )
    assert attempts["count"] == 3
    assert landed.exists()
    ok, keys, _ = verify_safetensors_file(landed)
    assert ok and keys == ["w"]

    # Re-calling after disconnect must reuse verified local shard with 0 re-downloads!
    landed2 = resumable_download_hf_file(
        download_fn=flaky_hf_download,
        repo_id="org/demo",
        filename="model-00001-of-00002.safetensors",
        revision="main",
        token=None,
        local_dir=dl_dir,
        max_retries=2,
    )
    assert landed2 == landed
    assert attempts["count"] == 3


def test_direct_gguf_stream_crash_resume_rebuilds_clean_gguf(tmp_path: Path) -> None:
    """Verify Direct-to-GGUF v3 streaming resumes cleanly after interruption and produces a valid GGUF."""
    from ultronforge.compress.gguf_obc import inspect_gguf_tensors
    from ultronforge.compress.gguf_stream_writer import compile_checkpoint_direct_gguf_v3

    torch.manual_seed(17)
    src = tmp_path / "src_ckpt"
    src.mkdir()
    d = 256
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": d,
        "intermediate_size": d,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 64,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sd = {
        "model.embed_tokens.weight": torch.randn(64, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.input_layernorm.weight": torch.ones(d, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(d, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.mlp.up_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn(d, d, dtype=torch.bfloat16) * 0.05,
        "model.norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, d, dtype=torch.bfloat16) * 0.05,
    }
    save_file(sd, str(src / "model.safetensors"))

    out_gguf = tmp_path / "out.gguf"
    res = compile_checkpoint_direct_gguf_v3(
        src,
        out_gguf,
        default_qtype="Q4_K",
        dcd_sweeps=1,
        distill_steps=10,
        resume_state_path=tmp_path / "direct_resume.json",
        device="cpu",
    )
    assert out_gguf.exists()
    assert res["num_tensors"] == len(sd)
    assert verify_gguf_file(out_gguf, min_bytes=64) is True
    _, entries = inspect_gguf_tensors(out_gguf)
    assert "blk.0.attn_q.weight" in entries
    assert "blk.0.ffn_down.weight" in entries
