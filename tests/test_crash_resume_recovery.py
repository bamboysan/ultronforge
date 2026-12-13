"""Crash-proof disconnect, partial download, corrupt-shard repair & 2D MoE resume tests."""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ultronforge.compress.ultron_x_stream_pt import stream_compress_hf_to_ultron_x  # noqa: E402
from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint  # noqa: E402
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
    assert verify_gguf_file(good_gguf, expected_size=2052)
    assert not verify_gguf_file(good_gguf, expected_size=9999)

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
            # Land a truncated/corrupt safetensors shard (missing last 32 bytes!)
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

    # Re-calling after disconnect during compression must reuse verified local shard with 0 re-downloads!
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
    assert attempts["count"] == 3  # 0 extra download calls!


def test_ultron_x_anti_skip_repairs_corrupt_shard_and_reconstructs_manifest(tmp_path: Path) -> None:
    torch.manual_seed(7)
    src_dir = tmp_path / "src_ckpt"
    src_dir.mkdir()

    s1 = {
        "model.embed_tokens.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
    }
    s2 = {
        "model.layers.1.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
        "model.layers.1.mlp.experts.gate_up_proj": torch.randn(8, 128, 128, dtype=torch.bfloat16),
    }
    s3 = {
        "model.layers.2.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 128, dtype=torch.bfloat16),
    }
    save_file(s1, str(src_dir / "model-00001-of-00003.safetensors"))
    save_file(s2, str(src_dir / "model-00002-of-00003.safetensors"))
    save_file(s3, str(src_dir / "model-00003-of-00003.safetensors"))
    wmap = {}
    for sname, d in [
        ("model-00001-of-00003.safetensors", s1),
        ("model-00002-of-00003.safetensors", s2),
        ("model-00003-of-00003.safetensors", s3),
    ]:
        for k in d:
            wmap[k] = sname
    widx = {"metadata": {"total_size": 1024}, "weight_map": wmap}
    raw_cfg = {"model_type": "qwen4_moe_text", "architectures": ["Qwen4MoeForCausalLM"], "num_hidden_layers": 3}
    (src_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(widx), encoding="utf-8")

    active_root = tmp_path / "work"
    staging_dir = active_root / "publish_staging_ultron_x_hyper"
    state = ResumeCheckpointState(active_root / "resume_state.json")

    # Run 1: Complete all 3 shards cleanly
    stream_compress_hf_to_ultron_x(
        repo_id="local/demo",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=widx,
        source_dir=src_dir,
        active_root=active_root,
        staging_dir=staging_dir,
        state=state,
        mode="ULTRON_X_HYPER",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, *a, **k: fn(*a, **k),
        purge_blob_fn=lambda p: None,
    )

    # Sabotage: simulate Colab disconnect corrupting Shard 2, truncating manifest, and losing Shard 3!
    sf2 = staging_dir / "model-00002-of-00003.safetensors"
    sf2.write_bytes(sf2.read_bytes()[: len(sf2.read_bytes()) // 2])
    (staging_dir / "model-00003-of-00003.safetensors").unlink()
    (staging_dir / "ultron_x_manifest.json").write_text("{corrupt", encoding="utf-8")
    (staging_dir / ".halfway.ultron.tmp").write_bytes(b"stale")

    # Run 2 (fresh ResumeCheckpointState like Colab reconnect):
    # Shard 1 verified & reused, Shard 2 REPAIRED (never skipped!), Shard 3 rebuilt, manifest 100% restored!
    state2 = ResumeCheckpointState(active_root / "resume_state.json")
    res2 = stream_compress_hf_to_ultron_x(
        repo_id="local/demo",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=widx,
        source_dir=src_dir,
        active_root=active_root,
        staging_dir=staging_dir,
        state=state2,
        mode="ULTRON_X_HYPER",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=lambda fn, *a, **k: fn(*a, **k),
        purge_blob_fn=lambda p: None,
    )
    assert res2["format"] == "ULTRON_X_HYPER"
    assert not (staging_dir / ".halfway.ultron.tmp").exists()

    # Verify EVERY shard and manifest entry is 100% intact
    for sname in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"):
        ok_s, _, why_s = verify_safetensors_file(staging_dir / sname)
        assert ok_s, f"{sname} failed verification: {why_s}"

    manifest = json.loads((staging_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    for expected_k in list(s1.keys()) + list(s2.keys()) + list(s3.keys()):
        assert expected_k in manifest, f"Manifest missing key after crash recovery: {expected_k}"

    audit = verify_ultron_x_checkpoint(src_dir, staging_dir, max_tensors_per_codec=8)
    assert audit["verdict"] == "PASS"
    assert audit["codecs"]["bf16_protected"]["mean_output_cosine"] >= 0.9999


def test_cross_shard_2d_moe_survives_mid_group_disconnect_without_losing_experts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disconnect right after Shard 1 (experts 0..3) BEFORE Shard 2 (experts 4..7) must preserve all 8 experts!"""
    monkeypatch.setattr("ultronforge.core.storage.time.sleep", lambda _s: None)
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: kw  # type: ignore[attr-defined]
    fake_hf.snapshot_download = lambda **kw: kw  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    torch.manual_seed(11)
    remote_repo = tmp_path / "remote_2d_moe"
    remote_repo.mkdir()

    base_w = torch.randn(64, 64, dtype=torch.bfloat16)
    s1 = {"model.embed_tokens.weight": torch.randn(32, 64, dtype=torch.bfloat16)}
    s2 = {"lm_head.weight": torch.randn(32, 64, dtype=torch.bfloat16)}
    for ei in range(4):
        s1[f"model.layers.0.mlp.experts.{ei}.gate_proj.weight"] = (base_w + 0.05 * torch.randn(64, 64)).to(torch.bfloat16)
    for ei in range(4, 8):
        s2[f"model.layers.0.mlp.experts.{ei}.gate_proj.weight"] = (base_w + 0.05 * torch.randn(64, 64)).to(torch.bfloat16)

    save_file(s1, str(remote_repo / "model-00001-of-00002.safetensors"))
    save_file(s2, str(remote_repo / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    widx = {"metadata": {"total_size": 1024}, "weight_map": wmap}
    raw_cfg = {"model_type": "mixtral", "architectures": ["MixtralForCausalLM"], "num_local_experts": 8}
    (remote_repo / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    (remote_repo / "model.safetensors.index.json").write_text(json.dumps(widx), encoding="utf-8")

    active_root = tmp_path / "drive_vault"
    staging_dir = active_root / "publish_staging_ultron_x_hyper"
    downloaded_shards: list[str] = []
    fail_on_shard2 = {"enabled": True}

    def fake_download_retry(fn, *args, **kwargs):
        fname = kwargs.get("filename")
        if fname is None:
            # snapshot_download for metadata
            ld = Path(kwargs["local_dir"])
            ld.mkdir(parents=True, exist_ok=True)
            shutil.copy2(remote_repo / "config.json", ld / "config.json")
            return str(ld)
        if fname == "model-00002-of-00002.safetensors" and fail_on_shard2["enabled"]:
            raise RuntimeError("Simulated Colab Disconnect right on Shard 2!")
        downloaded_shards.append(fname)
        dest = Path(kwargs["local_dir"]) / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote_repo / fname, dest)
        return str(dest)

    # Run 1: Shard 1 succeeds & commits pending experts 0..3 to disk; Shard 2 disconnects!
    state1 = ResumeCheckpointState(active_root / "resume_state.json")
    with pytest.raises(RuntimeError, match="Simulated Colab Disconnect"):
        stream_compress_hf_to_ultron_x(
            repo_id="org/mixtral-demo",
            revision="main",
            raw_cfg=raw_cfg,
            weight_index=widx,
            source_dir=None,
            active_root=active_root,
            staging_dir=staging_dir,
            state=state1,
            mode="ULTRON_X_HYPER",
            group_size=64,
            token=None,
            device="cpu",
            download_retry_fn=fake_download_retry,
            purge_blob_fn=lambda p: p.unlink() if p.exists() else None,
        )
    assert downloaded_shards == ["model-00001-of-00002.safetensors"]

    # Run 2 (Simulated Reconnect — fresh RAM, fresh ResumeCheckpointState!):
    # Shard 1 MUST NOT be re-downloaded; experts 0..3 reload from disk & merge with experts 4..7!
    fail_on_shard2["enabled"] = False
    state2 = ResumeCheckpointState(active_root / "resume_state.json")
    stream_compress_hf_to_ultron_x(
        repo_id="org/mixtral-demo",
        revision="main",
        raw_cfg=raw_cfg,
        weight_index=widx,
        source_dir=None,
        active_root=active_root,
        staging_dir=staging_dir,
        state=state2,
        mode="ULTRON_X_HYPER",
        group_size=64,
        token=None,
        device="cpu",
        download_retry_fn=fake_download_retry,
        purge_blob_fn=lambda p: p.unlink() if p.exists() else None,
    )
    assert downloaded_shards == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]

    manifest = json.loads((staging_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    gmeta = manifest["model.layers.0.mlp.experts.*.gate_proj.weight"]
    assert gmeta["codec"] == "ultron_x_deltamoE_2d"
    assert gmeta["expert_indices"] == list(range(8))
    assert not (active_root / "_pending_2d_ultron_x_hyper").exists()

    # Check staging_dir is clean (only model files, zero internal checkpoint dirs)
    assert not (staging_dir / "shard_receipts").exists()
    with safe_open(str(staging_dir / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f2:
        assert any("ux_grp.gate_proj" in k for k in f2.keys())

    # Verify Colab notebooks enable persistent Google Drive vault & serve cache option
    nb_main = (ROOT / "notebooks" / "run_ultronforge_colab.ipynb").read_text(encoding="utf-8")
    nb_serve = (ROOT / "notebooks" / "serve_ultronforge_colab.ipynb").read_text(encoding="utf-8")
    assert "MOUNT_EXTERNAL_STORAGE = True" in nb_main
    assert "Zero-Loss Disconnect & Auto-Resume" in nb_main
    assert "MOUNT_GOOGLE_DRIVE_CACHE" in nb_serve
