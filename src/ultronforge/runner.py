"""UltronForge Production 1-Input -> 1-Output Compression Runner (Local & Cloud/Colab GPU).

Usage (locally or inside Google Colab after cloning the private GitHub repo):
    python -m ultronforge.runner --recipe recipes/my_model.yaml
    python -m ultronforge.runner --input "https://huggingface.co/org/model" --format Q4_K_M --push-to-hub user/repo
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ultronforge.arch.introspector import analyze_config_and_index
from ultronforge.arch.resolver import resolve_model_input
from ultronforge.compress.calibration import BALANCED_CALIBRATION_CORPUS
from ultronforge.config import (
    ForgeRecipe,
    ModelSourceSpec,
    PublishConfig,
    QuantizationConfig,
    StorageConfig,
)
from ultronforge.core.storage import (
    ResumeCheckpointState,
    atomic_save_safetensors,
    atomic_write_json,
    cleanup_stale_tmp_files,
    copy_checkpoint_metadata,
    gguf_has_tensor_name,
    probe_free_disk_gb,
    resumable_download_hf_file,
    verify_gguf_file,
    verify_safetensors_file,
)
from ultronforge.hub.publisher import write_publish_bundle_metadata


def _purge_file_and_blob(path: Path) -> None:
    """Remove BOTH the symlink/file AND its resolved Hugging Face cache blob to prevent disk exhaustion."""
    try:
        real_target = path.resolve()
    except Exception:
        real_target = None
    for cand in (path, real_target):
        if cand is not None and cand.exists() and cand.is_file():
            try:
                cand.unlink()
            except Exception:
                pass


def _run_live_cmd(
    cmd: list[str] | str,
    *,
    check: bool = True,
    extra_env: Optional[dict[str, str]] = None,
) -> int:
    """Run an external command without shell=True while streaming stdout/stderr live line-by-line."""
    argv = list(cmd) if isinstance(cmd, (list, tuple)) else shlex.split(str(cmd))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, argv)
    return rc


def _checkpoint_has_custom_code(src_dir: Path) -> bool:
    for cfg_name in ("config.json", "tokenizer_config.json"):
        cp = src_dir / cfg_name
        if cp.exists():
            try:
                if '"auto_map"' in cp.read_text(encoding="utf-8", errors="ignore"):
                    return True
            except OSError:
                pass
    return any(src_dir.glob("*.py"))


def _run_convert_hf_to_gguf(
    llama_dir: Path,
    src_dir: Path,
    outfile: Path,
    outtype: str,
    *,
    trust_remote_code: bool = False,
) -> None:
    """Run `llama.cpp/convert_hf_to_gguf.py` cleanly while strictly respecting opt-in `trust_remote_code`."""
    conv_script = llama_dir / "convert_hf_to_gguf.py"
    if not trust_remote_code:
        rc = _run_live_cmd(
            [sys.executable, str(conv_script), str(src_dir), "--outfile", str(outfile), "--outtype", str(outtype)],
            check=False,
        )
        if rc == 0:
            return
        if _checkpoint_has_custom_code(src_dir):
            raise PermissionError(
                f"Checkpoint '{src_dir.name}' contains custom Python/auto_map code that failed to convert with "
                "trust_remote_code=False. Inspect the checkpoint code first and re-run with explicit "
                "--trust-remote-code (TRUST_REMOTE_CODE=True) only if you trust the model author."
            )
        raise subprocess.CalledProcessError(rc, [sys.executable, str(conv_script)])

    def _build_shim(*, allow_fast_tok_fallback: bool, force_fast_tok: bool) -> str:
        norm_tok_code = (
            "def _normalize_tok(_tok):\n"
            "    if _tok is not None and not hasattr(_tok, 'vocab') and hasattr(_tok, 'get_vocab'):\n"
            "        try:\n"
            "            setattr(type(_tok), 'vocab', property(lambda self: self.get_vocab()))\n"
            "        except Exception:\n"
            "            try:\n"
            "                _tok.vocab = _tok.get_vocab()\n"
            "            except Exception:\n"
            "                pass\n"
            "    return _tok\n"
            "def _load_fast_tok(_src_p):\n"
            "    from transformers import PreTrainedTokenizerFast\n"
            "    for _cand in (_src_p, os.path.join(_src_p, 'tokenizer-compat')):\n"
            "        if _cand and os.path.isfile(os.path.join(_cand, 'tokenizer.json')):\n"
            "            return _normalize_tok(PreTrainedTokenizerFast.from_pretrained(_cand))\n"
            "    return None\n"
        )
        force_code = (
            "                    if _cname == 'AutoTokenizer' and args:\n"
            "                        _ft = _load_fast_tok(str(args[0]))\n"
            "                        if _ft is not None:\n"
            "                            return _ft\n"
            if force_fast_tok
            else ""
        )
        fb_code = (
            "                    except (ImportError, AttributeError):\n"
            "                        if _cname == 'AutoTokenizer' and args:\n"
            "                            _ft = _load_fast_tok(str(args[0]))\n"
            "                            if _ft is not None:\n"
            "                                return _ft\n"
            "                        raise\n"
            if allow_fast_tok_fallback
            else "                    except Exception:\n                        raise\n"
        )
        return (
            "import os, runpy, sys\n"
            + norm_tok_code
            + "try:\n"
            "    import transformers\n"
            "    import transformers.dynamic_module_utils as _dmu\n"
            "    _orig_resolve = getattr(_dmu, 'resolve_trust_remote_code', None)\n"
            "    if _orig_resolve is not None:\n"
            "        def _patched_resolve(trust_remote_code, *args, **kwargs):\n"
            "            return True if trust_remote_code is None else _orig_resolve(trust_remote_code, *args, **kwargs)\n"
            "        _dmu.resolve_trust_remote_code = _patched_resolve\n"
            "        for _mod_name in (\n"
            "            'transformers.models.auto.tokenization_auto',\n"
            "            'transformers.models.auto.configuration_auto',\n"
            "            'transformers.models.auto.processing_auto',\n"
            "        ):\n"
            "            try:\n"
            "                _m = __import__(_mod_name, fromlist=['resolve_trust_remote_code'])\n"
            "                if hasattr(_m, 'resolve_trust_remote_code'):\n"
            "                    setattr(_m, 'resolve_trust_remote_code', _patched_resolve)\n"
            "            except Exception:\n"
            "                pass\n"
            "    for _cls_name in ('AutoTokenizer', 'AutoConfig', 'AutoProcessor'):\n"
            "        _cls = getattr(transformers, _cls_name, None)\n"
            "        if _cls is not None and hasattr(_cls, 'from_pretrained'):\n"
            "            _orig_fp = _cls.from_pretrained.__func__\n"
            "            def _make_wrap(_fn, _cname=_cls_name):\n"
            "                @classmethod\n"
            "                def _wrapped(cls, *args, **kwargs):\n"
            "                    if kwargs.get('trust_remote_code') is None:\n"
            "                        kwargs['trust_remote_code'] = True\n"
            + force_code
            + "                    try:\n"
            "                        _res = _fn(cls, *args, **kwargs)\n"
            "                        return _normalize_tok(_res) if _cname == 'AutoTokenizer' else _res\n"
            + fb_code
            + "                return _wrapped\n"
            "            _cls.from_pretrained = _make_wrap(_orig_fp)\n"
            "except Exception:\n"
            "    pass\n"
            "script = sys.argv[1]\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(script)))\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )

    print(
        "[GGUF] Opt-in trust_remote_code=True active -> enabling non-interactive shim for convert_hf_to_gguf.py...",
        flush=True,
    )
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    force_fast_next = False

    for attempt in range(2):
        use_fast_fb = attempt >= 1
        cmd_list = [
            sys.executable,
            "-c",
            _build_shim(allow_fast_tok_fallback=use_fast_fb, force_fast_tok=force_fast_next),
            str(conv_script),
            str(src_dir),
            "--outfile",
            str(outfile),
            "--outtype",
            str(outtype),
        ]
        proc = subprocess.Popen(
            cmd_list,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        tail_buf: list[str] = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail_buf.append(line)
            if len(tail_buf) > 120:
                tail_buf.pop(0)
        rc = proc.wait()
        if rc == 0:
            return

        joined = "".join(tail_buf)
        is_tok_attr_err = (
            ("AttributeError" in joined or "has no attribute" in joined)
            and any(mk in joined for mk in ("get_vocab_base", "set_vocab", "Tokenizer", "tokenizer"))
        )
        if attempt < 1 and ("ImportError" in joined or "ModuleNotFoundError" in joined or is_tok_attr_err):
            if is_tok_attr_err:
                force_fast_next = True
            print(
                "[GGUF] Retrying convert_hf_to_gguf.py with PreTrainedTokenizerFast fallback "
                "(auto-installing arbitrary PyPI packages from checkpoint errors is disabled for security)...",
                flush=True,
            )
            if outfile.exists():
                try:
                    outfile.unlink()
                except OSError:
                    pass
            continue
        raise subprocess.CalledProcessError(rc, cmd_list)


def _download_with_retry(fn: Any, *args: Any, max_retries: int = 5, **kwargs: Any) -> Any:
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait_s = min(30, 3 * attempt)
            print(f"  [Retry {attempt}/{max_retries}] Download interrupted ({exc}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)


def _make_stage_report(
    *,
    enabled: bool,
    applied: bool,
    reason: str,
    error: Optional[str] = None,
    patched_tensors: int = 0,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a structured, non-silent Fase 2 (BRECQ) or Fase 4 (JSD) telemetry dict."""
    report: dict[str, Any] = {
        "enabled": bool(enabled),
        "applied": bool(applied),
        "reason": str(reason),
        "error": str(error) if error is not None else None,
        "patched_tensors": int(patched_tensors),
    }
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k not in report:
                report[k] = v
    return report


def _normalize_stage_report(
    raw: Any,
    *,
    enabled: bool,
    default_reason: str,
) -> dict[str, Any]:
    """Ensure persisted Fase 2 / Fase 4 stage telemetry always contains structured status fields."""
    if not isinstance(raw, dict) or not raw:
        return _make_stage_report(enabled=enabled, applied=False, reason=default_reason)
    patched = int(raw.get("patched_tensors", 0) or 0)
    applied = bool(raw["applied"]) if "applied" in raw else (patched > 0)
    err = raw.get("error")
    reason = str(raw.get("reason") or ("patched" if applied else default_reason))
    return _make_stage_report(
        enabled=bool(raw.get("enabled", enabled)),
        applied=applied,
        reason=reason,
        error=str(err) if err is not None else None,
        patched_tensors=patched,
        extra=raw,
    )


def _dequant_fp8_torch(w: Any, scale_inv: Any) -> Any:
    wf = w.float()
    sf = scale_inv.float()
    if sf.ndim == 0 or sf.numel() == 1:
        return wf * sf.reshape(-1)[0]
    if wf.ndim == 3:
        if sf.ndim == 1 and sf.shape[0] == wf.shape[0]:
            return wf * sf.reshape(-1, 1, 1)
        if sf.ndim == 3:
            _, r, c = wf.shape
            _, sr, sc = sf.shape
            bh, bw = max(1, math.ceil(r / sr)), max(1, math.ceil(c / sc))
            return wf * sf.repeat_interleave(bh, dim=1).repeat_interleave(bw, dim=2)[:, :r, :c]
    r, c = wf.shape
    sr, sc = sf.shape
    bh, bw = max(1, math.ceil(r / sr)), max(1, math.ceil(c / sc))
    return wf * sf.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:r, :c]


def run_compression_pipeline(
    recipe: ForgeRecipe,
    *,
    hf_token: Optional[str] = None,
    hessian_file: Optional[str | Path] = None,
    auto_hessian_calib: bool = False,
    hessian_samples: int = 16,
) -> dict[str, Any]:
    """Execute the 1-Input -> 1-Output GGUF / FP8 quantization & Hugging Face Hub publishing pipeline."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch
    from huggingface_hub import HfApi, hf_hub_download, login, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)

    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device == "cuda" else 0.0
    bf16_ok = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    runtime_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if device == "cuda" else torch.float32)

    src_spec = recipe.get_primary_source()
    resolved = resolve_model_input(src_spec.input, allow_network_search=True)
    repo_id = resolved.repo_or_path
    revision = src_spec.revision if resolved.revision == "main" else resolved.revision
    trust_rc = bool(src_spec.trust_remote_code)

    # Strict 1-Output Target Format (follows user input tag automatically when `AUTO`)
    qcfg = recipe.compress.quantization
    target_fmt = qcfg.resolved_single_format()
    if target_fmt == "AUTO":
        target_fmt = resolved.inferred_target_format or "Q4_K_M"

    print(f"[UltronForge] Runtime: {device.upper()} ({vram_gb:.1f} GB VRAM, BF16={bf16_ok})", flush=True)
    print(f"[UltronForge] Source : {src_spec.input} -> {repo_id}", flush=True)
    print(f"[UltronForge] Output : 1x '{target_fmt}' (1-to-1 Architecture Mirror)", flush=True)

    # Setup initial workspace & fast local HF metadata cache (keep HF_HOME on local NVMe, never Drive FUSE!)
    local_base = Path("/content/ultron_work") if Path("/content").exists() else Path(recipe.storage.workspace_dir)
    local_base.mkdir(parents=True, exist_ok=True)
    ext_mount = Path(recipe.storage.external_mount_path)
    req_storage = recipe.storage.mode
    ext_mounted = ext_mount.parent.exists()
    os.environ["HF_HOME"] = str(local_base / "_hf_cache")

    # Introspect config & index BEFORE committing storage placement or downloading weights
    source_dir: Optional[Path] = None
    weight_index: Optional[dict[str, Any]] = None
    if resolved.source_kind == "local":
        source_dir = Path(repo_id)
        raw_cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8")) if (source_dir / "config.json").exists() else {}
        idx_p = source_dir / "model.safetensors.index.json"
        if idx_p.exists():
            weight_index = json.loads(idx_p.read_text(encoding="utf-8"))
    else:
        cfg_file = _download_with_retry(hf_hub_download, repo_id=repo_id, filename="config.json", revision=revision, token=token)
        raw_cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        try:
            idx_file = _download_with_retry(hf_hub_download, repo_id=repo_id, filename="model.safetensors.index.json", revision=revision, token=token)
            weight_index = json.loads(Path(idx_file).read_text(encoding="utf-8"))
        except Exception:
            weight_index = None

    profile = analyze_config_and_index(repo_id, resolved.source_kind, raw_cfg, weight_index=weight_index)
    print(
        f"[Introspect] {profile.model_type} | {'MoE ' + str(profile.num_experts) + 'E (top-' + str(profile.num_active_experts) + ')' if profile.is_moe else 'Dense'} "
        f"| {profile.attention_type} | {profile.num_layers} layers | MTP={profile.has_native_mtp} | ~{profile.source_disk_gb:.1f} GB ({profile.num_shards} shards)",
        flush=True,
    )

    # Check if an already-downloaded verified source_checkpoint exists on EITHER external Drive or local NVMe first!
    for cand_root in (ext_mount / recipe.name, local_base / recipe.name):
        cached_src = cand_root / "source_checkpoint"
        if source_dir is None and cached_src.exists() and (cached_src / "config.json").exists():
            expected_shards = sorted(set(weight_index["weight_map"].values())) if weight_index else ["model.safetensors"]
            if expected_shards and all((cached_src / sf).exists() for sf in expected_shards):
                corrupt_shards = []
                for sf in expected_shards:
                    ok_s, _, why_s = verify_safetensors_file(cached_src / sf, check_safe_open=False)
                    if not ok_s:
                        corrupt_shards.append((sf, why_s))
                if not corrupt_shards:
                    source_dir = cached_src
                    print(f"[Cache] Reusing verified local checkpoint -> {source_dir} (0 GB re-download!)", flush=True)
                    break
                for bad_sf, bad_why in corrupt_shards:
                    print(f"[Resume Guard] Removing incomplete/corrupt cached shard {bad_sf} ({bad_why}) for clean repair...", flush=True)
                    try:
                        (cached_src / bad_sf).unlink()
                    except OSError:
                        pass

    # Post-Introspection Smart Dual-Volume DiskGuard (handles 15 GB, 100 GB, 200 GB & 2 TB Drives cleanly!)
    free_local_init = probe_free_disk_gb(local_base)
    free_ext_init = 0.0
    if ext_mounted:
        try:
            free_ext_init = probe_free_disk_gb(ext_mount)
        except Exception:
            free_ext_init = 0.0

    from ultronforge.compress.gguf_knapsack import (
        is_uf_dynamic_format,
        resolve_tier_target_gb,
        resolve_uf_preset,
    )

    uf_preset = resolve_uf_preset(target_fmt)
    is_uf_dyn = is_uf_dynamic_format(target_fmt)
    if uf_preset is not None and qcfg.target_size_gb is None and qcfg.target_bpw is None:
        effective_target_gb, effective_target_bpw = None, float(uf_preset.target_bpw)
        print(
            f"[Preset] '{uf_preset.id}' active -> auto-scaled ~{uf_preset.target_bpw:.2f} bpw "
            f"(base={uf_preset.base_quant}, critical-role floors enforced, zero manual GB target required)",
            flush=True,
        )
    else:
        effective_target_gb, effective_target_bpw = resolve_tier_target_gb(
            recipe.compress.tier,
            profile.estimated_params_b,
            explicit_target_gb=qcfg.target_size_gb,
            explicit_target_bpw=qcfg.target_bpw,
        )
        if effective_target_gb is not None and qcfg.target_size_gb is None:
            print(
                f"[Tier] Compression tier '{recipe.compress.tier}' -> auto-targeting {effective_target_gb:.2f} GB "
                "(24 GB GPU fit with Q8_0 KV cache headroom)",
                flush=True,
            )

    needs_full_copy = target_fmt not in ("FP8_E4M3", "FP8_E5M2", "FULL_BF16", "FULL_FP16")
    need_src_gb = max(profile.source_disk_gb * 1.05, 2.0)
    if effective_target_gb:
        est_out_gb = float(effective_target_gb)
    elif uf_preset is not None:
        est_out_gb = max(profile.source_disk_gb * (uf_preset.target_bpw / 16.0), 1.5)
    else:
        est_out_gb = profile.source_disk_gb * 0.30
    need_out_gb = max(est_out_gb + 2.5, 4.0)
    need_inter_gb = max(profile.source_disk_gb * 0.56, 20.0) if (needs_full_copy and not qcfg.direct_gguf_streaming and target_fmt not in ("F16", "BF16")) else 0.0

    use_ext_persistent = False
    source_download_root: Path = local_base / recipe.name
    if ext_mounted and req_storage in ("external_mount_spillover", "auto"):
        if req_storage == "external_mount_spillover":
            use_ext_persistent = True
            source_download_root = (ext_mount / recipe.name) if (free_ext_init >= need_src_gb or free_local_init < need_src_gb) else (local_base / recipe.name)
        elif Path("/content").exists():
            if not needs_full_copy:
                # Zero-blob streaming formats only need output + 1 shard (~need_out_gb + 6 GB) on persistent Drive
                if free_ext_init >= need_out_gb + 6.0:
                    use_ext_persistent = True
            elif source_dir is not None:
                # Source already cached -> persist staging/state on Drive if final output fits!
                if free_ext_init >= need_out_gb:
                    use_ext_persistent = True
            elif free_ext_init >= need_src_gb + need_out_gb:
                # Large Drive (e.g. 200 GB / 2 TB): persist EVERYTHING including source_checkpoint on Drive!
                use_ext_persistent = True
                source_download_root = ext_mount / recipe.name
            elif free_ext_init >= need_out_gb and free_local_init >= need_src_gb:
                # Medium Drive (e.g. 100 GB Drive): keep source_checkpoint on fast local NVMe, persist final GGUF & state on Drive!
                use_ext_persistent = True
                source_download_root = local_base / recipe.name
                print(
                    f"[DiskGuard] Smart Dual-Volume Split: Drive ({free_ext_init:.1f} GB free) holds final output & state; "
                    f"fast local NVMe ({free_local_init:.1f} GB free) holds {profile.source_disk_gb:.1f} GB source_checkpoint!",
                    flush=True,
                )
            else:
                # Small Free Drive (e.g. 15 GB): NEVER overflow Drive quota -> run cleanly on local NVMe!
                use_ext_persistent = False
                source_download_root = local_base / recipe.name
                print(
                    f"[DiskGuard] Mounted external storage has only {free_ext_init:.1f} GB free "
                    f"(< {need_out_gb:.1f} GB final output / {need_src_gb:.1f} GB source) -> using fast local NVMe "
                    f"({free_local_init:.1f} GB free) so external storage never hits quota error!",
                    flush=True,
                )
    else:
        source_download_root = local_base / recipe.name

    # Pre-Flight Dual-Volume Capacity Verification (prevent guaranteed ENOSPC crashes after 20+ min of downloading!)
    if source_dir is None and needs_full_copy and profile.source_disk_gb >= 15.0:
        if max(free_local_init, free_ext_init) < need_src_gb:
            raise RuntimeError(
                f"[DiskGuard Pre-Flight] Insufficient disk space to download {profile.source_disk_gb:.1f} GB source checkpoint "
                f"(need >= {need_src_gb:.1f} GB on one volume; Local NVMe={free_local_init:.1f} GB, External Drive={free_ext_init:.1f} GB). "
                "Mount a larger external volume (>= 150 GB free), use a high-disk GPU runtime, "
                "or switch OUTPUT_FORMAT to 'FP8_E4M3' (zero-blob shard streaming uses < 25 GB)."
            )
        if need_inter_gb > 0.0:
            src_on_ext = str(source_download_root).startswith(str(ext_mount))
            rem_local = max(0.0, free_local_init - (0.0 if src_on_ext else profile.source_disk_gb))
            rem_ext = max(0.0, free_ext_init - (profile.source_disk_gb if src_on_ext else 0.0))
            if max(rem_local, rem_ext) < need_inter_gb:
                raise RuntimeError(
                    f"[DiskGuard Pre-Flight] After downloading {profile.source_disk_gb:.1f} GB source checkpoint, "
                    f"neither volume will have {need_inter_gb:.1f} GB free for intermediate GGUF conversion "
                    f"(remaining Local NVMe={rem_local:.1f} GB, remaining External Drive={rem_ext:.1f} GB). "
                    "Use an external volume with >= 100 GB free (or 200+ GB high-disk runtime), "
                    "OR enable DIRECT_GGUF_STREAMING=True, OR use OUTPUT_FORMAT='FP8_E4M3'."
                )

    active_root = (ext_mount / recipe.name) if use_ext_persistent else (local_base / recipe.name)
    active_root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_tmp_files(active_root)
    storage_mode = "external_mount_spillover" if use_ext_persistent else (req_storage if req_storage != "auto" else "local_workspace")
    if use_ext_persistent:
        print(
            f"[Persistence] Mounted external storage active -> {active_root} "
            f"(free: {probe_free_disk_gb(active_root):.1f} GB | Local NVMe: {free_local_init:.1f} GB)",
            flush=True,
        )
    elif Path("/content").exists():
        print(
            f"[Persistence] Using fast local NVMe workspace -> {active_root} "
            f"(free: {free_local_init:.1f} GB"
            + (f" | External Drive: {free_ext_init:.1f} GB" if ext_mounted else "")
            + ")",
            flush=True,
        )

    # Format-isolated staging directory so outputs from different formats (GGUF vs FP8 vs GPU quants) NEVER contaminate each other!
    staging_dir = active_root / f"publish_staging_{target_fmt.lower()}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_tmp_files(staging_dir)
    state = ResumeCheckpointState(active_root / "resume_state.json")
    out_dtype = torch.bfloat16 if qcfg.full_dtype == "bfloat16" else torch.float16
    produced_artifact: dict[str, Any] = {}

    # --- PATH A: Direct Zero-Blob Shard-by-Shard Streaming for FP8 / FULL_BF16 / FULL_FP16 (Remote HF & Local/Cached!) ---
    if target_fmt in ("FP8_E4M3", "FP8_E5M2", "FULL_BF16", "FULL_FP16"):
        is_fp8_target = target_fmt.startswith("FP8_")
        fp8_dt = torch.float8_e4m3fn if target_fmt == "FP8_E4M3" else torch.float8_e5m2
        stage_key = f"single_output_{target_fmt.lower()}"
        if not state.is_stage_done(stage_key):
            if source_dir is not None:
                copy_checkpoint_metadata(source_dir, staging_dir)
                shards = sorted(set(weight_index["weight_map"].values())) if weight_index else [p.name for p in sorted(source_dir.glob("*.safetensors"))]
            else:
                meta_tmp = active_root / "_meta_tmp"
                _download_with_retry(
                    snapshot_download,
                    repo_id=repo_id,
                    revision=revision,
                    token=token,
                    local_dir=str(meta_tmp),
                    max_workers=2,
                    ignore_patterns=["*.safetensors", "*.gguf", "*.bin", "*.pt", "*.pth"],
                )
                copy_checkpoint_metadata(meta_tmp, staging_dir)
                shutil.rmtree(meta_tmp, ignore_errors=True)
                shards = sorted(set(weight_index["weight_map"].values())) if weight_index else ["model.safetensors"]

            eph = active_root / "_shard_tmp"
            eph.mkdir(parents=True, exist_ok=True)
            out_wmap: dict[str, str] = {}
            total_b = 0
            total_in_b = 0

            for idx, sname in enumerate(shards, start=1):
                out_sf = staging_dir / sname
                shard_tag = f"{target_fmt.lower()}_{sname}"
                receipt = state.get_shard_meta(shard_tag)
                if state.is_shard_done(shard_tag) or bool(receipt):
                    ok_sf, vkeys, sf_why = verify_safetensors_file(
                        out_sf,
                        expected_size=receipt.get("out_bytes") if receipt else None,
                        expected_keys=receipt.get("out_keys") if receipt else None,
                        check_safe_open=True,
                    )
                    if ok_sf:
                        for ek in vkeys:
                            out_wmap[ek] = sname
                        total_b += out_sf.stat().st_size
                        total_in_b += int(receipt.get("in_bytes", 0))
                        print(f"[Stream {idx}/{len(shards)}] Resume-verified {sname} (intact)", flush=True)
                        continue
                    print(
                        f"[Resume Guard] Shard {idx}/{len(shards)} ({sname}) incomplete/corrupt ({sf_why}) "
                        "-> repairing & continuing right here (NEVER skipped)!",
                        flush=True,
                    )
                    if out_sf.exists():
                        try:
                            out_sf.unlink()
                        except OSError:
                            pass
                    state.unmark_shard_done(shard_tag)
                print(f"[Stream {idx}/{len(shards)}] {sname} -> {target_fmt} (free: {probe_free_disk_gb(active_root):.1f} GB)...", flush=True)
                if source_dir is not None:
                    raw_p = source_dir / sname
                else:
                    raw_p = resumable_download_hf_file(
                        download_fn=lambda **kw: _download_with_retry(hf_hub_download, **kw),
                        repo_id=repo_id,
                        filename=sname,
                        revision=revision,
                        token=token,
                        local_dir=eph,
                        cache_dir=active_root / "hf_cache",
                        purge_blob_fn=_purge_file_and_blob,
                        max_retries=4,
                    )
                in_b_s = raw_p.stat().st_size
                total_in_b += in_b_s
                out_t: dict[str, Any] = {}
                with safe_open(str(raw_p), framework="pt", device="cpu") as f:
                    skeys = list(f.keys())
                    skey_set = set(skeys)
                    for raw_k in skeys:
                        if raw_k.endswith(("_scale_inv", "_scales", "_scale_2")) or (
                            raw_k.endswith("_scale") and raw_k.removesuffix("_scale") in skey_set
                        ):
                            continue
                        k = raw_k
                        t = f.get_tensor(raw_k)
                        if f"{raw_k}_scale_inv" in skey_set and t.ndim in (2, 3):
                            t = _dequant_fp8_torch(t, f.get_tensor(f"{raw_k}_scale_inv"))
                        elif raw_k.endswith("_blocks") and f"{raw_k.removesuffix('_blocks')}_scales" in skey_set:
                            from ultronforge.compress.mxfp4 import dequantize_mxfp4_pt

                            k = raw_k.removesuffix("_blocks")
                            t = dequantize_mxfp4_pt(t, f.get_tensor(f"{k}_scales"))
                        elif f"{raw_k}_scale" in skey_set and t.dtype == torch.uint8:
                            from ultronforge.compress.mxfp4 import dequantize_mxfp4_pt, dequantize_nvfp4_pt

                            sc_t = f.get_tensor(f"{raw_k}_scale")
                            if sc_t.dtype == torch.uint8:
                                t = dequantize_mxfp4_pt(t, sc_t)
                            else:
                                t_sc2 = f.get_tensor(f"{raw_k}_scale_2") if f"{raw_k}_scale_2" in skey_set else None
                                t = dequantize_nvfp4_pt(t, sc_t, tensor_scale=t_sc2)
                        low = k.lower()
                        is_aux_ngram = (t.ndim == 2 and t.numel() >= 1_000_000 and any(p in low for p in ("ngram_embedding", "ple_embedding", "engram")))
                        is_fused_moe_3d = (t.ndim == 3 and t.shape[0] >= 4 and "expert" in low)
                        is_prot = (not is_aux_ngram and not is_fused_moe_3d) and any(
                            p in low for p in ("embed", "lm_head", "norm", ".gate.weight", "router", "mtp")
                        )
                        if is_fp8_target and (t.ndim == 2 or is_fused_moe_3d) and not is_prot:
                            fp8_max = 448.0 if target_fmt == "FP8_E4M3" else 57344.0
                            if is_fused_moe_3d:
                                # Per-expert FP8 scaling for high fidelity on 3D fused MoE tensors
                                tf = t.float()
                                sc = tf.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6) / fp8_max
                                qt = (tf / sc).clamp(-fp8_max, fp8_max).to(fp8_dt).contiguous()
                                sc_out = sc.reshape(-1).to(torch.float32).contiguous()
                            else:
                                sc = t.float().abs().max().clamp(min=1e-6) / fp8_max
                                qt = (t.float() / sc).clamp(-fp8_max, fp8_max).to(fp8_dt).contiguous()
                                sc_out = sc.to(torch.float32).contiguous()
                            out_t[k] = qt
                            out_t[f"{k}_scale_inv"] = sc_out
                            out_wmap[k] = sname
                            out_wmap[f"{k}_scale_inv"] = sname
                            total_b += qt.numel() + sc_out.numel() * 4
                        else:
                            ot = t.to(dtype=out_dtype).contiguous() if (t.is_floating_point() and t.ndim >= 2) else t.detach().clone().contiguous()
                            out_t[k] = ot
                            out_wmap[k] = sname
                            total_b += ot.numel() * ot.element_size()
                            del ot
                        del t
                out_keys_s = sorted(out_t.keys())
                atomic_save_safetensors(out_t, out_sf, metadata={"format": "pt", "compressed_by": "UltronForge"})
                out_b_s = out_sf.stat().st_size
                del out_t
                state.mark_shard_done(
                    shard_tag,
                    meta={"shard_name": sname, "in_bytes": in_b_s, "out_bytes": out_b_s, "out_keys": out_keys_s},
                )
                gc.collect()
                if source_dir is None:
                    _purge_file_and_blob(raw_p)
                    shutil.rmtree(eph / ".cache", ignore_errors=True)
                    shutil.rmtree(active_root / "hf_cache" / "hub", ignore_errors=True)

            shutil.rmtree(eph, ignore_errors=True)
            if len(shards) > 1:
                atomic_write_json(
                    staging_dir / "model.safetensors.index.json",
                    {"metadata": {"total_size": total_b}, "weight_map": out_wmap},
                )
            cfg_out = dict(raw_cfg)
            if is_fp8_target:
                cfg_out["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3" if target_fmt == "FP8_E4M3" else "e5m2"}
            else:
                cfg_out.pop("quantization_config", None)
                cfg_out["torch_dtype"] = qcfg.full_dtype
            atomic_write_json(staging_dir / "config.json", cfg_out)
            state.mark_stage_done(stage_key, str(staging_dir))

        sz_gb = sum(p.stat().st_size for p in staging_dir.glob("*.safetensors")) / (1024**3)
        ratio = round(profile.source_disk_gb / max(sz_gb, 1e-4), 2) if profile.source_disk_gb > 0 else None
        produced_artifact = {"format": target_fmt, "path": str(staging_dir), "size_gb": round(sz_gb, 3), "compression_ratio": ratio}

    else:
        # --- PATH B: Local / Full-Checkpoint Acquisition -> Single Target Output (GGUF / HQQ / BNB / Full) ---
        if source_dir is None:
            raw_dir = source_download_root / "source_checkpoint"
            raw_dir.mkdir(parents=True, exist_ok=True)
            dl_workers = 2 if str(raw_dir).startswith("/content/drive") else 4
            print(f"[Acquire] Resumable download of '{repo_id}' (max_workers={dl_workers}) -> {raw_dir}...", flush=True)
            ignore_pats = ["*.bin", "*.pt", "*.pth", "original/*"]
            if weight_index is not None:
                ignore_pats.append("*.gguf")
            for _acq_attempt in range(1, 4):
                source_dir = Path(
                    _download_with_retry(
                        snapshot_download,
                        repo_id=repo_id,
                        revision=revision,
                        token=token,
                        local_dir=str(raw_dir),
                        max_workers=dl_workers,
                        ignore_patterns=ignore_pats,
                    )
                )
                bad_files = []
                for sf_p in sorted(source_dir.glob("*.safetensors")):
                    ok_s, _, why_s = verify_safetensors_file(sf_p, check_safe_open=False)
                    if not ok_s:
                        bad_files.append((sf_p, why_s))
                if not bad_files:
                    break
                for bad_p, bad_why in bad_files:
                    print(f"[Download Repair] Repairing truncated shard {bad_p.name} ({bad_why})...", flush=True)
                    _purge_file_and_blob(bad_p)
                if _acq_attempt == 3:
                    raise IOError(f"Source checkpoint shards failed integrity verification: {[p.name for p, _ in bad_files]}")

        if target_fmt in ("AWQ_INT4", "GPTQ_INT4"):
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(source_dir), trust_remote_code=trust_rc)
            if target_fmt == "AWQ_INT4":
                try:
                    from awq import AutoAWQForCausalLM  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise RuntimeError(
                        "AWQ_INT4 requires `autoawq` (`pip install autoawq`). "
                        "Alternatively select `ULTRON_GGUF_DYNAMIC`, `Q4_K_M`, `FP8_E4M3`, or `BNB_NF4`."
                    ) from exc
                awq_model = AutoAWQForCausalLM.from_pretrained(str(source_dir), trust_remote_code=trust_rc)
                awq_model.quantize(tok, quant_config={"zero_point": True, "q_group_size": qcfg.group_size, "w_bit": 4, "version": "GEMM"})
                awq_model.save_quantized(str(staging_dir))
                tok.save_pretrained(str(staging_dir))
                del awq_model
            else:
                try:
                    from transformers import AutoModelForCausalLM, GPTQConfig
                except ImportError as exc:
                    raise RuntimeError("GPTQ_INT4 requires `auto-gptq` / `gptqmodel` installed.") from exc
                gptq_cfg = GPTQConfig(bits=4, group_size=qcfg.group_size, dataset=list(BALANCED_CALIBRATION_CORPUS), tokenizer=tok)
                m = AutoModelForCausalLM.from_pretrained(str(source_dir), quantization_config=gptq_cfg, device_map="auto", trust_remote_code=trust_rc)
                m.save_pretrained(str(staging_dir), safe_serialization=True)
                tok.save_pretrained(str(staging_dir))
                del m
            sz_gb = sum(p.stat().st_size for p in staging_dir.rglob("*") if p.is_file()) / (1024**3)
            ratio = round(profile.source_disk_gb / max(sz_gb, 1e-4), 2) if profile.source_disk_gb > 0 else None
            produced_artifact = {"format": target_fmt, "path": str(staging_dir), "size_gb": round(sz_gb, 3), "compression_ratio": ratio}

        elif target_fmt in ("BNB_NF4", "BNB_INT8") or target_fmt.startswith("HQQ_"):
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            tok = AutoTokenizer.from_pretrained(str(source_dir), trust_remote_code=trust_rc)
            if target_fmt in ("BNB_NF4", "BNB_INT8"):
                bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=runtime_dtype) if target_fmt == "BNB_NF4" else BitsAndBytesConfig(load_in_8bit=True)
                m = AutoModelForCausalLM.from_pretrained(str(source_dir), quantization_config=bnb, device_map="auto", trust_remote_code=trust_rc)
                m.save_pretrained(str(staging_dir), safe_serialization=True)
            else:
                from transformers import HqqConfig

                nbits = int(target_fmt.split("_")[1].replace("BIT", ""))
                m = AutoModelForCausalLM.from_pretrained(str(source_dir), quantization_config=HqqConfig(nbits=nbits, group_size=qcfg.group_size), device_map="auto", trust_remote_code=trust_rc)
                m.save_pretrained(str(staging_dir))
            tok.save_pretrained(str(staging_dir))
            del m
            sz_gb = sum(p.stat().st_size for p in staging_dir.rglob("*") if p.is_file()) / (1024**3)
            produced_artifact = {"format": target_fmt, "path": str(staging_dir), "size_gb": round(sz_gb, 3)}

        else:
            # Single GGUF Output with Live Streaming Logs + VRAM-Safe imatrix + Sensitivity Mixed-Precision
            # OR Fase 4 Direct-to-GGUF v3 Zero-Intermediate Streaming Compiler!
            llama_dir = Path("/content/llama.cpp") if Path("/content").exists() else (active_root / "llama.cpp")
            exe_suf = ".exe" if os.name == "nt" else ""
            quant_bin = llama_dir / "build" / "bin" / f"llama-quantize{exe_suf}"
            imat_bin = llama_dir / "build" / "bin" / f"llama-imatrix{exe_suf}"
            if not quant_bin.exists() and (llama_dir / "build" / "bin" / "Release" / f"llama-quantize{exe_suf}").exists():
                quant_bin = llama_dir / "build" / "bin" / "Release" / f"llama-quantize{exe_suf}"
                imat_bin = llama_dir / "build" / "bin" / "Release" / f"llama-imatrix{exe_suf}"
            if not qcfg.direct_gguf_streaming and not quant_bin.exists():
                print("[GGUF] Cloning and building llama.cpp (quantize + imatrix + server + perplexity)...", flush=True)
                if not llama_dir.exists():
                    _run_live_cmd(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", str(llama_dir)])
                cuda_flag = "-DGGML_CUDA=ON" if device == "cuda" else "-DGGML_CUDA=OFF"
                _run_live_cmd(["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"), cuda_flag, "-DLLAMA_CURL=OFF"])
                _run_live_cmd(
                    [
                        "cmake",
                        "--build",
                        str(llama_dir / "build"),
                        "--config",
                        "Release",
                        "-j",
                        "4",
                        "--target",
                        "llama-quantize",
                        "llama-imatrix",
                        "llama-server",
                        "llama-perplexity",
                    ]
                )

            out_gguf = staging_dir / f"{recipe.name}-{target_fmt}.gguf"
            gguf_out_stage = f"gguf_out_{target_fmt.lower()}"
            out_stage_meta = state.get_stage_meta(gguf_out_stage)
            rotation_report: Optional[dict[str, Any]] = None
            knapsack_summary: Optional[dict[str, Any]] = None
            brecq_report: dict[str, Any] = _make_stage_report(
                enabled=bool(qcfg.enable_obc_scale_distill),
                applied=False,
                reason="disabled_by_config" if not qcfg.enable_obc_scale_distill else "not_run",
            )
            reap_report: Optional[dict[str, Any]] = None
            jsd_enabled_cfg = bool(qcfg.enable_on_policy_jsd and int(qcfg.jsd_steps) > 0)
            jsd_report: dict[str, Any] = _make_stage_report(
                enabled=jsd_enabled_cfg,
                applied=False,
                reason="disabled_by_config" if not jsd_enabled_cfg else "not_run",
            )
            direct_gguf_report: Optional[dict[str, Any]] = None
            _is_gated_attn_arch = any(
                fam in str(profile.model_type).lower()
                for fam in ("qwen3_5", "qwen3_next", "qwen4", "kimi_k3")
            )
            _prev_rot = out_stage_meta.get("rotation_report") if isinstance(out_stage_meta, dict) else None
            _prev_vo_cnt = int(((_prev_rot or {}).get("intra_attention_rotation") or {}).get("vo_layers_rotated") or 0)
            _stale_pre_v423_vo = (
                _is_gated_attn_arch
                and _prev_vo_cnt > 0
                and str(out_stage_meta.get("agd_version", "")) != "2.2"
            )
            if _stale_pre_v423_vo:
                print(
                    "[Upgrade Guard v4.2.3] Previous GGUF had pre-v4.2.3 Q_VO rotation on Gated-Attention layers -> "
                    "invalidating stale AGD/intermediate/GGUF to rebuild cleanly (source_checkpoint stays cached at 0 GB re-download!).",
                    flush=True,
                )
                for _st_name in (gguf_out_stage, "gguf_inter_done", "gguf_imatrix_done", "gguf_agd_done"):
                    state.unmark_stage_done(_st_name)
                if out_gguf.exists():
                    try:
                        out_gguf.unlink()
                    except OSError:
                        pass

            _prev_tgt = out_stage_meta.get("target_size_gb")
            if _prev_tgt is None and isinstance(out_stage_meta.get("knapsack_plan"), dict):
                _prev_tgt = out_stage_meta["knapsack_plan"].get("target_gb")
            _target_size_changed = (
                effective_target_gb is not None
                and _prev_tgt is not None
                and abs(float(effective_target_gb) - float(_prev_tgt)) > 0.25
            )
            _stale_pre_v501_knapsack = (
                is_uf_dyn
                and state.is_stage_done(gguf_out_stage)
                and str(out_stage_meta.get("knapsack_version", "")) != "5.0.1"
            )
            if _target_size_changed and state.is_stage_done(gguf_out_stage):
                print(
                    f"[GGUF Target Change] TARGET_SIZE_GB changed ({float(_prev_tgt):.2f} GB -> {float(effective_target_gb):.2f} GB) -> "
                    "re-quantizing to new target (reusing cached source_checkpoint & AGD checkpoint!).",
                    flush=True,
                )
                state.unmark_stage_done(gguf_out_stage)
            elif _stale_pre_v501_knapsack:
                print(
                    "[Upgrade Guard v5.0.1] Re-quantizing cached GGUF with v5.0.1 Hybrid/mHC/PLE protection & "
                    "CPU-isolated imatrix (reusing cached source_checkpoint & AGD checkpoint!).",
                    flush=True,
                )
                state.unmark_stage_done(gguf_out_stage)

            if (not _stale_pre_v423_vo) and (not _target_size_changed) and (not _stale_pre_v501_knapsack) and state.is_stage_done(gguf_out_stage) and verify_gguf_file(out_gguf, expected_size=out_stage_meta.get("size_bytes")):
                rotation_report = out_stage_meta.get("rotation_report")
                knapsack_summary = out_stage_meta.get("knapsack_plan")
                brecq_report = _normalize_stage_report(
                    out_stage_meta.get("brecq_refiner"),
                    enabled=bool(qcfg.enable_obc_scale_distill),
                    default_reason="resumed_verified_artifact",
                )
                reap_report = out_stage_meta.get("reap_compaction")
                jsd_report = _normalize_stage_report(
                    out_stage_meta.get("jsd_distillation"),
                    enabled=jsd_enabled_cfg,
                    default_reason="resumed_verified_artifact",
                )
                direct_gguf_report = out_stage_meta.get("direct_gguf")
                print(
                    f"[GGUF Resume] Reusing ALREADY VERIFIED final output -> {out_gguf.name} "
                    f"({out_gguf.stat().st_size/(1024**3):.2f} GB, jumping straight to Publish!)",
                    flush=True,
                )
            else:
                if state.is_stage_done(gguf_out_stage):
                    print(f"[Resume Guard] Final GGUF {out_gguf.name} incomplete/missing -> re-running cleanly...", flush=True)
                    state.unmark_stage_done(gguf_out_stage)

                # --- HYPERION-GGUF Fase 3: Joint Rate-Distortion REAP-OMP+ MoE & Zipfian PLE Compaction ---
                gguf_src_dir = source_dir
                ks_pre = None
                reap_dir = active_root / "reap_compacted_checkpoint"
                if (
                    qcfg.enable_reap_moe_compaction
                    and target_fmt not in ("F16", "BF16")
                    and profile.is_moe
                    and profile.num_experts > max(2, profile.num_active_experts)
                    and effective_target_gb is not None
                ):
                    reap_meta = state.get_stage_meta("gguf_reap_done")
                    if state.is_stage_done("gguf_reap_done") and (reap_dir / "config.json").exists():
                        gguf_src_dir = reap_dir
                        reap_report = reap_meta.get("report")
                        print(f"[HYPERION-GGUF Fase 3] Reusing verified REAP-OMP+ compacted checkpoint -> {reap_dir}", flush=True)
                    else:
                        from ultronforge.compress.gguf_knapsack import profile_checkpoint_for_knapsack
                        from ultronforge.compress.gguf_reap import (
                            compact_moe_checkpoint_streaming,
                            solve_joint_reap_knapsack_budget,
                        )

                        ks_pre = profile_checkpoint_for_knapsack(source_dir)
                        joint_plan = solve_joint_reap_knapsack_budget(
                            ks_pre,
                            target_gb=float(effective_target_gb),
                            num_experts=int(profile.num_experts),
                            top_k=int(profile.num_active_experts or 2),
                            min_bpw_trigger=float(qcfg.reap_min_bpw_trigger),
                        )
                        print(f"[HYPERION-GGUF Fase 3] Joint Budget Check: {joint_plan.reason}", flush=True)
                        if joint_plan.should_prune_moe:
                            reap_res = compact_moe_checkpoint_streaming(
                                source_dir,
                                reap_dir,
                                e_keep=joint_plan.target_experts,
                                device=device,
                            )
                            reap_report = {"budget_plan": joint_plan.to_dict(), **reap_res}
                            if reap_res.get("applied"):
                                gguf_src_dir = reap_dir
                                state.mark_stage_done("gguf_reap_done", str(reap_dir), meta={"report": reap_report})
                                print(
                                    f"[HYPERION-GGUF Fase 3] REAP-OMP+ Applied ({joint_plan.original_experts}E -> {joint_plan.target_experts}E, "
                                    f"{reap_res['mean_mse_reduction_vs_standard_reap']}x lower MSE vs Standard REAP, 0% Ollama overhead)!",
                                    flush=True,
                                )

                # --- HYPERION-GGUF Fase 1: Automated Gauge Discovery (AGD — 0% Ollama runtime overhead!) ---
                local_scratch = local_base / recipe.name
                local_scratch.mkdir(parents=True, exist_ok=True)
                ext_workspace = ext_mount / recipe.name
                is_drive_root = str(active_root).startswith("/content/drive")

                def _is_verified_agd_dir(cand_dir: Path) -> Optional[dict[str, Any]]:
                    cfg_p = cand_dir / "config.json"
                    if not cfg_p.exists():
                        return None
                    try:
                        c_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
                        agd_obj = c_obj.get("ultron_agd_gauge")
                        if isinstance(agd_obj, dict):
                            vo_n = int((agd_obj.get("intra_attention_rotation") or {}).get("vo_layers_rotated") or 0)
                            if _is_gated_attn_arch and vo_n > 0 and str(agd_obj.get("version", "")) != "2.2":
                                return None
                            return agd_obj
                    except Exception:
                        pass
                    return None

                # Search across local NVMe, active_root & external Drive for an already-completed AGD checkpoint!
                verified_agd_dir: Optional[Path] = None
                verified_agd_cfg: Optional[dict[str, Any]] = None
                for _cand_base in (local_scratch, active_root, ext_workspace):
                    _cand_agd = _cand_base / "agd_gauge_checkpoint"
                    _v_cfg = _is_verified_agd_dir(_cand_agd)
                    if _v_cfg is not None:
                        verified_agd_dir = _cand_agd
                        verified_agd_cfg = _v_cfg
                        break

                # Reclaim any stale INCOMPLETE AGD directory (lacking `ultron_agd_gauge` commit marker) across local & Drive!
                for _cand_base in (active_root, local_scratch, ext_workspace):
                    _stale = _cand_base / "agd_gauge_checkpoint"
                    if _stale.exists() and _stale != verified_agd_dir and _is_verified_agd_dir(_stale) is None:
                        print(f"[DiskGuard] Cleaning stale incomplete AGD staging -> {_stale}", flush=True)
                        shutil.rmtree(_stale, ignore_errors=True)

                free_local_gb = probe_free_disk_gb(local_scratch)
                free_active_gb = probe_free_disk_gb(active_root)
                free_ext_gb = probe_free_disk_gb(ext_workspace) if ext_mount.parent.exists() else 0.0
                if is_drive_root and free_local_gb >= max(profile.source_disk_gb * 0.85, 8.0):
                    rotated_dir = local_scratch / "agd_gauge_checkpoint"
                    agd_disk_ok = True
                elif free_active_gb >= max(profile.source_disk_gb * 1.15, 8.0):
                    rotated_dir = active_root / "agd_gauge_checkpoint"
                    agd_disk_ok = True
                elif free_local_gb >= max(profile.source_disk_gb * 0.85, 8.0):
                    rotated_dir = local_scratch / "agd_gauge_checkpoint"
                    agd_disk_ok = True
                else:
                    rotated_dir = local_scratch / "agd_gauge_checkpoint"
                    agd_disk_ok = False

                if agd_disk_ok and not qcfg.direct_gguf_streaming and target_fmt not in ("F16", "BF16"):
                    # Verify up-front that AGD mirror + intermediate-q8_0.gguf can coexist across local/external volumes
                    est_agd_gb = profile.source_disk_gb * 0.62
                    est_inter_gb = max(profile.source_disk_gb * 0.56, 20.0)
                    if rotated_dir.parent == local_scratch:
                        if max(free_local_gb - est_agd_gb, free_ext_gb) < est_inter_gb:
                            agd_disk_ok = False
                    else:
                        if max(free_active_gb - est_agd_gb, free_local_gb) < est_inter_gb:
                            agd_disk_ok = False

                any_agd_req = (
                    (qcfg.enable_fusable_rotation or qcfg.enable_intra_vo_mla_rotation or qcfg.enable_swiglu_gauge)
                    and target_fmt not in ("F16", "BF16")
                    and recipe.compress.rotation_mode != "none"
                )
                if any_agd_req:
                    rot_meta = state.get_stage_meta("gguf_agd_done")
                    saved_agd_path = Path(rot_meta["path"]) if rot_meta.get("path") else rotated_dir
                    if verified_agd_dir is not None:
                        rotated_dir = verified_agd_dir
                        gguf_src_dir = rotated_dir
                        rotation_report = rot_meta.get("report") or {
                            "applied": True,
                            "output_dir": str(rotated_dir),
                            "global_rotation": {"applied": bool((verified_agd_cfg or {}).get("global_rotation_applied"))},
                            "intra_attention_rotation": (verified_agd_cfg or {}).get("intra_attention_rotation", {}),
                            "swiglu_gauge": (verified_agd_cfg or {}).get("swiglu_gauge", {}),
                        }
                        print(f"[HYPERION-GGUF AGD] Reusing verified zero-overhead gauge checkpoint -> {rotated_dir} (0 min re-run!)", flush=True)
                    elif state.is_stage_done("gguf_agd_done") and (saved_agd_path / "config.json").exists():
                        rotated_dir = saved_agd_path
                        gguf_src_dir = rotated_dir
                        rotation_report = rot_meta.get("report")
                        print(f"[HYPERION-GGUF AGD] Reusing verified zero-overhead gauge checkpoint -> {rotated_dir}", flush=True)
                    elif not agd_disk_ok:
                        print(
                            f"[DiskGuard AGD] Free space too tight for {profile.source_disk_gb:.1f} GB checkpoint copy "
                            f"(Local SSD: {free_local_gb:.1f} GB | Active Vol: {free_active_gb:.1f} GB) -> "
                            "bypassing disk duplication cleanly; KL-Knapsack + imatrix + In-Place BRECQ/OBC/DCD + JSD remain active!",
                            flush=True,
                        )
                    else:
                        from ultronforge.compress.gguf_gauge import apply_agd_checkpoint_streaming

                        print(
                            f"[HYPERION-GGUF AGD] Running Automated Gauge Discovery -> {rotated_dir} "
                            f"(Free: {probe_free_disk_gb(rotated_dir):.1f} GB | Vectorized GPU + Zero-Copy PLE Symlinks)...",
                            flush=True,
                        )
                        agd_res = apply_agd_checkpoint_streaming(
                            gguf_src_dir,
                            rotated_dir,
                            enable_global_rotation=bool(qcfg.enable_fusable_rotation),
                            allow_hybrid_boundary_rotation=True,
                            enable_intra_vo_mla_rotation=bool(qcfg.enable_intra_vo_mla_rotation),
                            enable_swiglu_gauge=bool(qcfg.enable_swiglu_gauge),
                            device=device,
                        )
                        rotation_report = agd_res
                        if agd_res.get("applied"):
                            gguf_src_dir = rotated_dir
                            state.mark_stage_done("gguf_agd_done", str(rotated_dir), meta={"path": str(rotated_dir), "report": agd_res})
                            g_r = agd_res.get("global_rotation", {})
                            ia_r = agd_res.get("intra_attention_rotation", {})
                            sw_r = agd_res.get("swiglu_gauge", {})
                            print(
                                f"[HYPERION-GGUF AGD] Applied (0% Ollama overhead!): "
                                f"GlobalRot={g_r.get('applied')} ({g_r.get('outlier_kurtosis_reduction', 1.0)}x smoother) | "
                                f"Intra-MLA/VO={ia_r.get('vo_layers_rotated', 0)} VO + {ia_r.get('mla_kv_rotated', 0)} MLA | "
                                f"SwiGLU Gauge={sw_r.get('swiglu_2d_triplets', 0)} 2D + {sw_r.get('swiglu_3d_moe_banks', 0)} 3D MoE "
                                f"(spread {sw_r.get('spread_reduction_ratio', 1.0)}x tighter)!",
                                flush=True,
                            )
                        else:
                            shutil.rmtree(rotated_dir, ignore_errors=True)
                            print("[HYPERION-GGUF AGD] No gauge transforms applicable; continuing with standard weights.", flush=True)

                # --- ULTRON-GGUF v2 Stage 2: Automated KL-Divergence Knapsack Mixed-Precision Allocation ---
                knapsack_plan = None
                use_knapsack = is_uf_dyn or (
                    qcfg.enable_kl_knapsack and (effective_target_gb is not None or qcfg.target_bpw is not None)
                )
                if use_knapsack and target_fmt not in ("F16", "BF16"):
                    from ultronforge.compress.gguf_knapsack import (
                        profile_checkpoint_for_knapsack,
                        solve_knapsack_mixed_precision,
                    )

                    preset_tag = f" ({uf_preset.id})" if uf_preset is not None else ""
                    print(f"[ULTRON-GGUF v2] Profiling tensor sensitivity & solving KL-Knapsack mixed-precision budget{preset_tag}...", flush=True)
                    ks_items = ks_pre if (ks_pre is not None and gguf_src_dir == source_dir) else profile_checkpoint_for_knapsack(gguf_src_dir)
                    ks_bpw = effective_target_bpw if effective_target_gb is None else None
                    knapsack_plan = solve_knapsack_mixed_precision(
                        ks_items,
                        target_gb=effective_target_gb,
                        target_bpw=ks_bpw,
                        preset_id=(uf_preset.id if uf_preset is not None else None),
                    )
                    knapsack_summary = knapsack_plan.to_dict()
                    if uf_preset is not None:
                        knapsack_summary["preset_id"] = uf_preset.id
                    atomic_write_json(
                        staging_dir / "ultron_gguf_knapsack_plan.json",
                        {"summary": knapsack_summary, "llama_quantize_flags": knapsack_plan.to_llama_quantize_flags()},
                    )
                    print(
                        f"[ULTRON-GGUF v2] KL-Knapsack Solved -> target={knapsack_plan.target_gb:.2f} GB, "
                        f"predicted={knapsack_plan.predicted_gb:.2f} GB ({knapsack_plan.effective_bpw:.2f} bpw, "
                        f"base={knapsack_plan.dominant_base_quant}, {knapsack_plan.distortion_reduction_ratio:.2f}x lower distortion vs uniform)!",
                        flush=True,
                    )

                # Clean abandoned partial temp files across volumes before choosing intermediate GGUF destination
                for _tmp_root in (local_scratch, active_root, ext_workspace):
                    if _tmp_root.exists():
                        cleanup_stale_tmp_files(_tmp_root)

                # Choose best storage volume for temporary intermediate GGUF across local NVMe, active_root & mounted Drive!
                # Q8_0 occupies ~0.53125x BF16 size (+5% header/margin -> 0.56x)
                need_q8_gb = max(profile.source_disk_gb * 0.56, 20.0)
                free_local_now = probe_free_disk_gb(local_scratch)
                free_active_now = probe_free_disk_gb(active_root)
                free_ext_now = probe_free_disk_gb(ext_workspace) if ext_mount.parent.exists() else 0.0
                if free_local_now >= need_q8_gb:
                    inter_base = local_scratch
                elif ext_mount.parent.exists() and free_ext_now >= max(free_active_now, need_q8_gb):
                    ext_workspace.mkdir(parents=True, exist_ok=True)
                    inter_base = ext_workspace
                    print(
                        f"[DiskGuard] Local NVMe ({free_local_now:.1f} GB) tight after AGD -> spilling intermediate GGUF "
                        f"to mounted external volume ({free_ext_now:.1f} GB free) -> {inter_base}",
                        flush=True,
                    )
                elif (
                    not qcfg.direct_gguf_streaming
                    and target_fmt not in ("F16", "BF16")
                    and gguf_src_dir == rotated_dir
                    and rotated_dir.parent == local_scratch
                    and source_dir is not None
                    and source_dir != rotated_dir
                    and free_local_now < need_q8_gb
                    and free_ext_now < need_q8_gb
                ):
                    # Prevent guaranteed ENOSPC when neither local NVMe nor external Drive has room for intermediate-q8_0.gguf
                    reclaimable_gb = sum(
                        p.stat().st_size for p in rotated_dir.rglob("*") if p.is_file() and not p.is_symlink()
                    ) / (1024**3)
                    if free_local_now + reclaimable_gb >= need_q8_gb + 2.0:
                        print(
                            f"[DiskGuard] Neither Local NVMe ({free_local_now:.1f} GB) nor External Drive ({free_ext_now:.1f} GB) "
                            f"has {need_q8_gb:.1f} GB free for intermediate GGUF -> reclaiming {reclaimable_gb:.1f} GB local AGD mirror "
                            "so conversion finishes cleanly without ENOSPC (KL-Knapsack + imatrix + In-Place BRECQ/OBC/DCD + JSD remain active)!",
                            flush=True,
                        )
                        shutil.rmtree(rotated_dir, ignore_errors=True)
                        state.unmark_stage_done("gguf_agd_done")
                        gguf_src_dir = source_dir
                        rotation_report = None
                        inter_base = local_scratch
                    else:
                        inter_base = active_root
                else:
                    inter_base = active_root
                free_disk = probe_free_disk_gb(inter_base)
                inter_type = qcfg.gguf_intermediate_type
                inter_ready = False
                inter_gguf = inter_base / f"intermediate-{inter_type}.gguf"

                # Reuse existing completed intermediate GGUF ONLY when committed & verified intact!
                inter_meta = state.get_stage_meta("gguf_inter_done")
                if state.is_stage_done("gguf_inter_done"):
                    for search_dir in (inter_base, active_root, local_scratch, ext_workspace):
                        for cand_t in (inter_type, "q8_0", "bf16", "f16"):
                            cand_p = search_dir / f"intermediate-{cand_t}.gguf"
                            if verify_gguf_file(cand_p, expected_size=inter_meta.get("size_bytes"), min_bytes=1024):
                                inter_gguf = cand_p
                                inter_type = cand_t
                                inter_ready = True
                                break
                        if inter_ready:
                            break
                    if not inter_ready:
                        print("[Resume Guard] Previous intermediate GGUF incomplete/corrupt -> rebuilding cleanly...", flush=True)
                        state.unmark_stage_done("gguf_inter_done")

                # Fast-path: if ample free disk exists and not reusing, bf16 avoids 45+ min Python CPU q8_0 quantization!
                if not inter_ready and inter_type == "q8_0" and free_disk > max(profile.source_disk_gb * 1.25, 30.0):
                    inter_type = "bf16"
                    inter_gguf = inter_base / f"intermediate-{inter_type}.gguf"
                    print(f"[GGUF] Ample free fast disk ({free_disk:.1f} GB on {inter_base}) -> using fast 'bf16' intermediate (~10x faster than CPU q8_0).", flush=True)

                if qcfg.direct_gguf_streaming and target_fmt not in ("F16", "BF16"):
                    from ultronforge.compress.gguf_stream_writer import compile_checkpoint_direct_gguf_v3

                    print(
                        f"[HYPERION-GGUF Fase 4] Compiling DIRECTLY to {out_gguf.name} "
                        "(Zero-Intermediate O(1 layer) Streaming + Crash-Safe Per-Layer Resume)...",
                        flush=True,
                    )
                    direct_qtype = uf_preset.base_quant if uf_preset is not None else ("Q4_K" if target_fmt == "ULTRON_GGUF_DYNAMIC" else target_fmt)
                    direct_gguf_report = compile_checkpoint_direct_gguf_v3(
                        gguf_src_dir,
                        out_gguf,
                        default_qtype=direct_qtype,
                        target_size_gb=effective_target_gb,
                        target_bpw=(effective_target_bpw if effective_target_gb is None else None),
                        knapsack_assignments=(knapsack_plan.assignments if knapsack_plan is not None else None),
                        dcd_sweeps=int(qcfg.dcd_sweeps),
                        enable_on_policy_jsd=bool(qcfg.enable_on_policy_jsd),
                        jsd_steps=int(qcfg.jsd_steps),
                        resume_state_path=active_root / f"{out_gguf.stem}.direct_resume.json",
                        device=device,
                    )
                    brecq_report = _make_stage_report(
                        enabled=bool(qcfg.enable_obc_scale_distill),
                        applied=True,
                        reason="inline_direct_gguf_brecq",
                        patched_tensors=int(direct_gguf_report.get("tensors_written", 0) or 0),
                    )
                    jsd_report = _normalize_stage_report(
                        direct_gguf_report.get("jsd_distillation"),
                        enabled=jsd_enabled_cfg,
                        default_reason="disabled_by_config" if not jsd_enabled_cfg else "not_applied",
                    )
                    state.mark_stage_done(
                        gguf_out_stage,
                        str(out_gguf),
                        meta={
                            "agd_version": "2.2",
                            "knapsack_version": "5.0.1",
                            "target_size_gb": effective_target_gb,
                            "size_bytes": out_gguf.stat().st_size,
                            "rotation_report": rotation_report,
                            "knapsack_plan": knapsack_summary or direct_gguf_report.get("knapsack_plan"),
                            "brecq_refiner": brecq_report,
                            "reap_compaction": reap_report,
                            "jsd_distillation": jsd_report,
                            "direct_gguf": direct_gguf_report,
                        },
                    )
                    if recipe.storage.cleanup_intermediates:
                        if rotated_dir.exists() and gguf_src_dir == rotated_dir:
                            shutil.rmtree(rotated_dir, ignore_errors=True)
                        if reap_dir.exists():
                            shutil.rmtree(reap_dir, ignore_errors=True)

                elif target_fmt in ("F16", "BF16"):
                    if source_dir is not None and gguf_src_dir != source_dir:
                        synced = copy_checkpoint_metadata(source_dir, gguf_src_dir, overwrite=False)
                        if synced > 0:
                            print(f"[GGUF] Synced {synced} auxiliary metadata/tokenizer file(s) -> {gguf_src_dir.name}", flush=True)
                    tmp_out = out_gguf.with_name(f".{out_gguf.name}.ultron.tmp")
                    if tmp_out.exists():
                        tmp_out.unlink()
                    print(f"[GGUF] Converting source -> {out_gguf.name} ({target_fmt.lower()}, live output)...", flush=True)
                    _run_convert_hf_to_gguf(llama_dir, gguf_src_dir, tmp_out, target_fmt.lower(), trust_remote_code=trust_rc)
                    if not verify_gguf_file(tmp_out, min_bytes=1024):
                        raise IOError(f"Converted GGUF failed verification: {tmp_out}")
                    os.replace(str(tmp_out), str(out_gguf))
                    brecq_report = _make_stage_report(
                        enabled=bool(qcfg.enable_obc_scale_distill),
                        applied=False,
                        reason="skipped_full_precision_target",
                    )
                    jsd_report = _make_stage_report(
                        enabled=jsd_enabled_cfg,
                        applied=False,
                        reason="skipped_full_precision_target",
                    )
                    state.mark_stage_done(
                        gguf_out_stage,
                        str(out_gguf),
                        meta={
                            "size_bytes": out_gguf.stat().st_size,
                            "brecq_refiner": brecq_report,
                            "jsd_distillation": jsd_report,
                        },
                    )
                else:
                    if not inter_ready:
                        if source_dir is not None and gguf_src_dir != source_dir:
                            synced = copy_checkpoint_metadata(source_dir, gguf_src_dir, overwrite=False)
                            if synced > 0:
                                print(f"[GGUF] Synced {synced} auxiliary metadata/tokenizer file(s) -> {gguf_src_dir.name}", flush=True)
                        tmp_inter = inter_gguf.with_name(f".{inter_gguf.name}.ultron.tmp")
                        for _old in (inter_gguf, tmp_inter):
                            if _old.exists():
                                _old.unlink()
                        print(f"[GGUF] Converting source -> intermediate ({inter_type}, live output)...", flush=True)
                        _run_convert_hf_to_gguf(llama_dir, gguf_src_dir, tmp_inter, inter_type, trust_remote_code=trust_rc)
                        if not verify_gguf_file(tmp_inter, min_bytes=1024):
                            raise IOError(f"Intermediate GGUF failed verification: {tmp_inter}")
                        os.replace(str(tmp_inter), str(inter_gguf))
                        state.mark_stage_done("gguf_inter_done", str(inter_gguf), meta={"size_bytes": inter_gguf.stat().st_size})
                    else:
                        print(f"[GGUF Resume] Reusing ALREADY VERIFIED intermediate -> {inter_gguf.name} ({inter_gguf.stat().st_size/(1024**3):.2f} GB, 0 min convert!)", flush=True)

                    has_ple_embd = gguf_has_tensor_name(inter_gguf, "per_layer_token_embd")
                    imatrix_argv: list[str] = []
                    imat_mode = str(getattr(qcfg, "imatrix_mode", "auto") or "auto").lower()
                    if not qcfg.use_imatrix:
                        imat_mode = "off"
                    if imat_mode != "off" and target_fmt not in ("Q8_0", "Q6_K", "UF-Q8_K_XL"):
                        calib_txt = active_root / "ultron_calib.txt"
                        calib_txt.write_text("\n\n".join(list(BALANCED_CALIBRATION_CORPUS) * 10), encoding="utf-8")
                        imat_path = active_root / "imatrix.dat"
                        imat_meta = state.get_stage_meta("gguf_imatrix_done")
                        imat_ok = (
                            state.is_stage_done("gguf_imatrix_done")
                            and imat_path.exists()
                            and imat_path.stat().st_size > 0
                            and (imat_meta.get("size_bytes") is None or imat_path.stat().st_size == int(imat_meta["size_bytes"]))
                        )
                        if not imat_ok:
                            tmp_imat = imat_path.with_name(f".{imat_path.name}.ultron.tmp")
                            for _old in (imat_path, tmp_imat):
                                if _old.exists():
                                    _old.unlink()
                            inter_gb = inter_gguf.stat().st_size / (1024**3)
                            ot_rules: list[str] = []
                            if has_ple_embd:
                                ot_rules.append("per_layer_token_embd=CPU")
                            gpu_pool_gb = inter_gb * (0.62 if has_ple_embd else 1.0)
                            # For giant MoE BF16 intermediates (> VRAM), offload ONLY 3D MoE experts to CPU (`mmap`)
                            # while keeping 100% of Dense/Attention/Shared Experts/Router on GPU (`-ngl 99`)!
                            use_moe_cpu_ot = (
                                imat_mode != "cpu"
                                and device == "cuda"
                                and vram_gb > 6.0
                                and profile.is_moe
                                and gpu_pool_gb > max(vram_gb - 5.0, 4.0)
                            )
                            if imat_mode == "cpu":
                                ngl = 0
                            elif use_moe_cpu_ot:
                                ot_rules.append(r"\.ffn_(gate|up|down|gate_up)_exps\.=CPU")
                                ngl = 99
                            elif device == "cuda" and vram_gb > 5.0:
                                safe_ratio = min(1.0, max(0.0, (vram_gb - 5.0) / max(gpu_pool_gb * 1.25, 1.0)))
                                ngl = 99 if safe_ratio >= 0.98 else max(0, int(profile.num_layers * safe_ratio))
                            else:
                                ngl = 0
                            # llama.cpp deprecates repeated `-ot` flags (keeping only the last one); join rules with commas!
                            ot_argv = ["-ot", ",".join(ot_rules)] if ot_rules else []
                            imat_chunks = 12 if inter_gb > 50.0 else 24
                            imat_chunks_cpu = 8 if inter_gb > 50.0 else 16
                            batch_argv = ["-b", "256", "-ub", "256"] if inter_gb > 50.0 else []
                            if imat_mode == "gpu_only" and ngl == 0:
                                print(
                                    "[GGUF] imatrix_mode='gpu_only' and GPU offload unavailable -> skipping CPU imatrix and using fast imatrix-free ladder.",
                                    flush=True,
                                )
                                rc = 1
                            else:
                                run_chunks = imat_chunks_cpu if ngl == 0 else imat_chunks
                                cpu_t_argv = ["-t", str(max(1, (os.cpu_count() or 4) - 1))] if ngl == 0 else []
                                print(
                                    f"[GGUF] Computing Balanced Multi-Domain imatrix (mode={imat_mode}, inter={inter_gb:.1f} GB, chunks={run_chunks}, VRAM={vram_gb:.1f} GB -> -ngl {ngl}"
                                    + (" + MoE-Exps CPU offload" if use_moe_cpu_ot else "")
                                    + (" + PLE CPU offload" if has_ple_embd else "")
                                    + ")...",
                                    flush=True,
                                )
                                rc = _run_live_cmd(
                                    [
                                        str(imat_bin),
                                        "-m", str(inter_gguf),
                                        "-f", str(calib_txt),
                                        "-o", str(tmp_imat),
                                        "-c", "512",
                                        *batch_argv,
                                        "--chunks", str(run_chunks),
                                        *cpu_t_argv,
                                        "-ngl", str(ngl),
                                        *ot_argv,
                                    ],
                                    check=False,
                                    extra_env=({"CUDA_VISIBLE_DEVICES": ""} if ngl == 0 else None),
                                )
                            if rc != 0 and ngl > 0 and imat_mode == "auto":
                                # Hide CUDA completely on CPU retry so backend bugs (e.g. `collect_imatrix: inconsistent size for CUDA0`)
                                # cannot hijack `-ngl 0` CPU execution!
                                cpu_threads = max(1, (os.cpu_count() or 4) - 1)
                                print(
                                    f"[GGUF] GPU imatrix hit memory/op limit; retrying cleanly on pure CPU "
                                    f"(CUDA_VISIBLE_DEVICES='', -ngl 0, -t {cpu_threads}, chunks={imat_chunks_cpu})...",
                                    flush=True,
                                )
                                rc = _run_live_cmd(
                                    [
                                        str(imat_bin),
                                        "-m", str(inter_gguf),
                                        "-f", str(calib_txt),
                                        "-o", str(tmp_imat),
                                        "-c", "512",
                                        *batch_argv,
                                        "--chunks", str(imat_chunks_cpu),
                                        "-t", str(cpu_threads),
                                        "-ngl", "0",
                                    ],
                                    check=False,
                                    extra_env={"CUDA_VISIBLE_DEVICES": ""},
                                )
                            elif rc != 0 and ngl > 0 and imat_mode == "gpu_only":
                                print(
                                    "[GGUF] GPU imatrix unavailable and imatrix_mode='gpu_only' -> skipping pure-CPU retry; continuing with fast imatrix-free ladder.",
                                    flush=True,
                                )
                            if rc == 0 and tmp_imat.exists() and tmp_imat.stat().st_size > 0:
                                os.replace(str(tmp_imat), str(imat_path))
                                state.mark_stage_done("gguf_imatrix_done", str(imat_path), meta={"size_bytes": imat_path.stat().st_size})
                                imat_ok = True
                            else:
                                if tmp_imat.exists():
                                    tmp_imat.unlink()
                                print("[GGUF] Warning: imatrix unavailable for this architecture/memory budget; continuing with Mixed-Precision quantization.", flush=True)
                        else:
                            print(f"[GGUF Resume] Reusing verified imatrix.dat ({imat_path.stat().st_size} bytes)", flush=True)
                        if imat_ok and imat_path.exists():
                            imatrix_argv = ["--imatrix", str(imat_path)]

                    # If imatrix was unavailable, re-solve knapsack using strictly imatrix-free ggml types so
                    # llama-quantize never rejects IQ1/IQ2 or emits severely degraded uncalibrated IQ3_S!
                    imatrix_required_quants = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S"}
                    if knapsack_plan is not None and not imatrix_argv:
                        has_iq_dep = (knapsack_plan.dominant_base_quant in imatrix_required_quants) or any(
                            qt in imatrix_required_quants for qt in knapsack_plan.assignments.values()
                        )
                        if has_iq_dep:
                            from ultronforge.compress.gguf_knapsack import solve_knapsack_mixed_precision

                            print("[GGUF] imatrix unavailable -> re-solving KL-Knapsack with imatrix-free native ggml ladder...", flush=True)
                            ks_bpw_fb = effective_target_bpw if effective_target_gb is None else None
                            knapsack_plan = solve_knapsack_mixed_precision(
                                ks_items,
                                target_gb=effective_target_gb,
                                target_bpw=ks_bpw_fb,
                                allowed_types=("Q2_K", "Q3_K", "IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16"),
                                preset_id=(uf_preset.id if uf_preset is not None else None),
                            )
                            knapsack_summary = knapsack_plan.to_dict()
                            if uf_preset is not None:
                                knapsack_summary["preset_id"] = uf_preset.id
                            atomic_write_json(
                                staging_dir / "ultron_gguf_knapsack_plan.json",
                                {"summary": knapsack_summary, "llama_quantize_flags": knapsack_plan.to_llama_quantize_flags()},
                            )
                            print(
                                f"[ULTRON-GGUF v2] Im-Free KL-Knapsack Re-Solved -> predicted={knapsack_plan.predicted_gb:.2f} GB "
                                f"({knapsack_plan.effective_bpw:.2f} bpw, base={knapsack_plan.dominant_base_quant}, "
                                f"protected Embed/Output/Attn/SharedExp at >= IQ4_XS/Q4_K)!",
                                flush=True,
                            )

                    from ultronforge.compress.gguf_knapsack import to_llama_quantize_preset

                    llama_quant_target = to_llama_quantize_preset(
                        knapsack_plan.dominant_base_quant if knapsack_plan is not None else target_fmt
                    )
                    if (not imatrix_argv) and llama_quant_target in imatrix_required_quants:
                        llama_quant_target = "Q2_K" if ("2" in llama_quant_target or "1" in llama_quant_target) else "Q3_K_S"

                    mix_argv: list[str] = []
                    if knapsack_plan is not None:
                        mix_argv = knapsack_plan.to_llama_quantize_argv()
                    elif recipe.compress.sensitivity_mixed_precision and target_fmt not in ("Q8_0", "Q6_K"):
                        mix_argv = [
                            "--output-tensor-type", str(qcfg.gguf_protect_output_type),
                            "--token-embedding-type", str(qcfg.gguf_protect_embed_type),
                            "--tensor-type", f"attn_v\\.weight={qcfg.gguf_protect_output_type}",
                        ]
                    tmp_out = out_gguf.with_name(f".{out_gguf.name}.ultron.tmp")
                    if tmp_out.exists():
                        tmp_out.unlink()
                    print(f"[GGUF] Quantizing -> {out_gguf.name} (base={llama_quant_target}, live output)...", flush=True)
                    q_rc = _run_live_cmd(
                        [str(quant_bin), *imatrix_argv, *mix_argv, str(inter_gguf), str(tmp_out), str(llama_quant_target)],
                        check=False,
                    )
                    if q_rc != 0 and mix_argv:
                        print("[GGUF] Retrying llama-quantize with protected output/embed fallback flags (architecture tensor-type guard)...", flush=True)
                        if tmp_out.exists():
                            tmp_out.unlink()
                        safe_argv = [
                            "--output-tensor-type", str(qcfg.gguf_protect_output_type),
                            "--token-embedding-type", str(qcfg.gguf_protect_embed_type),
                        ]
                        if has_ple_embd:
                            safe_argv.extend(["--tensor-type", r"^per_layer_token_embd\.weight$=IQ4_NL"])
                        q_rc = _run_live_cmd(
                            [str(quant_bin), *imatrix_argv, *safe_argv, str(inter_gguf), str(tmp_out), str(llama_quant_target)],
                            check=False,
                        )
                    if q_rc != 0:
                        if tmp_out.exists():
                            tmp_out.unlink()
                        _run_live_cmd([str(quant_bin), *imatrix_argv, str(inter_gguf), str(tmp_out), str(llama_quant_target)])
                    if not verify_gguf_file(tmp_out, min_bytes=1024):
                        raise IOError(f"Quantized GGUF failed verification: {tmp_out}")
                    os.replace(str(tmp_out), str(out_gguf))

                    # --- HYPERION-GGUF Fase 2: Coupled BRECQ + Cholesky OBC + Exact DCD + Zero-Overhead Scale Self-Distillation In-Place Refiner ---
                    if qcfg.enable_obc_scale_distill:
                        try:
                            from ultronforge.compress.gguf_brecq import refine_gguf_inplace_from_checkpoint

                            print(
                                f"[HYPERION-GGUF Fase 2] Refining {out_gguf.name} in-place "
                                f"(Coupled BRECQ + Sub-Block Cholesky OBC + Exact DCD sweeps={qcfg.dcd_sweeps} + Zero-Overhead Scale Distill)...",
                                flush=True,
                            )
                            raw_brecq = refine_gguf_inplace_from_checkpoint(
                                out_gguf,
                                gguf_src_dir,
                                dcd_sweeps=int(qcfg.dcd_sweeps),
                                device=device,
                            )
                            brecq_patched = int(raw_brecq.get("patched_tensors", 0) or 0)
                            brecq_report = _make_stage_report(
                                enabled=True,
                                applied=(brecq_patched > 0),
                                reason=str(raw_brecq.get("reason") or ("patched" if brecq_patched > 0 else "no_improving_blocks")),
                                error=None,
                                patched_tensors=brecq_patched,
                                extra=raw_brecq,
                            )
                            print(
                                f"[HYPERION-GGUF Fase 2] In-Place Patch Complete -> "
                                f"{brecq_report['patched_tensors']} tensors refined "
                                f"({brecq_report.get('total_dcd_flips', 0)} DCD flips, "
                                f"{brecq_report.get('mean_mse_reduction_ratio', 1.0)}x lower MSE / +{brecq_report.get('mean_sqnr_gain_db', 0.0)} dB, "
                                "0 extra bytes, 0% Ollama overhead)!",
                                flush=True,
                            )
                        except Exception as _ref_err:
                            brecq_report = _make_stage_report(
                                enabled=True,
                                applied=False,
                                reason="exception",
                                error=f"{type(_ref_err).__name__}: {_ref_err}",
                                patched_tensors=0,
                            )
                            print(
                                f"[HYPERION-GGUF Fase 2] In-place refiner error recorded ({brecq_report['error']}); keeping verified GGUF.",
                                flush=True,
                            )
                    else:
                        brecq_report = _make_stage_report(
                            enabled=False,
                            applied=False,
                            reason="disabled_by_config",
                        )

                    # --- HYPERION-GGUF Fase 4: On-Policy Self-Generated HYPERION-JSD-CG Continuous Patcher (0 extra bytes!) ---
                    if jsd_enabled_cfg:
                        try:
                            from ultronforge.compress.gguf_jsd import distill_gguf_file_inplace

                            print(
                                f"[HYPERION-GGUF Fase 4] Running On-Policy HYPERION-JSD-CG continuous distillation "
                                f"(Zero-DC TensorGain + FP32 RMSNorm, steps={qcfg.jsd_steps})...",
                                flush=True,
                            )
                            raw_jsd = distill_gguf_file_inplace(
                                out_gguf,
                                gguf_src_dir,
                                steps=int(qcfg.jsd_steps),
                                device=device,
                            )
                            jsd_applied = bool(raw_jsd.get("applied", False))
                            jsd_patched = int(raw_jsd.get("patched_tensors", 0) or 0)
                            jsd_report = _make_stage_report(
                                enabled=True,
                                applied=jsd_applied,
                                reason=str(raw_jsd.get("reason") or ("patched" if jsd_applied else "step_0_optimal")),
                                error=None,
                                patched_tensors=jsd_patched,
                                extra=raw_jsd,
                            )
                            if jsd_report["applied"]:
                                print(
                                    f"[HYPERION-GGUF Fase 4] In-Place JSD Complete -> "
                                    f"{jsd_report['patched_tensors']} continuous tensors patched "
                                    f"(Val KL {jsd_report.get('val_kl_before')} -> {jsd_report.get('val_kl_after')} "
                                    f"[{jsd_report.get('val_kl_reduction_ratio')}x lower!], 0 extra bytes, 0% Ollama overhead)!",
                                    flush=True,
                                )
                            else:
                                print(f"[HYPERION-GGUF Fase 4] JSD bypassed cleanly ({jsd_report['reason']}).", flush=True)
                        except Exception as _jsd_err:
                            jsd_report = _make_stage_report(
                                enabled=True,
                                applied=False,
                                reason="exception",
                                error=f"{type(_jsd_err).__name__}: {_jsd_err}",
                                patched_tensors=0,
                            )
                            print(
                                f"[HYPERION-GGUF Fase 4] JSD error recorded ({jsd_report['error']}); keeping verified GGUF.",
                                flush=True,
                            )
                    else:
                        jsd_report = _make_stage_report(
                            enabled=False,
                            applied=False,
                            reason="disabled_by_config",
                        )

                    state.mark_stage_done(
                        gguf_out_stage,
                        str(out_gguf),
                        meta={
                            "agd_version": "2.2",
                            "knapsack_version": "5.0.1",
                            "target_size_gb": effective_target_gb,
                            "size_bytes": out_gguf.stat().st_size,
                            "rotation_report": rotation_report,
                            "knapsack_plan": knapsack_summary,
                            "brecq_refiner": brecq_report,
                            "reap_compaction": reap_report,
                            "jsd_distillation": jsd_report,
                            "direct_gguf": direct_gguf_report,
                        },
                    )

                    if recipe.storage.cleanup_intermediates:
                        if inter_gguf.exists():
                            inter_gguf.unlink()
                        if rotated_dir.exists() and gguf_src_dir == rotated_dir:
                            shutil.rmtree(rotated_dir, ignore_errors=True)
                        if reap_dir.exists():
                            shutil.rmtree(reap_dir, ignore_errors=True)

            # Auto-generate ready-to-use Ollama Modelfile alongside the .gguf artifact
            from ultronforge.compress.quantize import generate_ollama_modelfile

            tok_cfg_p = source_dir / "tokenizer_config.json"
            tok_cfg_dict = json.loads(tok_cfg_p.read_text(encoding="utf-8")) if tok_cfg_p.exists() else None
            gen_cfg_p = source_dir / "generation_config.json"
            gen_cfg_dict = json.loads(gen_cfg_p.read_text(encoding="utf-8")) if gen_cfg_p.exists() else None
            modelfile_txt = generate_ollama_modelfile(
                out_gguf.name,
                raw_cfg=raw_cfg,
                tokenizer_cfg=tok_cfg_dict,
                generation_cfg=gen_cfg_dict,
            )
            (staging_dir / "Modelfile").write_text(modelfile_txt, encoding="utf-8")

            sz_gb = out_gguf.stat().st_size / (1024**3)
            ratio = round(profile.source_disk_gb / max(sz_gb, 1e-4), 2) if profile.source_disk_gb > 0 else None
            produced_artifact = {
                "format": target_fmt,
                "path": str(out_gguf),
                "modelfile": str(staging_dir / "Modelfile"),
                "size_gb": round(sz_gb, 3),
                "compression_ratio": ratio,
                "rotation_report": rotation_report,
                "knapsack_plan": knapsack_summary,
                "brecq_refiner": brecq_report,
                "reap_compaction": reap_report,
                "jsd_distillation": jsd_report,
                "direct_gguf": direct_gguf_report,
            }

    # Write clean 1-Output HF Model Card & Manifest with ACTUAL measured size
    write_publish_bundle_metadata(staging_dir, recipe, resolved_base_repo=repo_id, actual_artifact=produced_artifact)
    summary = {
        "name": recipe.name,
        "source_repo": repo_id,
        "architecture": profile.to_dict(),
        "output": produced_artifact,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(staging_dir / "ultron_run_summary.json", summary)
    print(f"\n[UltronForge] 1-to-1 Compression Complete -> {produced_artifact}", flush=True)

    # Publish directly to Hugging Face Hub (resumable chunked upload with automatic network retries!)
    if recipe.publish.push_to_hub and recipe.publish.hub_repo_id:
        api = HfApi(token=token)
        hub_id = recipe.publish.hub_repo_id
        _download_with_retry(api.create_repo, repo_id=hub_id, private=recipe.publish.private, exist_ok=True)
        print(f"[HF Hub] Uploading (resumable) -> https://huggingface.co/{hub_id} ...", flush=True)
        _download_with_retry(
            api.upload_folder,
            folder_path=str(staging_dir),
            repo_id=hub_id,
            repo_type="model",
            commit_message=recipe.publish.commit_message,
            max_retries=5,
        )
        state.mark_stage_done("hf_published", f"https://huggingface.co/{hub_id}")
        print(f"[HF Hub] Published: https://huggingface.co/{hub_id}", flush=True)

    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="UltronForge 1-to-1 GGUF / FP8 Model Quantization Runner")
    parser.add_argument("--recipe", type=str, default=None, help="Path to ForgeRecipe YAML.")
    parser.add_argument("--input", type=str, default=None, help="HF URL, Repo ID, 'ollama run ...', or local path.")
    parser.add_argument("--format", type=str, default="UF-Q4_K_XL", help="Single target output format (e.g. UF-Q4_K_XL, UF-Q3_K_XL, UF-Q5_K_XL, UF-IQ4_XS, ULTRON_GGUF_DYNAMIC, Q4_K_M, FP8_E4M3).")
    parser.add_argument("--tier", type=str, default="balanced_parity", choices=["balanced_parity", "ultra_fidelity", "vram_24gb_fit"], help="Compression tier preset ('vram_24gb_fit' targets ~21 GB for 24 GB GPUs + Q8_0 KV cache).")
    parser.add_argument("--target-size-gb", type=float, default=None, help="Exact target GGUF size in GB for ULTRON_GGUF_DYNAMIC KL-Knapsack solver.")
    parser.add_argument("--target-bpw", type=float, default=None, help="Optional target average bits-per-weight for ULTRON_GGUF_DYNAMIC.")
    parser.add_argument("--direct-gguf", action="store_true", help="Compile safetensors DIRECTLY to GGUF v3 layer-by-layer (zero intermediate GGUF file!).")
    parser.add_argument("--imatrix-mode", type=str, default="auto", choices=["auto", "gpu_only", "cpu", "off"], help="llama-imatrix strategy ('gpu_only' skips slow pure-CPU fallback; 'off' disables imatrix).")
    parser.add_argument("--no-agd", action="store_true", help="Skip pre-quantization AGD gauge transforms / shard copy for faster conversion.")
    parser.add_argument("--no-brecq", action="store_true", help="Skip Fase 2 in-place BRECQ/OBC/DCD block refiner.")
    parser.add_argument("--no-jsd", action="store_true", help="Skip Fase 4 in-place JSD scale refinement.")
    parser.add_argument("--storage", type=str, default="auto", choices=["auto", "local_workspace", "external_mount_spillover", "streaming_shard_by_shard"])
    parser.add_argument("--external-dir", type=str, default="/content/drive/MyDrive/UltronForge_Workspace", help="Optional mounted external storage path for large-model spillover.")
    parser.add_argument("--name", type=str, default=None, help="Output model run name.")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Hugging Face target repo_id ('username/repo-name').")
    parser.add_argument("--private", action="store_true", help="Create private Hugging Face repository.")
    parser.add_argument("--hessian-file", type=str, default=None, help="Optional pre-calibrated activation Hessian .safetensors file for GGUF BRECQ/OBC refinement.")
    parser.add_argument("--auto-hessian-calib", action="store_true", help="Automatically run 1-pass activation Hessian calibration before GGUF refinement.")
    parser.add_argument("--hessian-samples", type=int, default=16, help="Calibration sample count for --auto-hessian-calib.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Explicit opt-in for custom repo Python code.")
    args = parser.parse_args(argv)

    if args.recipe:
        recipe = ForgeRecipe.from_yaml(args.recipe)
    elif args.input:
        from ultronforge.core.storage import extract_model_slug

        slug = args.name or extract_model_slug(args.input)
        recipe = ForgeRecipe(
            name=slug,
            source=ModelSourceSpec(input=args.input, trust_remote_code=args.trust_remote_code),
            storage=StorageConfig(mode=args.storage, external_mount_path=args.external_dir),  # type: ignore[arg-type]
            publish=PublishConfig(push_to_hub=bool(args.push_to_hub), hub_repo_id=args.push_to_hub, private=args.private),
        )
        recipe.compress.tier = args.tier  # type: ignore[assignment]
        recipe.compress.quantization = QuantizationConfig(
            target_format=args.format,
            target_size_gb=args.target_size_gb,
            target_bpw=args.target_bpw,
            direct_gguf_streaming=bool(args.direct_gguf),
            use_imatrix=(args.imatrix_mode != "off"),
            imatrix_mode=args.imatrix_mode,  # type: ignore[arg-type]
            enable_fusable_rotation=not args.no_agd,
            enable_intra_vo_mla_rotation=not args.no_agd,
            enable_swiglu_gauge=not args.no_agd,
            enable_obc_scale_distill=not args.no_brecq,
            enable_on_policy_jsd=not args.no_jsd,
        )
    else:
        parser.error("Provide either --recipe <file.yaml> or --input <model_url_or_ollama>.")

    run_compression_pipeline(
        recipe,
        hessian_file=args.hessian_file,
        auto_hessian_calib=args.auto_hessian_calib,
        hessian_samples=args.hessian_samples,
    )


if __name__ == "__main__":
    main()
