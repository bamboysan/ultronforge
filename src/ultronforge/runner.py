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
from ultronforge.core.storage import ResumeCheckpointState, probe_free_disk_gb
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


def _dequant_fp8_torch(w: Any, scale_inv: Any) -> Any:
    wf = w.float()
    sf = scale_inv.float()
    if sf.ndim == 0 or sf.numel() == 1:
        return wf * sf.reshape(-1)[0]
    r, c = wf.shape
    sr, sc = sf.shape
    bh, bw = max(1, math.ceil(r / sr)), max(1, math.ceil(c / sc))
    return wf * sf.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:r, :c]


def run_compression_pipeline(recipe: ForgeRecipe, *, hf_token: Optional[str] = None) -> dict[str, Any]:
    """Execute the strict 1-Input -> 1-Output high-fidelity compression & HF publishing pipeline."""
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

    # Setup workspace & resumable checkpoint state
    local_base = Path("/content/ultron_work") if Path("/content").exists() else Path(recipe.storage.workspace_dir)
    ext_mount = Path(recipe.storage.external_mount_path)
    req_storage = recipe.storage.mode
    active_root = (ext_mount / recipe.name) if (req_storage == "external_mount_spillover" and ext_mount.parent.exists()) else (local_base / recipe.name)
    active_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(active_root / "hf_cache")

    # Introspect config & index BEFORE downloading weights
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

    # Dynamic DiskGuard: choose storage mode AFTER knowing exact checkpoint size
    free_now = probe_free_disk_gb(active_root)
    storage_mode = req_storage if req_storage != "auto" else "local_workspace"
    if source_dir is None and req_storage == "auto" and weight_index is not None and profile.source_disk_gb * 2.1 > free_now:
        if ext_mount.parent.exists() and probe_free_disk_gb(ext_mount) > profile.source_disk_gb * 2.2:
            active_root = ext_mount / recipe.name
            active_root.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(active_root / "hf_cache")
            storage_mode = "external_mount_spillover"
            print(f"[DiskGuard] Switched to External Spillover -> {active_root}", flush=True)
        else:
            storage_mode = "streaming_shard_by_shard"
            print("[DiskGuard] Switched to Zero-Blob Shard-by-Shard Streaming (crash-safe low disk mode).", flush=True)

    staging_dir = active_root / "publish_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    state = ResumeCheckpointState(active_root / "resume_state.json")
    out_dtype = torch.bfloat16 if qcfg.full_dtype == "bfloat16" else torch.float16
    produced_artifact: dict[str, Any] = {}

    # --- PATH A0: ULTRON-X Breakthrough HSR-Codec (ULTRON_X_SUB10GB / ULTRON_X_EXTREME / ULTRON_X_ULTRA) ---
    if target_fmt.startswith("ULTRON_X_"):
        from ultronforge.compress.ultron_x import compress_checkpoint_ultron_x

        if source_dir is None:
            raw_dir = active_root / "source_checkpoint"
            raw_dir.mkdir(parents=True, exist_ok=True)
            print(f"[ULTRON-X] Acquiring '{repo_id}' (bounded max_workers=2) -> {raw_dir}...", flush=True)
            source_dir = Path(
                _download_with_retry(
                    snapshot_download,
                    repo_id=repo_id,
                    revision=revision,
                    token=token,
                    local_dir=str(raw_dir),
                    max_workers=2,
                    ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*"],
                )
            )
        print(f"[ULTRON-X] Running {target_fmt} HSR-Codec (Shared-Basis DeltaMoE + Base-3 1.58-bit Hadamard + FP16 Salient Rescue)...", flush=True)
        ux_stats = compress_checkpoint_ultron_x(source_dir, staging_dir, mode=target_fmt, group_size=qcfg.group_size)
        if recipe.storage.cleanup_intermediates and source_dir.name == "source_checkpoint":
            shutil.rmtree(source_dir, ignore_errors=True)
        produced_artifact = {
            "format": target_fmt,
            "path": str(staging_dir),
            "size_gb": round(ux_stats["output_mb"] / 1024.0, 4),
            "compression_ratio": ux_stats["compression_ratio"],
            "mean_sqnr_db": ux_stats["mean_sqnr_db"],
        }

    # --- PATH A: Direct Zero-Blob Shard-by-Shard Streaming for FP8 / FULL_BF16 / FULL_FP16 ---
    elif target_fmt in ("FP8_E4M3", "FP8_E5M2", "FULL_BF16", "FULL_FP16") and weight_index is not None and source_dir is None:
        is_fp8_target = target_fmt.startswith("FP8_")
        fp8_dt = torch.float8_e4m3fn if target_fmt == "FP8_E4M3" else torch.float8_e5m2
        if not state.is_stage_done("single_output_done"):
            meta_tmp = active_root / "_meta_tmp"
            _download_with_retry(
                snapshot_download,
                repo_id=repo_id,
                revision=revision,
                token=token,
                local_dir=str(meta_tmp),
                max_workers=2,
                ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"],
            )
            for f in meta_tmp.iterdir():
                if f.is_file():
                    shutil.copy2(f, staging_dir / f.name)
            shutil.rmtree(meta_tmp, ignore_errors=True)

            wmap = weight_index["weight_map"]
            by_shard: dict[str, list[str]] = {}
            for k, sf in wmap.items():
                by_shard.setdefault(sf, []).append(k)

            eph = active_root / "_shard_tmp"
            eph.mkdir(parents=True, exist_ok=True)
            out_wmap: dict[str, str] = {}
            total_b = 0
            shards = sorted(by_shard.keys())

            for idx, sname in enumerate(shards, start=1):
                out_sf = staging_dir / sname
                if state.is_shard_done(sname) and out_sf.exists():
                    for k in by_shard[sname]:
                        if not k.endswith("_scale_inv"):
                            out_wmap[k] = sname
                    continue
                print(f"[Stream {idx}/{len(shards)}] {sname} -> {target_fmt} (free: {probe_free_disk_gb(active_root):.1f} GB)...", flush=True)
                raw_p = Path(_download_with_retry(hf_hub_download, repo_id=repo_id, filename=sname, revision=revision, token=token, local_dir=str(eph)))
                out_t: dict[str, Any] = {}
                with safe_open(str(raw_p), framework="pt", device="cpu") as f:
                    skeys = list(f.keys())
                    for k in skeys:
                        if k.endswith("_scale_inv"):
                            continue
                        t = f.get_tensor(k)
                        if f"{k}_scale_inv" in skeys and t.ndim == 2:
                            t = _dequant_fp8_torch(t, f.get_tensor(f"{k}_scale_inv"))
                        is_prot = any(p in k.lower() for p in ("embed", "lm_head", "norm", ".gate.weight", "mtp"))
                        if is_fp8_target and t.ndim == 2 and not is_prot:
                            sc = t.float().abs().max().clamp(min=1e-6) / 448.0
                            qt = (t.float() / sc).clamp(-448.0, 448.0).to(fp8_dt).contiguous()
                            out_t[k] = qt
                            out_t[f"{k}_scale_inv"] = sc.to(torch.float32).contiguous()
                            out_wmap[k] = sname
                            out_wmap[f"{k}_scale_inv"] = sname
                            total_b += qt.numel() + 4
                        else:
                            ot = t.to(dtype=out_dtype).contiguous()
                            out_t[k] = ot
                            out_wmap[k] = sname
                            total_b += ot.numel() * ot.element_size()
                save_file(out_t, str(out_sf), metadata={"format": "pt", "compressed_by": "UltronForge"})
                del out_t
                _purge_file_and_blob(raw_p)
                shutil.rmtree(active_root / "hf_cache" / "hub", ignore_errors=True)
                state.mark_shard_done(sname)
                gc.collect()

            shutil.rmtree(eph, ignore_errors=True)
            (staging_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": total_b}, "weight_map": out_wmap}, indent=2)
            )
            cfg_out = dict(raw_cfg)
            if is_fp8_target:
                cfg_out["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3" if target_fmt == "FP8_E4M3" else "e5m2"}
            else:
                cfg_out.pop("quantization_config", None)
                cfg_out["torch_dtype"] = qcfg.full_dtype
            (staging_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))
            state.mark_stage_done("single_output_done", str(staging_dir))

        sz_gb = sum(p.stat().st_size for p in staging_dir.glob("*.safetensors")) / (1024**3)
        produced_artifact = {"format": target_fmt, "path": str(staging_dir), "size_gb": round(sz_gb, 3)}

    else:
        # --- PATH B: Local / Full-Checkpoint Acquisition -> Single Target Output (GGUF / HQQ / BNB / Full) ---
        if source_dir is None:
            raw_dir = active_root / "source_checkpoint"
            raw_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Acquire] Downloading '{repo_id}' (bounded max_workers=2) -> {raw_dir}...", flush=True)
            source_dir = Path(
                _download_with_retry(
                    snapshot_download,
                    repo_id=repo_id,
                    revision=revision,
                    token=token,
                    local_dir=str(raw_dir),
                    max_workers=2,
                    ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*"],
                )
            )

        if target_fmt in ("BNB_NF4", "BNB_INT8") or target_fmt.startswith("HQQ_"):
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
            # Single GGUF Output with Pre-Flight Check + Balanced Multi-Domain imatrix + Sensitivity Mixed-Precision
            llama_dir = Path("/content/llama.cpp") if Path("/content").exists() else (active_root / "llama.cpp")
            if not llama_dir.exists():
                print("[GGUF] Cloning and building llama.cpp...", flush=True)
                subprocess.run(f'git clone --depth 1 https://github.com/ggerganov/llama.cpp "{llama_dir}"', shell=True, check=True)
                cuda_flag = "-DGGML_CUDA=ON" if device == "cuda" else "-DGGML_CUDA=OFF"
                subprocess.run(f'cmake -S "{llama_dir}" -B "{llama_dir}/build" {cuda_flag} -DLLAMA_CURL=OFF', shell=True, check=True)
                subprocess.run(f'cmake --build "{llama_dir}/build" --config Release -j 4 --target llama-quantize llama-imatrix', shell=True, check=True)

            inter_type = qcfg.gguf_intermediate_type
            inter_gguf = active_root / f"intermediate-{inter_type}.gguf"
            out_gguf = staging_dir / f"{recipe.name}-{target_fmt}.gguf"

            if target_fmt in ("F16", "BF16"):
                subprocess.run(f'"{sys.executable}" "{llama_dir}/convert_hf_to_gguf.py" "{source_dir}" --outfile "{out_gguf}" --outtype {target_fmt.lower()}', shell=True, check=True)
            else:
                if not inter_gguf.exists():
                    print(f"[GGUF] Converting source -> intermediate ({inter_type})...", flush=True)
                    subprocess.run(f'"{sys.executable}" "{llama_dir}/convert_hf_to_gguf.py" "{source_dir}" --outfile "{inter_gguf}" --outtype {inter_type}', shell=True, check=True)

                imatrix_arg = ""
                if qcfg.use_imatrix and target_fmt not in ("Q8_0", "Q6_K"):
                    calib_txt = active_root / "ultron_calib.txt"
                    calib_txt.write_text("\n\n".join(list(BALANCED_CALIBRATION_CORPUS) * 10), encoding="utf-8")
                    imat_path = active_root / "imatrix.dat"
                    if not imat_path.exists():
                        print("[GGUF] Computing Balanced Multi-Domain imatrix...", flush=True)
                        ngl = "99" if device == "cuda" else "0"
                        subprocess.run(f'"{llama_dir}/build/bin/llama-imatrix" -m "{inter_gguf}" -f "{calib_txt}" -o "{imat_path}" --chunks 48 -ngl {ngl}', shell=True, check=True)
                    if imat_path.exists():
                        imatrix_arg = f'--imatrix "{imat_path}"'

                mix_flags = ""
                if recipe.compress.sensitivity_mixed_precision and target_fmt not in ("Q8_0", "Q6_K"):
                    mix_flags = (
                        f"--output-tensor-type {qcfg.gguf_protect_output_type} "
                        f"--token-embedding-type {qcfg.gguf_protect_embed_type} "
                        f'--tensor-type "attn_v\\.weight={qcfg.gguf_protect_output_type}"'
                    )
                print(f"[GGUF] Quantizing -> {out_gguf.name}...", flush=True)
                subprocess.run(f'"{llama_dir}/build/bin/llama-quantize" {imatrix_arg} {mix_flags} "{inter_gguf}" "{out_gguf}" {target_fmt}', shell=True, check=True)

                if recipe.storage.cleanup_intermediates and inter_gguf.exists():
                    inter_gguf.unlink()

            sz_gb = out_gguf.stat().st_size / (1024**3)
            produced_artifact = {"format": target_fmt, "path": str(out_gguf), "size_gb": round(sz_gb, 3)}

    # Write clean 1-Output HF Model Card & Manifest
    write_publish_bundle_metadata(staging_dir, recipe, resolved_base_repo=repo_id)
    summary = {
        "name": recipe.name,
        "source_repo": repo_id,
        "architecture": profile.to_dict(),
        "output": produced_artifact,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (staging_dir / "ultron_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[UltronForge] 1-to-1 Compression Complete -> {produced_artifact}", flush=True)

    # Publish directly to Hugging Face Hub
    if recipe.publish.push_to_hub and recipe.publish.hub_repo_id:
        api = HfApi(token=token)
        hub_id = recipe.publish.hub_repo_id
        api.create_repo(repo_id=hub_id, private=recipe.publish.private, exist_ok=True)
        print(f"[HF Hub] Uploading -> https://huggingface.co/{hub_id} ...", flush=True)
        if recipe.publish.use_large_folder_upload and hasattr(api, "upload_large_folder"):
            api.upload_large_folder(folder_path=str(staging_dir), repo_id=hub_id, repo_type="model")
        else:
            api.upload_folder(folder_path=str(staging_dir), repo_id=hub_id, commit_message=recipe.publish.commit_message)
        print(f"[HF Hub] Published: https://huggingface.co/{hub_id}", flush=True)

    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="UltronForge 1-to-1 High-Fidelity Model Compression Runner")
    parser.add_argument("--recipe", type=str, default=None, help="Path to ForgeRecipe YAML.")
    parser.add_argument("--input", type=str, default=None, help="HF URL, Repo ID, 'ollama run ...', or local path.")
    parser.add_argument("--format", type=str, default="Q4_K_M", help="Single target output format (e.g. Q4_K_M, IQ4_XS, FP8_E4M3, Q8_0, FULL_BF16).")
    parser.add_argument("--storage", type=str, default="auto", choices=["auto", "local_workspace", "external_mount_spillover", "streaming_shard_by_shard"])
    parser.add_argument("--name", type=str, default=None, help="Output model run name.")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Hugging Face target repo_id ('username/repo-name').")
    parser.add_argument("--private", action="store_true", help="Create private Hugging Face repository.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Explicit opt-in for custom repo Python code.")
    args = parser.parse_args(argv)

    if args.recipe:
        recipe = ForgeRecipe.from_yaml(args.recipe)
    elif args.input:
        slug = (args.name or args.input.split("/")[-1].split(":")[0]).replace(" ", "_")
        recipe = ForgeRecipe(
            name=slug,
            source=ModelSourceSpec(input=args.input, trust_remote_code=args.trust_remote_code),
            storage=StorageConfig(mode=args.storage),  # type: ignore[arg-type]
            publish=PublishConfig(push_to_hub=bool(args.push_to_hub), hub_repo_id=args.push_to_hub, private=args.private),
        )
        recipe.compress.quantization = QuantizationConfig(target_format=args.format)
    else:
        parser.error("Provide either --recipe <file.yaml> or --input <model_url_or_ollama>.")

    run_compression_pipeline(recipe)


if __name__ == "__main__":
    main()
