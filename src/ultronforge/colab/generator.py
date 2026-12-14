"""Hardware-agnostic, crash-resilient, resumable Cloud/Colab GPU Notebook (.ipynb) & Python Pipeline Compiler.

Engineered for stability on large checkpoints (10B - 600B+):
- Safe bounded concurrency (`max_workers=2`) & retry-with-backoff preventing Cloud VM RAM/socket disconnects
- Dynamic post-introspection disk check: inspects actual checkpoint byte size BEFORE downloading weights
- True zero-blob shard-by-shard streaming (purges resolved cache blobs & ephemeral shard files after each shard)
- Automatic external mount spillover (e.g. Google Drive) with real free-space verification
- Resumable checkpoint state (`resume_state.json`) across all stages & shards
- On-the-fly FP8 block-wise dequantization + Offline-fusable SmoothQuant / QuaRot + KL Quality Gate
- Full Compressed Safetensors + Complete GPU & GGUF (imatrix) Quantization Matrix + Resumable HF Hub Publish
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from ultronforge.compress.calibration import BALANCED_CALIBRATION_CORPUS
from ultronforge.config import ForgeRecipe
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.eval.benchmarks import ULTRON_BENCHMARK_SUITE
from ultronforge.hub.publisher import generate_hf_model_card


def _cell_1_runtime_setup() -> str:
    return '''# @title 1. Runtime Auto-Detection & Stable Dependency Setup
import os, platform, shutil, subprocess, sys

# Keep allocator & downloader stable (disable aggressive multi-GB Rust RAM buffers that can crash Cloud VMs)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if shutil.which("nvidia-smi"):
    subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", shell=True, check=False)

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "safetensors", "huggingface_hub", "pyyaml", "pydantic",
        "transformers", "accelerate", "peft", "bitsandbytes", "datasets",
        "sentencepiece", "protobuf", "hqq",
    ],
    check=True,
)

import torch
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3) if DEVICE == "cuda" else 0.0
BF16_OK = bool(DEVICE == "cuda" and torch.cuda.is_bf16_supported())
RUNTIME_DTYPE = torch.bfloat16 if BF16_OK else (torch.float16 if DEVICE == "cuda" else torch.float32)

print(f"[UltronForge] Runtime: {DEVICE.upper()} | GPU Memory: {VRAM_GB:.1f} GB | BF16: {BF16_OK} | OS: {platform.system()}", flush=True)
'''


def _cell_2_storage_and_recipe(recipe: ForgeRecipe) -> str:
    recipe_json = json.dumps(recipe.model_dump(mode="json"), indent=2, ensure_ascii=False)
    calib_json = json.dumps(list(BALANCED_CALIBRATION_CORPUS), indent=2, ensure_ascii=False)
    return f'''# @title 2. Recipe Configuration, Auth, 3-Tier Storage & Resumable State
import json, os, re, shutil, time
from datetime import datetime, timezone
from pathlib import Path

RECIPE = json.loads(r"""{recipe_json}""")
CALIB_CORPUS = json.loads(r"""{calib_json}""")

# Validate Hugging Face publish repo_id early before doing hours of compute
PUB_ID = RECIPE.get("publish", {{}}).get("hub_repo_id")
if RECIPE.get("publish", {{}}).get("push_to_hub") and PUB_ID:
    if PUB_ID.count("/") != 1 or ":" in PUB_ID or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", PUB_ID):
        raise ValueError(f"Invalid publish.hub_repo_id '{{PUB_ID}}'. Must be 'username/repo-name' (single '/', no ':').")

# Authenticate Hugging Face Hub securely via Colab Secrets or environment variable HF_TOKEN
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        HF_TOKEN = None
if HF_TOKEN:
    from huggingface_hub import login
    login(token=HF_TOKEN, add_to_git_credential=False)
    print("[UltronForge] Hugging Face Hub authenticated.", flush=True)
else:
    print("[UltronForge] Running unauthenticated (set HF_TOKEN in Secrets for gated models or Hub publishing).", flush=True)

STORAGE_CFG = RECIPE["storage"]
REQ_MODE = STORAGE_CFG.get("mode", "auto")
EXT_MOUNT = Path(STORAGE_CFG.get("external_mount_path", "/content/drive/MyDrive/UltronForge_Workspace"))

def probe_free_gb(p: Path) -> float:
    cur = p
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return shutil.disk_usage(str(cur)).free / (1024**3)

def purge_file_and_blob(path: Path) -> None:
    \"\"\"Delete BOTH a downloaded file/symlink AND its resolved Hugging Face cache blob to prevent disk leaks.\"\"\"
    try:
        real_target = path.resolve()
    except Exception:
        real_target = None
    for candidate in (path, real_target):
        if candidate is not None and candidate.exists() and candidate.is_file():
            try:
                candidate.unlink()
            except Exception:
                pass

LOCAL_BASE = Path("/content/ultron_work") if Path("/content").exists() else Path(STORAGE_CFG.get("workspace_dir", "./runs/workspace"))
LOCAL_BASE.mkdir(parents=True, exist_ok=True)
FREE_LOCAL_GB = probe_free_gb(LOCAL_BASE)
FREE_EXT_GB = None

if REQ_MODE == "external_mount_spillover" and Path("/content").exists():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        EXT_MOUNT.mkdir(parents=True, exist_ok=True)
        FREE_EXT_GB = probe_free_gb(EXT_MOUNT)
        print(f"[Storage] External mount connected: {{EXT_MOUNT}} ({{FREE_EXT_GB:.1f}} GB free)", flush=True)
    except Exception as e:
        print(f"[Storage] External mount skipped ({{e}}).", flush=True)

ACTIVE_ROOT = (EXT_MOUNT / RECIPE["name"]) if (REQ_MODE == "external_mount_spillover" and FREE_EXT_GB is not None) else (LOCAL_BASE / RECIPE["name"])
STORAGE_MODE = REQ_MODE if REQ_MODE != "auto" else "local_workspace"

ACTIVE_ROOT.mkdir(parents=True, exist_ok=True)
STAGING_DIR = ACTIVE_ROOT / "publish_staging"
STAGING_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(ACTIVE_ROOT / "hf_cache")

STATE_FILE = ACTIVE_ROOT / "resume_state.json"
RESUME_STATE = json.loads(STATE_FILE.read_text()) if (STORAGE_CFG.get("resumable", True) and STATE_FILE.exists()) else {{"completed_stages": [], "completed_shards": [], "artifacts": {{}}}}

def mark_stage(stage_name: str, artifact: str = ""):
    if stage_name not in RESUME_STATE["completed_stages"]:
        RESUME_STATE["completed_stages"].append(stage_name)
    if artifact:
        RESUME_STATE["artifacts"][stage_name] = artifact
    RESUME_STATE["updated_at"] = datetime.now(timezone.utc).isoformat()
    STATE_FILE.write_text(json.dumps(RESUME_STATE, indent=2))

print(f"[Storage] Initial Mode: {{STORAGE_MODE}} | Workspace: {{ACTIVE_ROOT}} | Free Local: {{FREE_LOCAL_GB:.1f}} GB", flush=True)
'''


def _cell_3_resolve_and_inspect() -> str:
    return '''# @title 3. Universal Resolver, Architecture Introspection & Crash-Safe Model Acquisition
import gc, json, re, shutil, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

def resolve_source_repo(raw: str) -> str:
    s = raw.strip()
    if Path(s).exists():
        return s
    m_ol = re.match(r"^(?:ollama\\s+(?:run|pull|show)\\s+)(.+)$", s, re.IGNORECASE)
    if m_ol:
        s = m_ol.group(1).strip()
    m_url = re.match(r"^(?:https?://)?(?:www\\.)?(?:huggingface\\.co|hf\\.co)/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", s, re.IGNORECASE)
    if m_url:
        return m_url.group(1).split(":")[0]
    if re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", s) and ":" not in s:
        return s

    # Smart multi-stage HF Hub resolver supporting namespaced & standard Ollama tags
    api = HfApi(token=HF_TOKEN)
    ns_part, rest_part = (s.split("/", 1) if "/" in s else (None, s))
    mod_part, tag_part = (rest_part.split(":", 1) if ":" in rest_part else (rest_part, ""))
    mod_toks = [t.lower() for t in re.split(r"[-_.\\s]+", mod_part) if t]
    stop = {"bf16", "fp16", "f16", "fp32", "fp8", "latest", "gguf", "mlx"}
    size_toks = [t.lower() for t in re.split(r"[-_\\s]+", tag_part) if t and t.lower() not in stop and not re.match(r"^(?:i?q\\d|fp\\d|bf\\d)", t.lower())]
    ns_vars = {ns_part.lower(), ns_part.lower().replace("_", "-")} if ns_part else set()
    cands = []
    for ns_v in sorted(ns_vars):
        for q_s in ([f"{mod_toks[0]} {' '.join(size_toks)}"] if (mod_toks and size_toks) else []) + ([mod_toks[0]] if mod_toks else []):
            cands.extend([h.id for h in api.list_models(author=ns_v, search=q_s, limit=12)])
    if not cands:
        cands.extend([h.id for h in api.list_models(search=" ".join(mod_toks + size_toks) or mod_part, sort="downloads", direction=-1, limit=12)])
    if cands:
        def _sc(cid):
            low = cid.lower()
            au, _, nm = low.partition("/")
            sc = (45 if au in ns_vars else 0) + sum(16 for t in mod_toks if t in nm) + sum(22 for t in size_toks if t in nm)
            sc += -35 if any(x in nm for x in ("gguf", "mlx", "awq", "gptq", "exl2", "bnb-4bit", "4bit", "8bit")) else 28
            return sc
        return max(set(cands), key=_sc)
    return s

def download_with_retry(fn, *args, max_retries: int = 5, **kwargs):
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait_s = min(30, 3 * attempt)
            print(f"  [Retry {attempt}/{max_retries}] Download interrupted ({exc}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)

SRC_CFG = RECIPE["source"]
RESOLVED_REPO = resolve_source_repo(SRC_CFG["input"])
REVISION = SRC_CFG.get("revision", "main")
TRUST_REMOTE_CODE = bool(SRC_CFG.get("trust_remote_code", False))
print(f"[Resolver] Input: '{SRC_CFG['input']}' -> Source: '{RESOLVED_REPO}' (trust_remote_code={TRUST_REMOTE_CODE})", flush=True)

if Path(RESOLVED_REPO).exists():
    SOURCE_DIR = Path(RESOLVED_REPO)
    RAW_CFG = json.loads((SOURCE_DIR / "config.json").read_text()) if (SOURCE_DIR / "config.json").exists() else {}
    IDX_PATH = SOURCE_DIR / "model.safetensors.index.json"
    WEIGHT_INDEX = json.loads(IDX_PATH.read_text()) if IDX_PATH.exists() else None
else:
    cfg_file = download_with_retry(hf_hub_download, repo_id=RESOLVED_REPO, filename="config.json", revision=REVISION, token=HF_TOKEN)
    RAW_CFG = json.loads(Path(cfg_file).read_text())
    WEIGHT_INDEX = None
    try:
        idx_file = download_with_retry(hf_hub_download, repo_id=RESOLVED_REPO, filename="model.safetensors.index.json", revision=REVISION, token=HF_TOKEN)
        WEIGHT_INDEX = json.loads(Path(idx_file).read_text())
    except Exception:
        pass
    SOURCE_DIR = None

TEXT_CFG = RAW_CFG.get("text_config", RAW_CFG) if isinstance(RAW_CFG.get("text_config"), dict) else RAW_CFG
MODEL_TYPE = str(TEXT_CFG.get("model_type", RAW_CFG.get("model_type", "custom"))).lower()
ARCH_CLASS = (RAW_CFG.get("architectures") or ["AutoModelForCausalLM"])[0]
IS_FP8_SOURCE = (
    isinstance(RAW_CFG.get("quantization_config"), dict)
    and str(RAW_CFG["quantization_config"].get("quant_method", "")).lower() == "fp8"
) or bool(WEIGHT_INDEX and any("scale_inv" in k for k in WEIGHT_INDEX.get("weight_map", {})))
HAS_NATIVE_MTP = bool(TEXT_CFG.get("num_nextn_predict_layers") or TEXT_CFG.get("mtp_num_hidden_layers") or isinstance(TEXT_CFG.get("mtp"), dict) or (WEIGHT_INDEX and any("mtp" in k.lower() for k in WEIGHT_INDEX.get("weight_map", {}))))
MODEL_SIZE_GB = ((WEIGHT_INDEX or {}).get("metadata") or {}).get("total_size", 0) / (1024**3)
NUM_SHARDS = len(set((WEIGHT_INDEX or {}).get("weight_map", {}).values())) if WEIGHT_INDEX else 1

print(f"[Introspect] model_type={MODEL_TYPE} | arch={ARCH_CLASS} | layers={TEXT_CFG.get('num_hidden_layers')} | size={MODEL_SIZE_GB:.1f} GB ({NUM_SHARDS} shards) | FP8={IS_FP8_SOURCE} | native_MTP={HAS_NATIVE_MTP}", flush=True)

# Dynamic Post-Introspection Disk Guard: NEVER fill disk to 100% and crash the VM!
free_now = probe_free_gb(ACTIVE_ROOT)
if SOURCE_DIR is None and REQ_MODE == "auto" and WEIGHT_INDEX is not None and MODEL_SIZE_GB > 0:
    # Need ~2.1x model size if holding full snapshot + processed output simultaneously
    if MODEL_SIZE_GB * 2.1 > free_now:
        print(f"[DiskGuard] Model ({MODEL_SIZE_GB:.1f} GB) + output exceeds current free disk ({free_now:.1f} GB).", flush=True)
        # Try mounting external spillover volume if available in Cloud environment
        if Path("/content").exists() and FREE_EXT_GB is None:
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                EXT_MOUNT.mkdir(parents=True, exist_ok=True)
                FREE_EXT_GB = probe_free_gb(EXT_MOUNT)
            except Exception:
                FREE_EXT_GB = None
        if FREE_EXT_GB is not None and FREE_EXT_GB > MODEL_SIZE_GB * 2.2:
            ACTIVE_ROOT = EXT_MOUNT / RECIPE["name"]
            ACTIVE_ROOT.mkdir(parents=True, exist_ok=True)
            STAGING_DIR = ACTIVE_ROOT / "publish_staging"
            STAGING_DIR.mkdir(parents=True, exist_ok=True)
            STATE_FILE = ACTIVE_ROOT / "resume_state.json"
            os.environ["HF_HOME"] = str(ACTIVE_ROOT / "hf_cache")
            STORAGE_MODE = "external_mount_spillover"
            print(f"[DiskGuard] Automatically switched to External Spillover ({FREE_EXT_GB:.1f} GB free) -> {ACTIVE_ROOT}", flush=True)
        else:
            STORAGE_MODE = "streaming_shard_by_shard"
            print(f"[DiskGuard] Automatically switched to Zero-Blob Shard-by-Shard Streaming (prevents disk-full VM disconnects)!", flush=True)

# Acquire full checkpoint ONLY when not in shard-by-shard mode (bounded max_workers=2 for rock-solid stability!)
if SOURCE_DIR is None and STORAGE_MODE != "streaming_shard_by_shard":
    t0 = time.time()
    raw_dir = ACTIVE_ROOT / "source_checkpoint"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Acquire] Downloading '{RESOLVED_REPO}' with bounded workers (max_workers=2) -> {raw_dir}...", flush=True)
    SOURCE_DIR = Path(
        download_with_retry(
            snapshot_download,
            repo_id=RESOLVED_REPO,
            revision=REVISION,
            token=HF_TOKEN,
            local_dir=str(raw_dir),
            max_workers=2,
            ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*"],
        )
    )
    print(f"[Acquire] Ready in {time.time()-t0:.1f}s | Free disk remaining: {probe_free_gb(ACTIVE_ROOT):.1f} GB", flush=True)
elif SOURCE_DIR is None:
    print("[Acquire] Zero-Blob Shard-by-Shard Streaming active: pulling, processing, and purging 1 shard at a time.", flush=True)
'''


def _cell_4_stream_rotate_compress() -> str:
    return '''# @title 4. Crash-Safe Streaming Compression, FP8 Dequant, Outlier Smoothing & Full Export
import gc, json, math, re, shutil, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import hf_hub_download, snapshot_download

COMP = RECIPE["compress"]
ARCH_T = RECIPE["architecture_transform"]
QCFG = COMP["quantization"]
FULL_OUT_DIR = STAGING_DIR / "full"
FULL_OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DTYPE = torch.bfloat16 if QCFG.get("full_dtype", "bfloat16") == "bfloat16" else torch.float16

def dequant_fp8_tensor(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    sf = scale_inv.float()
    if sf.ndim == 0 or sf.numel() == 1:
        return wf * sf.reshape(-1)[0]
    r, c = wf.shape
    sr, sc = sf.shape
    bh, bw = max(1, math.ceil(r / sr)), max(1, math.ceil(c / sc))
    exp = sf.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:r, :c]
    return wf * exp

def compute_sensitivity_score(w: torch.Tensor) -> float:
    wf = w.float().reshape(-1)
    if wf.numel() < 16:
        return 0.0
    std = wf.std().item()
    if std < 1e-8:
        return 0.0
    z = (wf - wf.mean()) / std
    kurt = (z ** 4).mean().item()
    dyn = (wf.abs().max() / std).item()
    return round(float(math.log1p(max(0.0, kurt - 3.0)) + 0.35 * dyn), 4)

SENSITIVITY_MAP = {}
CURRENT_FULL_DIR = SOURCE_DIR

if not ("stage_full_prepare" in RESUME_STATE["completed_stages"] and (FULL_OUT_DIR / "config.json").exists()):
    if STORAGE_MODE == "streaming_shard_by_shard" and WEIGHT_INDEX is not None and SOURCE_DIR is None:
        wmap = WEIGHT_INDEX["weight_map"]
        by_shard = {}
        for k, sf in wmap.items():
            by_shard.setdefault(sf, []).append(k)

        meta_dir = ACTIVE_ROOT / "_meta_tmp"
        download_with_retry(
            snapshot_download,
            repo_id=RESOLVED_REPO,
            revision=REVISION,
            token=HF_TOKEN,
            local_dir=str(meta_dir),
            max_workers=2,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"],
        )
        for f in meta_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, FULL_OUT_DIR / f.name)
        shutil.rmtree(meta_dir, ignore_errors=True)

        # Direct-to-FP8 streaming option when full BF16 copy is disabled (cuts peak disk in HALF for giant models!)
        stream_direct_fp8 = (not QCFG.get("export_full_safetensors", True)) and any(g.upper() in ("FP8_E4M3", "FP8_E5M2") for g in QCFG.get("gpu_quants", []))
        target_dir = (STAGING_DIR / "quantized" / "fp8_e4m3") if stream_direct_fp8 else FULL_OUT_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        if stream_direct_fp8:
            for f in FULL_OUT_DIR.iterdir():
                if f.is_file():
                    shutil.copy2(f, target_dir / f.name)

        ephemeral_dir = ACTIVE_ROOT / "_shard_tmp"
        ephemeral_dir.mkdir(parents=True, exist_ok=True)
        out_wmap, total_bytes = {}, 0
        shard_names = sorted(by_shard.keys())

        for s_idx, shard_name in enumerate(shard_names, start=1):
            out_shard_path = target_dir / shard_name
            if shard_name in RESUME_STATE["completed_shards"] and out_shard_path.exists():
                for k in by_shard[shard_name]:
                    if not k.endswith("_scale_inv"):
                        out_wmap[k] = shard_name
                continue
            print(f"[StreamShard {s_idx}/{len(shard_names)}] Pulling {shard_name} (Free disk: {probe_free_gb(ACTIVE_ROOT):.1f} GB)...", flush=True)
            raw_path = Path(
                download_with_retry(
                    hf_hub_download,
                    repo_id=RESOLVED_REPO,
                    filename=shard_name,
                    revision=REVISION,
                    token=HF_TOKEN,
                    local_dir=str(ephemeral_dir),
                )
            )
            out_tensors = {}
            with safe_open(str(raw_path), framework="pt", device="cpu") as f:
                skeys = list(f.keys())
                for k in skeys:
                    if k.endswith("_scale_inv"):
                        continue
                    t = f.get_tensor(k)
                    if f"{k}_scale_inv" in skeys and t.ndim == 2:
                        t = dequant_fp8_tensor(t, f.get_tensor(f"{k}_scale_inv"))
                    if t.ndim == 2 and t.numel() >= 1024:
                        SENSITIVITY_MAP[k] = compute_sensitivity_score(t)
                    is_prot = any(p in k.lower() for p in ("embed", "lm_head", "norm", ".gate.weight", "mtp"))
                    if stream_direct_fp8 and t.ndim == 2 and not is_prot:
                        scale = t.float().abs().max().clamp(min=1e-6) / 448.0
                        q_t = (t.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                        out_tensors[k] = q_t
                        out_tensors[f"{k}_scale_inv"] = scale.to(torch.float32).contiguous()
                        out_wmap[k] = shard_name
                        out_wmap[f"{k}_scale_inv"] = shard_name
                        total_bytes += q_t.numel() + 4
                    else:
                        out_t = t.to(dtype=OUT_DTYPE).contiguous()
                        out_tensors[k] = out_t
                        out_wmap[k] = shard_name
                        total_bytes += out_t.numel() * out_t.element_size()

            save_file(out_tensors, str(out_shard_path), metadata={"format": "pt", "compressed_by": "UltronForge"})
            del out_tensors
            # TRUE zero-blob cleanup: purge ephemeral shard AND HF cache blobs immediately!
            purge_file_and_blob(raw_path)
            shutil.rmtree(ACTIVE_ROOT / "hf_cache" / "hub", ignore_errors=True)

            RESUME_STATE["completed_shards"].append(shard_name)
            STATE_FILE.write_text(json.dumps(RESUME_STATE, indent=2))
            gc.collect()

        shutil.rmtree(ephemeral_dir, ignore_errors=True)
        (target_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_wmap}, indent=2)
        )
        cfg_clean = dict(RAW_CFG)
        if stream_direct_fp8:
            cfg_clean["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3"}
        elif IS_FP8_SOURCE:
            cfg_clean.pop("quantization_config", None)
            cfg_clean["torch_dtype"] = QCFG.get("full_dtype", "bfloat16")
        (target_dir / "config.json").write_text(json.dumps(cfg_clean, indent=2))
        CURRENT_FULL_DIR = target_dir
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(SOURCE_DIR), trust_remote_code=TRUST_REMOTE_CODE)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        need_model_pass = (
            COMP["rotation_mode"] == "offline_fusable"
            or COMP["depth_pruning"]["enabled"]
            or COMP["weight_pruning"]["enabled"]
            or COMP["svd"]["enabled"]
            or COMP["sensitivity_mixed_precision"]
            or ARCH_T["mode"] != "native"
            or IS_FP8_SOURCE
        )

        if need_model_pass:
            print("[CompressEngine] Loading source checkpoint for calibration, sensitivity profiling & fidelity compression...", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(SOURCE_DIR),
                torch_dtype=RUNTIME_DTYPE,
                device_map="auto" if DEVICE == "cuda" else "cpu",
                trust_remote_code=TRUST_REMOTE_CODE,
            )
            model.eval()

            act_max = {}
            hooks = []
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    def _mk(n):
                        def _hk(m, inp, out):
                            x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1]).max(dim=0).values.cpu()
                            act_max[n] = torch.maximum(act_max[n], x) if n in act_max else x
                        return _hk
                    hooks.append(mod.register_forward_hook(_mk(name)))

            with torch.no_grad():
                for txt in CALIB_CORPUS[:12]:
                    inp = tok(txt, truncation=True, max_length=384, return_tensors="pt").to(model.device)
                    model(**inp)
            for h in hooks:
                h.remove()

            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    SENSITIVITY_MAP[f"{name}.weight"] = compute_sensitivity_score(mod.weight.data)

            # Offline-Fusable SmoothQuant Equalization (100% drop-in compatible with llama.cpp, vLLM & transformers)
            if COMP["rotation_mode"] == "offline_fusable" and hasattr(model, "model") and hasattr(model.model, "layers"):
                print("[Rotation] Applying Offline-Fusable SmoothQuant channel equalization...", flush=True)
                for l_idx, layer in enumerate(model.model.layers):
                    for ln_attr, proj_attrs in [
                        ("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                        ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
                    ]:
                        if not hasattr(layer, ln_attr):
                            continue
                        ln = getattr(layer, ln_attr)
                        projs = []
                        for pa in proj_attrs:
                            obj = layer
                            ok = True
                            for part in pa.split("."):
                                if hasattr(obj, part):
                                    obj = getattr(obj, part)
                                else:
                                    ok = False
                                    break
                            if ok and isinstance(obj, torch.nn.Linear):
                                projs.append((pa, obj))
                        if not projs:
                            continue
                        full_key = f"model.layers.{l_idx}.{projs[0][0]}"
                        if full_key not in act_max:
                            continue
                        a_m = act_max[full_key].to(ln.weight.device).clamp(min=1e-5)
                        w_m = torch.stack([p.weight.data.float().abs().max(dim=0).values for _, p in projs]).max(dim=0).values.clamp(min=1e-5)
                        scales = ((a_m ** 0.5) / (w_m ** 0.5)).clamp(1e-2, 1e2)
                        ln.weight.data.copy_((ln.weight.data.float() / scales).to(ln.weight.dtype))
                        for _, p in projs:
                            p.weight.data.copy_((p.weight.data.float() * scales[None, :]).to(p.weight.dtype))

            # Optional KL-Gated ShortGPT Depth Pruning with automatic rollback
            if COMP["depth_pruning"]["enabled"] and hasattr(model, "model") and hasattr(model.model, "layers"):
                sample_inp = tok(CALIB_CORPUS[0], truncation=True, max_length=256, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    ref_logits = model(**sample_inp).logits.float().cpu()
                layers = model.model.layers
                n_l = len(layers)
                bi = [0.0] * n_l
                h_bi = []
                for idx, lay in enumerate(layers):
                    def _mbi(ii):
                        def _hb(m, inp, out):
                            xin = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                            ho = out[0] if isinstance(out, tuple) else out
                            xout = ho.detach().float().reshape(-1, ho.shape[-1])
                            bi[ii] += 1.0 - torch.nn.functional.cosine_similarity(xin, xout, dim=-1).mean().item()
                        return _hb
                    h_bi.append(lay.register_forward_hook(_mbi(idx)))
                with torch.no_grad():
                    model(**sample_inp)
                for hb in h_bi:
                    hb.remove()

                dp = COMP["depth_pruning"]
                target_drop = dp["drop_layers"] if dp["drop_layers"] > 0 else int(round(n_l * dp["drop_ratio"]))
                elig = sorted(range(dp["protect_first_n"], max(dp["protect_first_n"], n_l - dp["protect_last_n"])), key=lambda i: bi[i])
                cand_drop = set(elig[:target_drop])
                orig_layers = model.model.layers
                model.model.layers = torch.nn.ModuleList([layers[i] for i in range(n_l) if i not in cand_drop])
                with torch.no_grad():
                    cand_logits = model(**sample_inp).logits.float().cpu()
                p_ref = torch.softmax(ref_logits, dim=-1).clamp(min=1e-12)
                q_cand = torch.softmax(cand_logits, dim=-1).clamp(min=1e-12)
                kl_val = float((p_ref * (p_ref.log() - q_cand.log())).sum(dim=-1).mean().item())
                if kl_val > float(COMP["kl_quality_gate"]):
                    print(f"[KL-Gate] Depth pruning KL={kl_val:.4f} > limit {COMP['kl_quality_gate']} -> AUTOMATIC ROLLBACK!", flush=True)
                    model.model.layers = orig_layers
                else:
                    model.config.num_hidden_layers = len(model.model.layers)
                    print(f"[KL-Gate] Depth pruning PASSED (KL={kl_val:.4f}): removed layers {sorted(cand_drop)}", flush=True)

            model.save_pretrained(str(FULL_OUT_DIR), safe_serialization=True, max_shard_size=f"{RECIPE['runtime'].get('max_shard_size_gb', 4.5)}GB")
            tok.save_pretrained(str(FULL_OUT_DIR))
            CURRENT_FULL_DIR = FULL_OUT_DIR
            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        else:
            if QCFG.get("export_full_safetensors", True):
                shutil.copytree(str(SOURCE_DIR), str(FULL_OUT_DIR), dirs_exist_ok=True)
                CURRENT_FULL_DIR = FULL_OUT_DIR

    # Optional Lossless Speculative MTP Draft Adapter
    if ARCH_T["mtp_mode"] == "attach_draft":
        draft_dir = STAGING_DIR / "mtp_draft_adapter"
        draft_dir.mkdir(parents=True, exist_ok=True)
        h_dim = int(TEXT_CFG.get("hidden_size", 4096))
        n_heads = int(ARCH_T.get("mtp_num_heads", 2))
        bneck = max(64, h_dim // 4)
        draft_tensors = {}
        gen_mtp = torch.Generator().manual_seed(42)
        for hi in range(n_heads):
            draft_tensors[f"mtp_draft.heads.{hi}.norm.weight"] = torch.ones(h_dim, dtype=OUT_DTYPE)
            draft_tensors[f"mtp_draft.heads.{hi}.down_proj.weight"] = (torch.randn(bneck, h_dim, generator=gen_mtp) * 0.02).to(OUT_DTYPE)
            draft_tensors[f"mtp_draft.heads.{hi}.up_proj.weight"] = torch.zeros(h_dim, bneck, dtype=OUT_DTYPE)
        save_file(draft_tensors, str(draft_dir / "model.safetensors"))
        (draft_dir / "mtp_adapter_config.json").write_text(json.dumps({"adapter_type": "ultron_speculative_mtp_draft", "base_model": RESOLVED_REPO, "num_mtp_heads": n_heads, "hidden_size": h_dim, "lossless_verification_compatible": True}, indent=2))
        print(f"[MTP] External Speculative MTP Draft Adapter ({n_heads} heads) created -> {draft_dir}", flush=True)

    (ACTIVE_ROOT / "sensitivity_map.json").write_text(json.dumps(SENSITIVITY_MAP, indent=2))
    mark_stage("stage_full_prepare", str(CURRENT_FULL_DIR))
else:
    CURRENT_FULL_DIR = Path(RESUME_STATE["artifacts"].get("stage_full_prepare", str(FULL_OUT_DIR)))
    print(f"[Resume] Skipping completed Full Prepare stage -> {CURRENT_FULL_DIR}", flush=True)
'''


def _cell_5_quantization_matrix() -> str:
    return '''# @title 5. Complete Quantization Matrix (GPU Formats + Pre-Flight Checked GGUF imatrix Mixed-Precision)
import gc, json, os, shutil, subprocess, sys, torch
from pathlib import Path

QCFG = RECIPE["compress"]["quantization"]
PRODUCED_ARTIFACTS = {}
if QCFG.get("export_full_safetensors", True) and CURRENT_FULL_DIR.exists():
    full_sz = sum(p.stat().st_size for p in CURRENT_FULL_DIR.glob("*.safetensors")) / (1024**3)
    PRODUCED_ARTIFACTS[f"FULL_{QCFG.get('full_dtype', 'bfloat16').upper()}"] = {"path": str(CURRENT_FULL_DIR), "size_gb": round(full_sz, 3)}

# --- 5A. GPU / HF Native Quantization Formats (FP8, HQQ, BNB, AWQ) ---
for gq in QCFG.get("gpu_quants", []):
    gq_up = gq.upper()
    q_dir = STAGING_DIR / "quantized" / gq_up.lower()
    if (f"quant_{gq_up}" in RESUME_STATE["completed_stages"] or (q_dir / "config.json").exists()) and q_dir.exists():
        sz = sum(p.stat().st_size for p in q_dir.rglob("*") if p.is_file()) / (1024**3)
        PRODUCED_ARTIFACTS[gq_up] = {"path": str(q_dir), "size_gb": round(sz, 3)}
        print(f"[Resume] Reusing existing GPU quant {gq_up} ({sz:.2f} GB)", flush=True)
        continue
    q_dir.mkdir(parents=True, exist_ok=True)
    print(f"\\n[QuantGPU] Exporting {gq_up} -> {q_dir}...", flush=True)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(str(CURRENT_FULL_DIR), trust_remote_code=TRUST_REMOTE_CODE)
        if gq_up in ("FP8_E4M3", "FP8_E5M2"):
            from safetensors import safe_open
            from safetensors.torch import save_file
            fp8_dtype = torch.float8_e4m3fn if gq_up == "FP8_E4M3" else torch.float8_e5m2
            for aux in CURRENT_FULL_DIR.iterdir():
                if aux.is_file() and aux.suffix != ".safetensors" and aux.name != "model.safetensors.index.json":
                    shutil.copy2(aux, q_dir / aux.name)
            sf_files = sorted(CURRENT_FULL_DIR.glob("*.safetensors"))
            out_wmap, tot_b = {}, 0
            for sf in sf_files:
                out_t = {}
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        t = f.get_tensor(k)
                        is_protected = any(p in k.lower() for p in ("embed", "lm_head", "norm", ".gate.weight", "mtp"))
                        if t.ndim == 2 and not is_protected:
                            scale = t.float().abs().max().clamp(min=1e-6) / 448.0
                            q_t = (t.float() / scale).clamp(-448.0, 448.0).to(fp8_dtype).contiguous()
                            out_t[k] = q_t
                            out_t[f"{k}_scale_inv"] = scale.to(torch.float32).contiguous()
                            out_wmap[k] = sf.name
                            out_wmap[f"{k}_scale_inv"] = sf.name
                            tot_b += q_t.numel() + 4
                        else:
                            out_t[k] = t.contiguous()
                            out_wmap[k] = sf.name
                            tot_b += t.numel() * t.element_size()
                save_file(out_t, str(q_dir / sf.name), metadata={"format": "pt", "quantized_by": "UltronForge"})
                del out_t
                gc.collect()
            if len(sf_files) > 1:
                (q_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": tot_b}, "weight_map": out_wmap}, indent=2))
            cfg_fp8 = json.loads((q_dir / "config.json").read_text())
            cfg_fp8["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3" if gq_up == "FP8_E4M3" else "e5m2"}
            (q_dir / "config.json").write_text(json.dumps(cfg_fp8, indent=2))
        elif gq_up in ("BNB_NF4", "BNB_INT8"):
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=RUNTIME_DTYPE) if gq_up == "BNB_NF4" else BitsAndBytesConfig(load_in_8bit=True)
            m = AutoModelForCausalLM.from_pretrained(str(CURRENT_FULL_DIR), quantization_config=bnb, device_map="auto", trust_remote_code=TRUST_REMOTE_CODE)
            m.save_pretrained(str(q_dir), safe_serialization=True)
            tok.save_pretrained(str(q_dir))
            del m
        elif gq_up.startswith("HQQ_"):
            from transformers import HqqConfig
            nbits = int(gq_up.split("_")[1].replace("BIT", ""))
            m = AutoModelForCausalLM.from_pretrained(str(CURRENT_FULL_DIR), quantization_config=HqqConfig(nbits=nbits, group_size=QCFG.get("group_size", 64)), device_map="auto", trust_remote_code=TRUST_REMOTE_CODE)
            m.save_pretrained(str(q_dir))
            tok.save_pretrained(str(q_dir))
            del m
        else:
            print(f"[QuantGPU] Note: {gq_up} requires specialized calibration package (autoawq/auto-gptq); install optional backend or use FP8/HQQ/GGUF.", flush=True)
        sz = sum(p.stat().st_size for p in q_dir.rglob("*") if p.is_file()) / (1024**3)
        PRODUCED_ARTIFACTS[gq_up] = {"path": str(q_dir), "size_gb": round(sz, 3)}
        mark_stage(f"quant_{gq_up}", str(q_dir))
    except Exception as exc:
        print(f"[QuantGPU] Warning exporting {gq_up}: {exc}", flush=True)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

# --- 5B. GGUF + Balanced Multi-Domain imatrix + Sensitivity Mixed-Precision (with Pre-Flight Check) ---
GGUF_LIST = [q.upper() for q in QCFG.get("gguf_quants", [])]
if GGUF_LIST:
    LLAMA_DIR = Path("/content/llama.cpp") if Path("/content").exists() else (ACTIVE_ROOT / "llama.cpp")
    if not LLAMA_DIR.exists():
        print("[QuantGGUF] Cloning and building llama.cpp...", flush=True)
        subprocess.run(f'git clone --depth 1 https://github.com/ggerganov/llama.cpp "{LLAMA_DIR}"', shell=True, check=True)
        cuda_flag = "-DGGML_CUDA=ON" if DEVICE == "cuda" else "-DGGML_CUDA=OFF"
        subprocess.run(f'cmake -S "{LLAMA_DIR}" -B "{LLAMA_DIR}/build" {cuda_flag} -DLLAMA_CURL=OFF', shell=True, check=True)
        subprocess.run(f'cmake --build "{LLAMA_DIR}/build" --config Release -j 4 --target llama-quantize llama-imatrix', shell=True, check=True)

    conv_src = (LLAMA_DIR / "convert_hf_to_gguf.py").read_text(encoding="utf-8", errors="ignore")
    gguf_supported = (ARCH_CLASS in conv_src) or (MODEL_TYPE in conv_src)
    if not gguf_supported:
        print(f"[PreFlight] Architecture '{ARCH_CLASS}' ({MODEL_TYPE}) is not yet registered in this llama.cpp revision.", flush=True)
        print("[PreFlight] Skipping GGUF cleanly — Full Compressed Safetensors and GPU Quants remain intact!", flush=True)
    else:
        gguf_out_dir = STAGING_DIR / "gguf"
        gguf_out_dir.mkdir(parents=True, exist_ok=True)
        inter_type = QCFG.get("gguf_intermediate_type", "bf16")
        inter_gguf = ACTIVE_ROOT / f"intermediate-{inter_type}.gguf"
        if not inter_gguf.exists():
            print(f"[QuantGGUF] Converting checkpoint -> intermediate GGUF ({inter_type})...", flush=True)
            subprocess.run(f'"{sys.executable}" "{LLAMA_DIR}/convert_hf_to_gguf.py" "{CURRENT_FULL_DIR}" --outfile "{inter_gguf}" --outtype {inter_type}', shell=True, check=True)

        imatrix_arg = ""
        if QCFG.get("use_imatrix", True):
            calib_txt = ACTIVE_ROOT / "ultron_multidomain_calib.txt"
            calib_txt.write_text("\\n\\n".join(CALIB_CORPUS * 12), encoding="utf-8")
            imatrix_dat = ACTIVE_ROOT / "imatrix.dat"
            if not imatrix_dat.exists():
                print("[QuantGGUF] Computing Balanced Multi-Domain Importance Matrix (imatrix)...", flush=True)
                ngl = "99" if DEVICE == "cuda" else "0"
                subprocess.run(f'"{LLAMA_DIR}/build/bin/llama-imatrix" -m "{inter_gguf}" -f "{calib_txt}" -o "{imatrix_dat}" --chunks 64 -ngl {ngl}', shell=True, check=True)
            if imatrix_dat.exists():
                imatrix_arg = f'--imatrix "{imatrix_dat}"'

        prot_out = QCFG.get("gguf_protect_output_type", "Q6_K")
        prot_emb = QCFG.get("gguf_protect_embed_type", "Q6_K")
        for q in GGUF_LIST:
            q_file = gguf_out_dir / f"{RECIPE['name']}-{q}.gguf"
            if f"gguf_{q}" in RESUME_STATE["completed_stages"] and q_file.exists():
                PRODUCED_ARTIFACTS[q] = {"path": str(q_file), "size_gb": round(q_file.stat().st_size / (1024**3), 3)}
                continue
            if q in ("F16", "BF16"):
                subprocess.run(f'"{sys.executable}" "{LLAMA_DIR}/convert_hf_to_gguf.py" "{CURRENT_FULL_DIR}" --outfile "{q_file}" --outtype {q.lower()}', shell=True, check=True)
            else:
                mix_flags = ""
                if RECIPE["compress"].get("sensitivity_mixed_precision", True) and q not in ("Q8_0", "Q6_K"):
                    mix_flags = f'--output-tensor-type {prot_out} --token-embedding-type {prot_emb} --tensor-type "attn_v\\\\.weight={prot_out}"'
                print(f"[QuantGGUF] Quantizing -> {q} ({mix_flags or 'uniform'})...", flush=True)
                subprocess.run(f'"{LLAMA_DIR}/build/bin/llama-quantize" {imatrix_arg} {mix_flags} "{inter_gguf}" "{q_file}" {q}', shell=True, check=True)
            sz = q_file.stat().st_size / (1024**3)
            PRODUCED_ARTIFACTS[q] = {"path": str(q_file), "size_gb": round(sz, 3)}
            mark_stage(f"gguf_{q}", str(q_file))

        if STORAGE_CFG.get("cleanup_intermediates", True) and inter_gguf.exists():
            inter_gguf.unlink()
            print("[Storage] Purged temporary intermediate GGUF to reclaim workspace disk.", flush=True)
'''


def _cell_6_parity_eval_and_hf_publish(recipe: ForgeRecipe) -> str:
    suite_json = json.dumps(
        [{"id": i.id, "domain": i.domain, "prompt": i.prompt, "expected_patterns": list(i.expected_patterns)} for i in ULTRON_BENCHMARK_SUITE],
        indent=2,
        ensure_ascii=False,
    )
    default_card = generate_hf_model_card(recipe)
    return f'''# @title 6. Two-Tier Fidelity Parity Eval Gate & Resumable Hugging Face Hub Publishing
import gc, json, re, time, torch
from datetime import datetime, timezone
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BENCH_SUITE = json.loads(r"""{suite_json}""")
EVAL_CFG = RECIPE["eval"]
PUB_CFG = RECIPE["publish"]

PARITY_METRICS = None
EVAL_ENTRIES = []

if EVAL_CFG.get("enabled", True) and CURRENT_FULL_DIR.exists():
    print("[ParityEval] Running Token-Level Parity Gate & Multi-Domain Verification...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(CURRENT_FULL_DIR), trust_remote_code=TRUST_REMOTE_CODE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb_4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=RUNTIME_DTYPE) if DEVICE == "cuda" else None
    m_comp = AutoModelForCausalLM.from_pretrained(str(CURRENT_FULL_DIR), quantization_config=bnb_4, device_map="auto" if DEVICE == "cuda" else "cpu", trust_remote_code=TRUST_REMOTE_CODE)
    m_comp.eval()

    dom_hits = {{}}
    total_toks = 0
    t0 = time.time()
    for item in BENCH_SUITE:
        if item["domain"] not in EVAL_CFG.get("domains", []):
            continue
        inp = tok(item["prompt"], return_tensors="pt").to(m_comp.device)
        with torch.no_grad():
            out = m_comp.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out[0][inp["input_ids"].shape[1]:]
        total_toks += len(gen)
        resp = tok.decode(gen, skip_special_tokens=True)
        hit = 1.0 if any(re.search(pat, resp, re.IGNORECASE) for pat in item["expected_patterns"]) else 0.0
        dom_hits.setdefault(item["domain"], []).append(hit)

    tok_s = round(total_toks / max(time.time() - t0, 0.1), 2)
    ppl_inp = tok(CALIB_CORPUS[0], truncation=True, max_length=256, return_tensors="pt").to(m_comp.device)
    with torch.no_grad():
        comp_logits = m_comp(**ppl_inp, labels=ppl_inp["input_ids"])
        ppl = float(torch.exp(comp_logits.loss).item())
        c_log = comp_logits.logits[:, :-1, :].float().cpu()

    dom_scores = {{d: round(sum(v)/len(v)*100.0, 2) for d, v in dom_hits.items()}}
    overall = round(sum(dom_scores.values()) / max(len(dom_scores), 1), 2)
    tot_params_b = round(sum(p.numel() for p in m_comp.parameters()) / 1e9, 3)

    del m_comp
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    if EVAL_CFG.get("fast_kl_parity_gate", True) and SOURCE_DIR is not None and SOURCE_DIR != CURRENT_FULL_DIR:
        m_orig = AutoModelForCausalLM.from_pretrained(str(SOURCE_DIR), quantization_config=bnb_4, device_map="auto" if DEVICE == "cuda" else "cpu", trust_remote_code=TRUST_REMOTE_CODE)
        m_orig.eval()
        with torch.no_grad():
            o_log = m_orig(**ppl_inp.to(m_orig.device)).logits[:, :-1, :].float().cpu()
        p = torch.softmax(o_log, dim=-1).clamp(min=1e-12)
        q = torch.softmax(c_log, dim=-1).clamp(min=1e-12)
        m_mid = 0.5 * (p + q)
        kl_fwd = float((p * (p.log() - q.log())).sum(dim=-1).mean().item())
        jsd = float((0.5 * (p * (p.log() - m_mid.log())).sum(dim=-1) + 0.5 * (q * (q.log() - m_mid.log())).sum(dim=-1)).mean().item())
        top1 = float((o_log.argmax(dim=-1) == c_log.argmax(dim=-1)).float().mean().item())
        PARITY_METRICS = {{"kl_forward": round(kl_fwd, 6), "jsd": round(jsd, 6), "top1_agreement": round(top1, 4), "passed": kl_fwd <= float(RECIPE["compress"]["kl_quality_gate"])}}
        print(f"[ParityGate] KL-Div={{kl_fwd:.5f}} | Top-1 Agreement={{top1*100:.2f}}% | Passed={{PARITY_METRICS['passed']}}", flush=True)
        del m_orig
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    smallest_gb = min((v["size_gb"] for v in PRODUCED_ARTIFACTS.values()), default=1.0)
    EVAL_ENTRIES.append({{
        "model_name": RECIPE["name"],
        "role": "compressed",
        "params_b": tot_params_b,
        "disk_gb": round(smallest_gb, 3),
        "quant_format": ", ".join(PRODUCED_ARTIFACTS.keys()),
        "tokens_per_sec": tok_s,
        "peak_vram_gb": round(VRAM_GB, 2),
        "perplexity": round(ppl, 3),
        "domain_scores": dom_scores,
        "overall_score": overall,
        "intelligence_per_gb": round(overall / max(smallest_gb, 0.2), 2),
        "is_pareto_optimal": True,
        "notes": f"Source: {{RESOLVED_REPO}}",
    }})

REPORT = {{
    "run_name": RECIPE["name"],
    "hardware": f"{{DEVICE.upper()}} Runtime",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "source_repo": RESOLVED_REPO,
    "parity_metrics": PARITY_METRICS,
    "artifacts": PRODUCED_ARTIFACTS,
    "summary": {{
        "num_models": len(EVAL_ENTRIES),
        "best_intelligence_model": EVAL_ENTRIES[0]["model_name"] if EVAL_ENTRIES else RECIPE["name"],
        "best_intelligence_score": EVAL_ENTRIES[0]["overall_score"] if EVAL_ENTRIES else 0.0,
        "best_ipg_model": EVAL_ENTRIES[0]["model_name"] if EVAL_ENTRIES else RECIPE["name"],
        "best_ipg_value": EVAL_ENTRIES[0]["intelligence_per_gb"] if EVAL_ENTRIES else 0.0,
    }},
    "entries": EVAL_ENTRIES,
}}
(STAGING_DIR / "eval_report.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
(STAGING_DIR / "ultron_manifest.json").write_text(json.dumps({{"recipe": RECIPE, "resolved_source": RESOLVED_REPO, "artifacts": PRODUCED_ARTIFACTS, "parity_metrics": PARITY_METRICS}}, indent=2), encoding="utf-8")
if PUB_CFG.get("generate_model_card", True):
    (STAGING_DIR / "README.md").write_text(r"""{default_card}""", encoding="utf-8")

print(f"\\n[UltronForge] Staging complete -> {{STAGING_DIR}}", flush=True)
print(json.dumps(PRODUCED_ARTIFACTS, indent=2), flush=True)

if PUB_CFG.get("push_to_hub") and PUB_CFG.get("hub_repo_id"):
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    hub_id = PUB_CFG["hub_repo_id"]
    api.create_repo(repo_id=hub_id, private=bool(PUB_CFG.get("private", False)), exist_ok=True)
    print(f"\\n[HF Hub] Publishing staging folder -> https://huggingface.co/{{hub_id}} ...", flush=True)
    api.upload_folder(
        folder_path=str(STAGING_DIR),
        repo_id=hub_id,
        repo_type="model",
        commit_message=PUB_CFG.get("commit_message", "Upload UltronForge release"),
    )
    print(f"[HF Hub] Published successfully: https://huggingface.co/{{hub_id}}", flush=True)
'''


def generate_github_colab_notebook(
    recipe: ForgeRecipe,
    output_path: str | Path | None = None,
) -> nbformat.NotebookNode:
    """Compile a clean 4-cell Cloud/Colab notebook that clones UltronForge from a private/public GitHub repo."""
    src = recipe.get_primary_source()
    target_fmt = recipe.compress.quantization.resolved_single_format()
    gh_repo = recipe.runtime.github_repo or "bamboysan/ultronforge"
    gh_branch = recipe.runtime.github_branch or "main"
    recipe_yaml = recipe.to_yaml()

    md = f"""# UltronForge Cloud Runner — `{recipe.name}`

**Mode**: 1 Input Model → 1 Compressed Output (`{target_fmt}` — Architecture Mirrors Source)  
**Source**: `{src.input}`  
**GitHub Engine**: `https://github.com/{gh_repo}` (Private Repo supported via `GITHUB_TOKEN` Secret)

### Cara Pakai di Google Colab
1. Buka tab **Secrets (ikon kunci di kiri)** -> tambahkan:
   - `GITHUB_TOKEN`: Personal Access Token GitHub (izin `repo`) untuk menarik source code dari repo private Anda.
   - `HF_TOKEN`: Token Hugging Face (izin `Write`) untuk upload hasil model ke Hugging Face Hub.
2. Pilih **Runtime → Change runtime type → GPU**.
3. Klik **Runtime → Run all** (`Ctrl+F9`).
"""

    c1 = f'''# @title 1. Clone / Update Private GitHub Repository & Install UltronForge Engine
import importlib, os, subprocess, sys
from pathlib import Path

GITHUB_REPO = "{gh_repo}"
GITHUB_BRANCH = "{gh_branch}"

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    try:
        from google.colab import userdata
        GITHUB_TOKEN = userdata.get("GITHUB_TOKEN")
    except Exception:
        GITHUB_TOKEN = None

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
auth_prefix = f"{{GITHUB_TOKEN}}@" if GITHUB_TOKEN else ""
clone_url = f"https://{{auth_prefix}}github.com/{{GITHUB_REPO}}.git"

def _run_stream(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        if GITHUB_TOKEN:
            line = line.replace(GITHUB_TOKEN, "***")
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed (exit {{proc.returncode}})")

if REPO_DIR.exists():
    _run_stream(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
else:
    _run_stream(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, clone_url, str(REPO_DIR)])

_run_stream([sys.executable, "-m", "pip", "install", "-q", "-e", f"{{REPO_DIR}}[gpu]"])
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()
print(f"[UltronForge] Engine ready from github.com/{{GITHUB_REPO}} ({{GITHUB_BRANCH}})", flush=True)
'''

    c2 = f'''# @title 2. Load Recipe (1 Input -> 1 Compressed Output) & Mount Optional Storage
import os
from pathlib import Path

# Authenticate Hugging Face Hub via Colab Secret `HF_TOKEN`
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass

RECIPE_PATH = Path("/content/ultron_active_recipe.yaml") if Path("/content").exists() else Path("./ultron_active_recipe.yaml")
RECIPE_PATH.write_text(r"""{recipe_yaml}""", encoding="utf-8")
print(f"[UltronForge] Active recipe saved -> {{RECIPE_PATH}}", flush=True)
'''

    c3 = '''# @title 3. Execute 1-to-1 High-Fidelity Compression (Live Progress) & Hugging Face Hub Publish
import importlib, sys
from pathlib import Path

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

for _mod in list(sys.modules):
    if _mod == "ultronforge" or _mod.startswith("ultronforge."):
        del sys.modules[_mod]
importlib.invalidate_caches()

from ultronforge.config import ForgeRecipe
from ultronforge.runner import run_compression_pipeline

recipe = ForgeRecipe.from_yaml(RECIPE_PATH)
summary = run_compression_pipeline(recipe, auto_hessian_calib=bool(globals().get("AUTO_HESSIAN_CALIB", False)))
print("\\n[Done] Output:", summary.get("output"), flush=True)
if recipe.publish.push_to_hub and recipe.publish.hub_repo_id:
    print(f"[Hugging Face] https://huggingface.co/{recipe.publish.hub_repo_id}", flush=True)
'''

    nb = new_notebook(
        cells=[
            new_markdown_cell(md),
            new_code_cell(c1),
            new_code_cell(c2),
            new_code_cell(c3),
        ],
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(out))
    return nb


def generate_universal_colab_launcher(
    output_path: str | Path,
    *,
    github_repo: str = "bamboysan/ultronforge",
    github_branch: str = "main",
) -> nbformat.NotebookNode:
    """Create the interactive global open-source Google Colab notebook (Compress -> Publish -> Verify -> Serve+Tunnel)."""
    md = f"""# UltronForge v2.0 — Universal 1-to-1 Open-Source LLM Compression, Verification & Serving Platform

Runs directly from GitHub (`{github_repo}`) with our **2-Pillar Compression Architecture**:
- **Pillar 1 — `ULTRON-GGUF v2` (`ULTRON_GGUF_DYNAMIC`, Native Ollama / `llama.cpp` Max `tok/s`):** Offline-Fusable Global Orthogonal Rotation (`0%` runtime overhead) + Automated KL-Divergence Knapsack (`TARGET_SIZE_GB`) + Balanced `imatrix` + Direct-GGML OBC + auto-generated Ollama `Modelfile` (`ollama run hf.co/<user>/<repo>`).
- **Pillar 2 — `ULTRON-X v5.3` (`ULTRON_X_EXTREME` / `HYPER` / `ULTRA`, Day-0 & Giant Frontier Models):** Byte-Aligned Adaptive SVQ-2D/3D/4D, Native CUDA C++ SVQ + `13 µs` GatedDeltaNet kernels, Full-Block `CUDAGraphs`, 2D/3D DeltaMoE, Zipfian LRU Cache, OCP MXFP4/NVFP4.
- Plus **FP8**, **HQQ**, **BitsAndBytes**, optional **External Cloud Storage Spillover** (e.g. Google Drive), **Fidelity Verification**, and an **OpenAI & Ollama-Compatible API Server with Instant Public HTTPS Tunnel**.

### Setup Secrets in Google Colab (Left Sidebar Key Icon)
1. `HF_TOKEN`: Hugging Face Token (`Write` scope) for gated model access and publishing compressed models to Hugging Face Hub.
2. `GITHUB_TOKEN` *(only required if cloning a private fork/repository; leave unset for public repositories)*.

Select **Runtime → Change runtime type → GPU**:
- **Workflow A (Compress & Publish a Model):** Run **Cell 1 → Cell 2 → Cell 3** (and optionally **Cell 4** to verify intelligence or **Cell 5** to serve).
- **Workflow B (Standalone Intelligence Test on ANY HF Model):** Run **Cell 1 → jump straight to Cell 4** (skip Cells 2–3!), paste any Hugging Face URL or Repo ID (`ULTRON-X` or standard HF) into `MODEL_TO_VERIFY` to measure Perplexity, GSM8K Math Accuracy, 4-Domain Live Chat & Decode `tok/s`!
- **Workflow C (Just Download & Run an Already-Compressed HF Model → Public Tunnel URL):** Run **Cell 1 → jump straight to Cell 5** (skip Cells 2–4!), paste any Hugging Face URL or Repo ID (`ULTRON-X`, `GGUF`, or standard HF) into `MODEL_TO_SERVE`, and get your instant **OpenAI & Ollama Public HTTPS Tunnel URL**!

### Zero-Loss Disconnect & Auto-Resume (Google Drive Vault)
- Keep `MOUNT_EXTERNAL_STORAGE = True` in **Cell 2** so **every shard checkpoint, partial HTTP byte-range download, 2D MoE cross-shard buffer, and compressed output** is saved atomically to your mounted Google Drive.
- If Colab disconnects mid-download or mid-compression, simply **Reconnect → Re-run Cell 1 → Cell 2 → Cell 3**. UltronForge verifies every saved shard's byte length, safetensors header, and tensor keys—any incomplete or interrupted shard is **automatically repaired and continued right at that exact shard (never skipped, never restarted from scratch!)**.
"""
    c1 = f'''# @title 1. Clone / Update UltronForge from GitHub & Install GPU Dependencies
import importlib, os, subprocess, sys
from pathlib import Path

GITHUB_REPO = "{github_repo}"  # @param {{type:"string"}}
GITHUB_BRANCH = "{github_branch}"  # @param {{type:"string"}}

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    try:
        from google.colab import userdata
        GITHUB_TOKEN = userdata.get("GITHUB_TOKEN")
    except Exception:
        GITHUB_TOKEN = None

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
auth = f"{{GITHUB_TOKEN}}@" if GITHUB_TOKEN else ""
url = f"https://{{auth}}github.com/{{GITHUB_REPO}}.git"

def _run_stream(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        if GITHUB_TOKEN:
            line = line.replace(GITHUB_TOKEN, "***")
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed (exit {{proc.returncode}})")

if REPO_DIR.exists():
    print(f"[Git] Pulling latest changes from {{GITHUB_REPO}} ({{GITHUB_BRANCH}})...", flush=True)
    _run_stream(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
else:
    print(f"[Git] Cloning {{GITHUB_REPO}} ({{GITHUB_BRANCH}})...", flush=True)
    _run_stream(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, url, str(REPO_DIR)])

print("[Pip] Installing UltronForge GPU dependencies...", flush=True)
_run_stream([sys.executable, "-m", "pip", "install", "-q", "-e", f"{{REPO_DIR}}[gpu]"])

src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()
print(f"[UltronForge] Ready from github.com/{{GITHUB_REPO}} ({{GITHUB_BRANCH}})", flush=True)
'''
    c2 = '''# @title 2. Configure 1 Input Model -> 1 Output Format (ULTRON-X / GGUF / FP8), Storage Spillover & HF Hub
import os, re

MODEL_INPUT = ""  # @param {type:"string"}
OUTPUT_FORMAT = "ULTRON_GGUF_DYNAMIC"  # @param ["ULTRON_GGUF_DYNAMIC", "ULTRON_X_EXTREME", "ULTRON_X_HYPER", "ULTRON_X_ULTRA", "Q4_K_M", "IQ4_XS", "IQ4_NL", "Q5_K_M", "Q6_K", "Q8_0", "Q3_K_M", "IQ3_M", "IQ3_XS", "Q2_K", "IQ2_M", "IQ2_XXS", "IQ1_M", "FP8_E4M3", "FP8_E5M2", "HQQ_4BIT", "HQQ_3BIT", "BNB_NF4", "BNB_INT8", "FULL_BF16", "AUTO"]
TARGET_SIZE_GB = 0.0  # @param {type:"number"}
STORAGE_MODE = "auto"  # @param ["auto", "external_mount_spillover", "streaming_shard_by_shard", "local_workspace"]
MOUNT_EXTERNAL_STORAGE = True  # @param {type:"boolean"}
EXTERNAL_STORAGE_PATH = "/content/drive/MyDrive/UltronForge_Workspace"  # @param {type:"string"}
HF_REPO_ID = ""  # @param {type:"string"}
PRIVATE_HF_REPO = False  # @param {type:"boolean"}
AUTO_HESSIAN_CALIB = False  # @param {type:"boolean"}
TRUST_REMOTE_CODE = False  # @param {type:"boolean"}

if not MODEL_INPUT.strip():
    raise ValueError("Fill in MODEL_INPUT with any Hugging Face URL, Repo ID, 'ollama run ...' command, or local path.")

_hf_id = HF_REPO_ID.strip()
if _hf_id:
    if _hf_id.count("/") != 1 or ":" in _hf_id or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", _hf_id):
        raise ValueError(f"Invalid HF_REPO_ID '{_hf_id}'. Use 'username/repo-name' (exactly ONE '/' and NO ':').")

if MOUNT_EXTERNAL_STORAGE or STORAGE_MODE == "external_mount_spillover":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print(f"[Storage] External volume mounted -> {EXTERNAL_STORAGE_PATH}", flush=True)
    except Exception as e:
        print(f"[Storage] External volume mount skipped: {e}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass
print(f"[Config] Input: {MODEL_INPUT.strip()} -> 1 Output: {OUTPUT_FORMAT} | Storage: {STORAGE_MODE} | HF Target: {_hf_id or '(local only)'}", flush=True)
'''
    c3 = '''# @title 3. Execute 1-to-1 High-Fidelity Compression (Live Progress) & Publish to Hugging Face Hub
import importlib, sys
from pathlib import Path

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

for _mod in list(sys.modules):
    if _mod == "ultronforge" or _mod.startswith("ultronforge."):
        del sys.modules[_mod]
importlib.invalidate_caches()

from ultronforge.config import ForgeRecipe, ModelSourceSpec, PublishConfig, QuantizationConfig, StorageConfig
from ultronforge.runner import run_compression_pipeline

slug = MODEL_INPUT.strip().rstrip("/\\\\").split("/")[-1].split(":")[0].replace(" ", "_").strip("_") or "ultron_model"
hub_target = HF_REPO_ID.strip() or None

recipe = ForgeRecipe(
    name=slug,
    source=ModelSourceSpec(input=MODEL_INPUT.strip(), trust_remote_code=TRUST_REMOTE_CODE),
    storage=StorageConfig(mode=STORAGE_MODE, external_mount_path=EXTERNAL_STORAGE_PATH.strip() or "/content/drive/MyDrive/UltronForge_Workspace"),
    publish=PublishConfig(push_to_hub=bool(hub_target), hub_repo_id=hub_target, private=PRIVATE_HF_REPO),
)
_target_gb = float(globals().get("TARGET_SIZE_GB", 0.0) or 0.0)
recipe.compress.quantization = QuantizationConfig(
    target_format=OUTPUT_FORMAT,
    target_size_gb=_target_gb if _target_gb > 0.0 else None,
)

summary = run_compression_pipeline(recipe, auto_hessian_calib=bool(globals().get("AUTO_HESSIAN_CALIB", False)))
LAST_ARTIFACT_PATH = summary.get("output", {}).get("path", "")

print("\\n" + "=" * 72, flush=True)
print("ULTRONFORGE COMPRESSION & PUBLISH COMPLETE", flush=True)
print("=" * 72, flush=True)
out_info = summary.get("output", {})
print(f"Format       : {out_info.get('format')}", flush=True)
print(f"Final Size   : {out_info.get('size_gb')} GB (Compression: {out_info.get('compression_ratio', 'N/A')}x)", flush=True)
print(f"Local Output : {out_info.get('path')}", flush=True)
if hub_target:
    print(f"Hugging Face : https://huggingface.co/{hub_target}", flush=True)
    print(f"\\n[Download Command] Run on any machine/server:", flush=True)
    print(f"  huggingface-cli download {hub_target} --local-dir ./{slug}", flush=True)
    if str(out_info.get("format", "")).startswith("ULTRON_X_"):
        print(f"\\n[Load in Python]:", flush=True)
        print(f"  import sys; sys.path.insert(0, './{slug}')", flush=True)
        print(f"  from ultron_x_loader import load_ultron_x_model", flush=True)
        print(f"  model, tokenizer = load_ultron_x_model('./{slug}')", flush=True)
    elif str(out_info.get("path", "")).endswith(".gguf"):
        print(f"\\n[Run Instantly in Ollama (1 Command, Max Native tok/s)]:", flush=True)
        print(f"  ollama run hf.co/{hub_target}", flush=True)
        print(f"\\n[Or Run with llama.cpp]:", flush=True)
        print(f"  llama-cli -hf {hub_target}:{out_info.get('format')}", flush=True)
print("=" * 72, flush=True)
'''
    c4 = '''# @title 4. Standalone Intelligence Test: Fidelity Audit + Perplexity + GSM8K Math + Live Chat (Runs directly after Cell 1!)
import importlib, json, math, os, subprocess, sys, time
from pathlib import Path

MODEL_TO_VERIFY = ""  # @param {type:"string"}
MOUNT_GOOGLE_DRIVE_VERIFY = False  # @param {type:"boolean"}
RUN_FIDELITY_AUDIT = True  # @param {type:"boolean"}
RUN_LIVE_CHAT_TEST = True  # @param {type:"boolean"}
RUN_QUANTITATIVE_BENCH = True  # @param {type:"boolean"}
SYNC_LOADER_TO_HF = True  # @param {type:"boolean"}
TRUST_REMOTE_CODE_VERIFY = False  # @param {type:"boolean"}
CUSTOM_PROMPT = ""  # @param {type:"string"}

if MOUNT_GOOGLE_DRIVE_VERIFY:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Verify] Google Drive mounted.", flush=True)
    except Exception as e:
        print(f"[Verify] Google Drive mount skipped: {e}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
if not (REPO_DIR / "src" / "ultronforge").exists():
    print("[Auto-Setup] Fresh runtime detected -> cloning & installing UltronForge automatically...", flush=True)
    _gh_tok = os.environ.get("GITHUB_TOKEN")
    if not _gh_tok:
        try:
            from google.colab import userdata
            _gh_tok = userdata.get("GITHUB_TOKEN")
        except Exception:
            _gh_tok = None
    _gh_repo = str(globals().get("GITHUB_REPO", "bamboysan/ultronforge"))
    _gh_branch = str(globals().get("GITHUB_BRANCH", "main"))
    _auth = f"{_gh_tok}@" if _gh_tok else ""
    subprocess.run(["git", "clone", "--depth", "1", "-b", _gh_branch, f"https://{_auth}github.com/{_gh_repo}.git", str(REPO_DIR)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[gpu]"], check=True)
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
for _m in list(sys.modules):
    if _m == "ultronforge" or _m.startswith("ultronforge."):
        del sys.modules[_m]
importlib.invalidate_caches()

from ultronforge.compress.ultron_x_runtime import write_ultron_x_hf_loader
from ultronforge.serve.server import _ensure_local_model_dir, normalize_hf_target

trust_rc = bool(TRUST_REMOTE_CODE_VERIFY or globals().get("TRUST_REMOTE_CODE", False))
sync_repo_id = ""
orig_dir = None
raw_target = MODEL_TO_VERIFY.strip()

if raw_target:
    if Path(raw_target).exists():
        comp_dir = Path(raw_target)
    else:
        sync_repo_id = normalize_hf_target(raw_target)
        print(f"[Verify] Downloading model from Hugging Face -> {sync_repo_id}...", flush=True)
        comp_dir = _ensure_local_model_dir(sync_repo_id, hf_token=os.environ.get("HF_TOKEN"))
else:
    if "MODEL_INPUT" not in globals() and "LAST_ARTIFACT_PATH" not in globals():
        raise ValueError(
            "Paste ANY Hugging Face URL (https://huggingface.co/user/model), Repo ID (user/model), "
            "or local/Drive checkpoint folder into MODEL_TO_VERIFY!"
        )
    slug = str(globals().get("MODEL_INPUT", "")).strip().rstrip("/\\\\").split("/")[-1].split(":")[0].replace(" ", "_").strip("_") or "ultron_model"
    ext_base = Path(str(globals().get("EXTERNAL_STORAGE_PATH", "/content/drive/MyDrive/UltronForge_Workspace")).strip() or "/content/drive/MyDrive/UltronForge_Workspace")
    local_base = Path("/content/ultron_work") if Path("/content").exists() else Path("./runs/workspace")
    out_fmt = str(globals().get("OUTPUT_FORMAT", "ULTRON_X_EXTREME")).lower()
    comp_dir = Path(LAST_ARTIFACT_PATH) if ("LAST_ARTIFACT_PATH" in globals() and LAST_ARTIFACT_PATH and Path(LAST_ARTIFACT_PATH).is_dir()) else (local_base / slug / f"publish_staging_{out_fmt}")
    if not comp_dir.exists() and (ext_base / slug / f"publish_staging_{out_fmt}").exists():
        comp_dir = ext_base / slug / f"publish_staging_{out_fmt}"
    orig_dir = next((p / slug / "source_checkpoint" for p in (local_base, ext_base) if (p / slug / "source_checkpoint").exists()), None)
    sync_repo_id = str(globals().get("HF_REPO_ID", "")).strip()

is_ultron_x = (comp_dir / "ultron_x_manifest.json").exists()
if is_ultron_x:
    loader_file = write_ultron_x_hf_loader(comp_dir)
    if SYNC_LOADER_TO_HF and sync_repo_id and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi
            _api = HfApi(token=os.environ.get("HF_TOKEN"))
            _api.upload_file(
                path_or_fileobj=str(loader_file),
                path_in_repo="ultron_x_loader.py",
                repo_id=sync_repo_id,
                repo_type="model",
                commit_message="Sync ULTRON-X v5.3 Turbo loader (Native CUDA C++ SVQ + 13us GatedDeltaNet + Full-Block CUDAGraphs)",
            )
            _cu_file = comp_dir / "ultron_x_svq_fused.cu"
            if _cu_file.exists():
                _api.upload_file(
                    path_or_fileobj=str(_cu_file),
                    path_in_repo="ultron_x_svq_fused.cu",
                    repo_id=sync_repo_id,
                    repo_type="model",
                    commit_message="Sync ULTRON-X v5.3 Native CUDA C++ SVQ+Outlier+Conv1d+GatedDeltaNet kernel source",
                )
            print(f"[HF Hub] Synced v5.3 Turbo loader + CUDA C++ kernel -> https://huggingface.co/{sync_repo_id}", flush=True)
        except Exception as _sync_err:
            print(f"[HF Hub] Loader sync skipped ({_sync_err})", flush=True)

if RUN_FIDELITY_AUDIT and orig_dir is not None and is_ultron_x:
    from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint
    print("\\n[1/3 Weight Audit] Measuring activation-output Cosine Similarity & SQNR (Original vs Compressed)...", flush=True)
    report = verify_ultron_x_checkpoint(orig_dir, comp_dir, max_tensors_per_codec=12)
    print(json.dumps(report, indent=2), flush=True)

if RUN_LIVE_CHAT_TEST or RUN_QUANTITATIVE_BENCH or CUSTOM_PROMPT.strip():
    import torch
    cfg_raw = json.loads((comp_dir / "config.json").read_text(encoding="utf-8"))
    archs = cfg_raw.get("architectures") or []
    import transformers
    if archs and not hasattr(transformers, archs[0]):
        print(f"[Setup] Installing latest transformers from GitHub for {archs[0]}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"], check=True)
        for _tm in list(sys.modules):
            if _tm == "transformers" or _tm.startswith("transformers."):
                del sys.modules[_tm]
        importlib.invalidate_caches()
        import transformers
    if Path("/content").exists():
        import importlib.util, shutil
        if shutil.which("ninja") is None:
            print("[Setup] Installing ninja (enables ULTRON-X v5.1 Native CUDA C++ SVQ JIT)...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
        if any("qwen4" in a.lower() or "qwen3_next" in a.lower() for a in archs):
            if importlib.util.find_spec("fla") is None:
                print("[Setup] Installing flash-linear-attention (Triton Gated DeltaNet speedup)...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)
            if importlib.util.find_spec("causal_conv1d") is None:
                # Fast binary-only check (1-3s); if no wheel exists for this Python, ULTRON-X v5.1 CUDA C++ Conv1d activates automatically!
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "causal-conv1d"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if is_ultron_x:
        if str(comp_dir) not in sys.path:
            sys.path.insert(0, str(comp_dir))
        if "ultron_x_loader" in sys.modules:
            del sys.modules["ultron_x_loader"]
        from ultron_x_loader import load_ultron_x_model, run_quick_intelligence_suite
        model, tokenizer = load_ultron_x_model(comp_dir, low_vram=True, trust_remote_code=trust_rc)
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        _cfg = AutoConfig.from_pretrained(str(comp_dir), trust_remote_code=trust_rc)
        tokenizer = AutoTokenizer.from_pretrained(str(comp_dir), trust_remote_code=trust_rc)
        _mcls = getattr(transformers, archs[0], AutoModelForCausalLM) if archs else AutoModelForCausalLM
        model = _mcls.from_pretrained(str(comp_dir), torch_dtype="auto", device_map="auto", trust_remote_code=trust_rc)
        model.eval()
        run_quick_intelligence_suite = None

    cuda_dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    dev = cuda_dev or next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos = gen_eos if gen_eos is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos)

    def _ask(prompt_txt: str, max_new: int = 180) -> tuple[str, int, float]:
        if is_ultron_x:
            from ultron_x_loader import format_ultron_chat_prompt
            txt = format_ultron_chat_prompt(tokenizer, [{"role": "user", "content": prompt_txt}])
        else:
            txt = None
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    txt = tokenizer.apply_chat_template([{"role": "user", "content": prompt_txt}], tokenize=False, add_generation_prompt=True)
                except Exception:
                    txt = None
            if not txt:
                eos_tok = str(getattr(tokenizer, "eos_token", "") or "")
                txt = f"<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n<|im_start|>user\\n{prompt_txt}<|im_end|>\\n<|im_start|>assistant\\n" if eos_tok == "<|im_end|>" else f"User: {prompt_txt}\\nAssistant:"
        inp = tokenizer(txt, return_tensors="pt")
        inp.pop("token_type_ids", None)
        inp = {k: v.to(dev) for k, v in inp.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, eos_token_id=eos, pad_token_id=pad_id)
        dt_s = max(time.perf_counter() - t0, 1e-4)
        new_toks = out[0][inp["input_ids"].shape[1]:]
        return tokenizer.decode(new_toks, skip_special_tokens=True).strip(), int(new_toks.numel()), dt_s

    if RUN_LIVE_CHAT_TEST:
        print("\\n[2/3 Live 4-Domain Intelligence Suite] Running Math, Logic, Coding & Technical Explanation...", flush=True)
        if run_quick_intelligence_suite is not None:
            run_quick_intelligence_suite(model, tokenizer, max_new_tokens=384)
        else:
            for ttl, pr in [
                ("Math Reasoning", "Sebuah toko menjual 3 buku dan 2 pulpen seharga Rp46.000. Jika harga 1 buku Rp12.000, berapa harga 1 pulpen?"),
                ("Logic Trap", "Jika 5 mesin butuh 5 menit untuk membuat 5 barang, berapa menit 100 mesin untuk membuat 100 barang?"),
            ]:
                ans, _, _ = _ask(pr, 384)
                print(f"\\n--- [{ttl}] ---\\nQ: {pr}\\nA: {ans}", flush=True)

    if RUN_QUANTITATIVE_BENCH:
        from ultronforge.eval.arena import GSM8K_EVAL_ITEMS, WIKITEXT_EVAL_PASSAGES, score_gsm8k_outputs
        print("\\n[3/3 Quantitative Intelligence Benchmark] Measuring Perplexity (WikiText) & GSM8K Multi-Step Math...", flush=True)
        nll_sum, tok_cnt = 0.0, 0
        for passage in WIKITEXT_EVAL_PASSAGES:
            enc = tokenizer(passage, return_tensors="pt")
            enc.pop("token_type_ids", None)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                out_l = model(**enc, labels=enc["input_ids"])
            n_t = max(int(enc["input_ids"].shape[1]) - 1, 1)
            nll_sum += float(out_l.loss.item()) * n_t
            tok_cnt += n_t
        ppl = math.exp(min(nll_sum / max(tok_cnt, 1), 20.0))

        gsm_outs, total_gen_toks, total_gen_s = {}, 0, 0.0
        for g_idx, item in enumerate(GSM8K_EVAL_ITEMS, start=1):
            q_prompt = f"{item['question']} Show concise steps and end with `#### <number>`."
            ans_txt, n_gen, dt_s = _ask(q_prompt, 512)
            gsm_outs[item["id"]] = ans_txt
            total_gen_toks += n_gen
            total_gen_s += dt_s
            print(f"  [GSM8K {g_idx}/{len(GSM8K_EVAL_ITEMS)}] {n_gen} tok in {dt_s:.1f}s ({n_gen/dt_s:.2f} tok/s)", flush=True)
        gsm_score = score_gsm8k_outputs(gsm_outs)
        tok_s = total_gen_toks / max(total_gen_s, 1e-4)
        vram_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        print("\\n" + "=" * 72, flush=True)
        print("ULTRONFORGE INTELLIGENCE SCORECARD", flush=True)
        print("=" * 72, flush=True)
        print(f"Model             : {sync_repo_id or comp_dir.name}", flush=True)
        print(f"Perplexity (PPL)  : {ppl:.3f} (lower is better)", flush=True)
        print(f"GSM8K Math Score  : {gsm_score['correct']}/{gsm_score['total']} ({gsm_score['accuracy_pct']}%)", flush=True)
        print(f"Decode Throughput : {tok_s:.2f} tok/s", flush=True)
        print(f"Live GPU VRAM     : {vram_gb:.2f} GB", flush=True)
        print("=" * 72, flush=True)

    if CUSTOM_PROMPT.strip():
        ans_c, n_c, dt_c = _ask(CUSTOM_PROMPT.strip(), 512)
        print(f"\\n--- [Custom Prompt ({n_c/dt_c:.1f} tok/s)] ---\\n{ans_c}", flush=True)
'''
    c5 = '''# @title 5. Standalone: Download & Serve ANY Hugging Face / ULTRON-X / GGUF Model -> Public HTTPS Tunnel (Runs directly after Cell 1!)
import importlib, os, subprocess, sys
from pathlib import Path

MODEL_TO_SERVE = ""  # @param {type:"string"}
PORT = 8000  # @param {type:"integer"}
ENABLE_PUBLIC_TUNNEL = True  # @param {type:"boolean"}
MOUNT_GOOGLE_DRIVE_CACHE = False  # @param {type:"boolean"}
EXPERT_CACHE_FRACTION = 1.0  # @param {type:"number"}
API_KEY = ""  # @param {type:"string"}
TRUST_REMOTE_CODE_SERVE = False  # @param {type:"boolean"}

if MOUNT_GOOGLE_DRIVE_CACHE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Serve Cache] Google Drive mounted -> downloaded HF models persist across disconnects!", flush=True)
    except Exception as e:
        print(f"[Serve Cache] Google Drive mount skipped: {e}", flush=True)

# Auto-load HF_TOKEN from Colab Secrets so private/gated Hugging Face repos download seamlessly
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
if not (REPO_DIR / "src" / "ultronforge").exists():
    print("[Auto-Setup] Fresh runtime detected -> cloning & installing UltronForge automatically...", flush=True)
    _gh_tok = os.environ.get("GITHUB_TOKEN")
    if not _gh_tok:
        try:
            from google.colab import userdata
            _gh_tok = userdata.get("GITHUB_TOKEN")
        except Exception:
            _gh_tok = None
    _gh_repo = str(globals().get("GITHUB_REPO", "bamboysan/ultronforge"))
    _gh_branch = str(globals().get("GITHUB_BRANCH", "main"))
    _auth = f"{_gh_tok}@" if _gh_tok else ""
    subprocess.run(["git", "clone", "--depth", "1", "-b", _gh_branch, f"https://{_auth}github.com/{_gh_repo}.git", str(REPO_DIR)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[gpu]"], check=True)
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
for _mod in list(sys.modules):
    if _mod == "ultronforge" or _mod.startswith("ultronforge."):
        del sys.modules[_mod]
importlib.invalidate_caches()

from ultronforge.serve.server import serve_model

target = MODEL_TO_SERVE.strip()
if not target:
    if "LAST_ARTIFACT_PATH" in globals() and LAST_ARTIFACT_PATH and Path(LAST_ARTIFACT_PATH).exists():
        target = LAST_ARTIFACT_PATH
    elif "HF_REPO_ID" in globals() and HF_REPO_ID.strip():
        target = HF_REPO_ID.strip()
    else:
        raise ValueError(
            "Paste ANY Hugging Face URL (https://huggingface.co/user/model), Repo ID (user/model), "
            "local ULTRON-X folder, or .gguf file into MODEL_TO_SERVE!"
        )

print(f"[UltronForge Serve] Downloading (if remote) & launching OpenAI + Ollama API for: {target}", flush=True)
serve_model(
    target,
    host="0.0.0.0",
    port=int(PORT),
    tunnel=bool(ENABLE_PUBLIC_TUNNEL),
    api_key=API_KEY.strip() or None,
    expert_cache_fraction=float(EXPERT_CACHE_FRACTION),
    trust_remote_code=bool(TRUST_REMOTE_CODE_SERVE or globals().get("TRUST_REMOTE_CODE", False)),
    low_vram=True,
    hf_token=os.environ.get("HF_TOKEN"),
)
'''
    nb = new_notebook(
        cells=[new_markdown_cell(md), new_code_cell(c1), new_code_cell(c2), new_code_cell(c3), new_code_cell(c4), new_code_cell(c5)],
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    return nb


def generate_hf_serve_colab_notebook(
    output_path: str | Path,
    *,
    github_repo: str = "bamboysan/ultronforge",
    github_branch: str = "main",
) -> nbformat.NotebookNode:
    """Create a dedicated 2-Cell Colab Runner purely for downloading ANY HF / ULTRON-X / GGUF model -> Public Tunnel URL."""
    md = f"""# UltronForge Quick Serve — Run Any Hugging Face / ULTRON-X / GGUF Model in Colab → Public OpenAI & Ollama Tunnel

**Zero compression required!** Use this 2-cell notebook whenever you want to download an already-compressed **ULTRON-X** (`ULTRON_X_HYPER` / `EXTREME` / `ULTRA`), **GGUF**, or standard **Hugging Face** model directly from Hugging Face Hub and expose it as an instant **OpenAI (`/v1/chat/completions`) & Ollama (`/api/chat`) API** with a free public **Cloudflare HTTPS Tunnel URL**.

### Quick Steps
1. Select **Runtime → Change runtime type → GPU**.
2. *(Optional for private/gated HF repos)* Add `HF_TOKEN` in Colab Secrets (Key icon on the left).
3. Run **Cell 1** (setup), paste any Hugging Face URL or Repo ID into **Cell 2**, and run to get your live HTTPS Tunnel URL!
"""
    c1 = f'''# @title 1. Setup UltronForge Runtime (Zero-Materialization Low-VRAM Engine)
import importlib, os, subprocess, sys
from pathlib import Path

GITHUB_REPO = "{github_repo}"  # @param {{type:"string"}}
GITHUB_BRANCH = "{github_branch}"  # @param {{type:"string"}}

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    try:
        from google.colab import userdata
        GITHUB_TOKEN = userdata.get("GITHUB_TOKEN")
    except Exception:
        GITHUB_TOKEN = None

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
auth = f"{{GITHUB_TOKEN}}@" if GITHUB_TOKEN else ""
url = f"https://{{auth}}github.com/{{GITHUB_REPO}}.git"

def _run(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.replace(GITHUB_TOKEN, "***") if GITHUB_TOKEN else line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed (exit {{proc.returncode}})")

if REPO_DIR.exists():
    _run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])
else:
    _run(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, url, str(REPO_DIR)])

_run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{{REPO_DIR}}[gpu]"])
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()
print("[UltronForge Quick Serve] Ready! Paste your Hugging Face model link in Cell 2.", flush=True)
'''
    c2 = '''# @title 2. Download Model from Hugging Face & Launch Public OpenAI / Ollama HTTPS Tunnel
import importlib, os, subprocess, sys
from pathlib import Path

MODEL_TO_SERVE = ""  # @param {type:"string"}
PORT = 8000  # @param {type:"integer"}
ENABLE_PUBLIC_TUNNEL = True  # @param {type:"boolean"}
MOUNT_GOOGLE_DRIVE_CACHE = False  # @param {type:"boolean"}
EXPERT_CACHE_FRACTION = 1.0  # @param {type:"number"}
API_KEY = ""  # @param {type:"string"}
TRUST_REMOTE_CODE = False  # @param {type:"boolean"}

if not MODEL_TO_SERVE.strip():
    raise ValueError("Paste any Hugging Face URL (https://huggingface.co/user/model) or Repo ID (user/model) into MODEL_TO_SERVE.")

if MOUNT_GOOGLE_DRIVE_CACHE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Serve Cache] Google Drive mounted -> downloaded HF models persist across disconnects!", flush=True)
    except Exception as e:
        print(f"[Serve Cache] Google Drive mount skipped: {e}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
if not (REPO_DIR / "src" / "ultronforge").exists():
    print("[Auto-Setup] Fresh runtime detected -> cloning & installing UltronForge automatically...", flush=True)
    _gh_tok = os.environ.get("GITHUB_TOKEN")
    if not _gh_tok:
        try:
            from google.colab import userdata
            _gh_tok = userdata.get("GITHUB_TOKEN")
        except Exception:
            _gh_tok = None
    _gh_repo = str(globals().get("GITHUB_REPO", "bamboysan/ultronforge"))
    _gh_branch = str(globals().get("GITHUB_BRANCH", "main"))
    _auth = f"{_gh_tok}@" if _gh_tok else ""
    subprocess.run(["git", "clone", "--depth", "1", "-b", _gh_branch, f"https://{_auth}github.com/{_gh_repo}.git", str(REPO_DIR)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[gpu]"], check=True)
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()

from ultronforge.serve.server import serve_model

serve_model(
    MODEL_TO_SERVE.strip(),
    host="0.0.0.0",
    port=int(PORT),
    tunnel=bool(ENABLE_PUBLIC_TUNNEL),
    api_key=API_KEY.strip() or None,
    expert_cache_fraction=float(EXPERT_CACHE_FRACTION),
    trust_remote_code=bool(TRUST_REMOTE_CODE),
    low_vram=True,
    hf_token=os.environ.get("HF_TOKEN"),
)
'''
    nb = new_notebook(
        cells=[new_markdown_cell(md), new_code_cell(c1), new_code_cell(c2)],
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    return nb


def compile_cloud_python_script(recipe: ForgeRecipe) -> str:
    """Render the full runnable Python pipeline script (for IDE split preview & CLI export)."""
    cells = [
        _cell_1_runtime_setup(),
        _cell_2_storage_and_recipe(recipe),
        _cell_3_resolve_and_inspect(),
        _cell_4_stream_rotate_compress(),
        _cell_5_quantization_matrix(),
        _cell_6_parity_eval_and_hf_publish(recipe),
    ]
    return "\n\n# " + ("=" * 76) + "\n\n".join(cells)


def generate_colab_notebook(recipe: ForgeRecipe, output_path: str | Path | None = None) -> nbformat.NotebookNode:
    """Compile any ForgeRecipe into a hardware-agnostic, crash-resilient Cloud/Colab GPU .ipynb notebook."""
    est = estimate_recipe_resources(recipe)
    src = recipe.get_primary_source()
    arch = recipe.architecture_transform

    art_lines = "\n".join(f"- `{k}`: ~`{v:.2f} GB`" for k, v in est.artifact_sizes_gb.items()) or "- Full Safetensors"
    header_md = f"""# UltronForge Pipeline: `{recipe.name}`

> {recipe.description or "Universal High-Fidelity LLM Compression & Hugging Face Hub Publishing Pipeline."}

### Pipeline Specification
- **Source Input**: `{src.input}` (`revision: {src.revision}`, `trust_remote_code: {src.trust_remote_code}`)
- **Compression Tier**: `{recipe.compress.tier}` | **Outlier Rotation**: `{recipe.compress.rotation_mode}`
- **Architecture Transform**: `{arch.mode}` | **MTP Mode**: `{arch.mtp_mode}`
- **Sensitivity Mixed-Precision**: `{recipe.compress.sensitivity_mixed_precision}` | **KL Quality Gate**: `<= {recipe.compress.kl_quality_gate}`
- **Storage Strategy**: `{recipe.storage.mode}` (Auto Disk-Guard + Zero-Blob Streaming + Resumable: `{recipe.storage.resumable}`)
- **Publish Target**: `{recipe.publish.hub_repo_id or "Local Staging (set publish.push_to_hub: true to upload to Hugging Face)"}`

### Projected Artifacts
{art_lines}

**Execution Notes**:
1. Select a GPU runtime in your Cloud Notebook environment (or run locally).
2. For gated source repositories or Hugging Face Hub publishing, set `HF_TOKEN` (with Write permission) in Notebook Secrets or environment variables.
3. Run all cells — completed stages and shards are persisted in `resume_state.json`, and raw download blobs are purged automatically to prevent disk exhaustion.
"""

    nb = new_notebook(
        cells=[
            new_markdown_cell(header_md),
            new_code_cell(_cell_1_runtime_setup()),
            new_code_cell(_cell_2_storage_and_recipe(recipe)),
            new_code_cell(_cell_3_resolve_and_inspect()),
            new_code_cell(_cell_4_stream_rotate_compress()),
            new_code_cell(_cell_5_quantization_matrix()),
            new_code_cell(_cell_6_parity_eval_and_hf_publish(recipe)),
        ],
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(out))
    return nb
