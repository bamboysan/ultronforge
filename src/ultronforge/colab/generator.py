"""Unified UltronForge Cloud/Colab GPU Notebook (.ipynb) & Python Pipeline Compiler.

Single Source of Truth replacing legacy duplicated notebook templates:
  - `generate_universal_colab_notebook`: canonical 5-cell `notebooks/run_ultronforge_colab.ipynb`
    (HYPERION-GGUF native Ollama/llama.cpp engine, 9-Suite Benchmark Runner
     with Auto-Publish to HF README.md, and ManagedLlamaServer + Cloudflare HTTPS Tunnel)
  - `generate_serve_colab_notebook`: 3-cell `notebooks/serve_ultronforge_colab.ipynb`
  - `generate_github_colab_notebook`: recipe-bound GitHub runner notebook
  - `generate_colab_notebook` & `compile_cloud_python_script`: self-bootstrapping cloud notebook & script
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from ultronforge import __version__
from ultronforge.config import ForgeRecipe
from ultronforge.core.estimator import estimate_recipe_resources


# ---------------------------------------------------------------------------
# Shared Bootstrap Helpers
# ---------------------------------------------------------------------------

def _colab_bootstrap_snippet(default_repo: str = "bamboysan/ultronforge", default_branch: str = "main") -> str:
    return f'''REPO_DIR = Path("/content/ultronforge") if Path("/content").exists() else Path("./ultronforge_cloud")
if not (REPO_DIR / "src" / "ultronforge").exists():
    print("[Auto-Setup] Fresh runtime detected -> cloning & installing UltronForge v{__version__}...", flush=True)
    _gh_tok = os.environ.get("GITHUB_TOKEN")
    if not _gh_tok:
        try:
            from google.colab import userdata
            _gh_tok = userdata.get("GITHUB_TOKEN")
        except Exception:
            _gh_tok = None
    _gh_repo = str(globals().get("GITHUB_REPO", "{default_repo}"))
    _gh_branch = str(globals().get("GITHUB_BRANCH", "{default_branch}"))
    _auth = f"{{_gh_tok}}@" if _gh_tok else ""
    subprocess.run(["git", "clone", "--depth", "1", "-b", _gh_branch, f"https://{{_auth}}github.com/{{_gh_repo}}.git", str(REPO_DIR)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{{REPO_DIR}}[gpu,eval]"], check=True)
src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
for _m in list(sys.modules):
    if _m == "ultronforge" or _m.startswith("ultronforge."):
        del sys.modules[_m]
importlib.invalidate_caches()'''


# ---------------------------------------------------------------------------
# Canonical 5-Cell Universal Notebook (`notebooks/run_ultronforge_colab.ipynb`)
# ---------------------------------------------------------------------------

def generate_universal_colab_notebook(
    output_path: str | Path,
    *,
    github_repo: str = "bamboysan/ultronforge",
    github_branch: str = "main",
) -> nbformat.NotebookNode:
    """Build the 5-cell UltronForge Universal Colab Notebook (single source of truth)."""
    intro_md = f"""# UltronForge v{__version__} — GGUF / FP8 Quantization, 9-Suite Benchmark & Serving Notebook

Runs directly from GitHub (`{github_repo}`) to quantize, evaluate, and serve open-weight checkpoints in standard GGUF v3 (compatible with Ollama, LM Studio, and `llama.cpp`) or FP8/safetensors formats:
- **Stage 1 — Pre-Quantization Gauge Transforms (AGD):** Offline Pre-RMSNorm orthogonal rotation, Gated-Attention-safe intra-attention `Q_VO` / MLA rotation, and SwiGLU balanced gauge sorting.
- **Stage 2 — KL-Knapsack Allocation + MoE-Offload `imatrix`:** Budgeted mixed-precision selection (`TARGET_SIZE_GB`) across legal `ggml` block types, with CPU offload for 3D MoE experts and PLE tables during `llama-imatrix`.
- **Stage 3 — Optional Refinement (`REAP-OMP+`, In-Place BRECQ/DCD, JSD-CG):** Optional expert compaction below 1.85 bpw, in-place block refinement (applied only when calibration MSE decreases), and direct GGUF v3 streaming.
- **9-Suite Evaluation & HF Publisher (Cell 4):** Evaluates `.gguf` or safetensors repositories on **MMLU-Pro, MMLU, GSM8K, MATH-500 (SymPy), GPQA Diamond, HumanEval+, LiveCodeBench, IFEval, and BBH + LongCtx + ToolCall**, logging exact `n`, `±SE`, `tok/s`, WikiText-2 PPL, peak VRAM, and raw `eval_details.jsonl` — and optionally updates the HF repo `README.md` with standard `model-index:` YAML and SVG chart.

### Setup Secrets in Google Colab (Left Sidebar Key Icon)
1. `HF_TOKEN`: Hugging Face Token (`Write` scope) for gated models, uploading artifacts, and updating benchmark results.
2. `GITHUB_TOKEN` *(only required if cloning a private repository; leave unset for public repositories)*.

Select **Runtime -> Change runtime type -> GPU**:
- **Workflow A (Quantize & Publish):** Run **Cell 1 -> Cell 2 -> Cell 3** (then optionally **Cell 4** to benchmark & update HF `README.md`, or **Cell 5** to serve).
- **Workflow B (Benchmark an Existing HF Repo):** Run **Cell 1 -> jump to Cell 4**.
- **Workflow C (Serve an Existing HF Repo):** Run **Cell 1 -> jump to Cell 5**.

### Persistence & Auto-Resume (Google Drive)
- Keep `MOUNT_EXTERNAL_STORAGE = True` in **Cell 2** (and `MOUNT_GOOGLE_DRIVE_EVAL = True` in **Cell 4**) so downloaded shards, compressed outputs, and per-item `eval_details.jsonl` logs persist across Colab disconnects.
"""

    c1 = f'''# @title 1. Clone / Update UltronForge v{__version__} from GitHub & Install GPU + Eval Dependencies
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

print("[Pip] Installing UltronForge GPU & 9-Suite Benchmark dependencies ([gpu,eval])...", flush=True)
_run_stream([sys.executable, "-m", "pip", "install", "-q", "-e", f"{{REPO_DIR}}[gpu,eval]"])

src_dir = str((REPO_DIR / "src").resolve())
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
importlib.invalidate_caches()
print(f"[UltronForge v{__version__}] Ready from github.com/{{GITHUB_REPO}} ({{GITHUB_BRANCH}})", flush=True)
'''

    c2 = '''# @title 2. Configure 1 Input Model -> 1 Output Format (HYPERION-GGUF / FP8), Storage & HF Hub
import os, re

MODEL_INPUT = ""  # @param {type:"string"}
OUTPUT_FORMAT = "UF-Q4_K_XL"  # @param ["UF-Q4_K_XL", "UF-Q3_K_XL", "UF-IQ4_XS", "UF-Q5_K_XL", "UF-Q6_K_XL", "UF-Q8_K_XL", "UF-Q2_K_XL", "UF-IQ2_XXS", "ULTRON_GGUF_DYNAMIC", "Q4_K_M", "IQ4_XS", "IQ4_NL", "Q5_K_M", "Q6_K", "Q8_0", "Q3_K_M", "IQ3_M", "IQ3_XS", "Q2_K", "IQ2_M", "IQ2_XXS", "IQ1_M", "FP8_E4M3", "FP8_E5M2", "HQQ_4BIT", "HQQ_3BIT", "BNB_NF4", "BNB_INT8", "FULL_BF16", "AUTO"]
COMPRESSION_TIER = "balanced_parity"  # @param ["balanced_parity", "ultra_fidelity", "vram_24gb_fit"]
TARGET_SIZE_GB = 0.0  # @param {type:"number"}
IMATRIX_MODE = "gpu_only"  # @param ["gpu_only", "auto", "cpu", "off"]
ENABLE_AGD = True  # @param {type:"boolean"}
DIRECT_GGUF_STREAMING = False  # @param {type:"boolean"}
ENABLE_REAP_COMPACTION = True  # @param {type:"boolean"}
ENABLE_ON_POLICY_JSD = False  # @param {type:"boolean"}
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
print(f"[Config] Input: {MODEL_INPUT.strip()} -> 1 Output: {OUTPUT_FORMAT} (TargetGB={TARGET_SIZE_GB or 'auto'}) | Storage: {STORAGE_MODE} | HF: {_hf_id or '(local only)'}", flush=True)
'''

    c3 = f'''# @title 3. Run Quantization Pipeline & Publish to Hugging Face Hub
import importlib, os, subprocess, sys
from pathlib import Path

{_colab_bootstrap_snippet(github_repo, github_branch)}

from ultronforge.config import ForgeRecipe, ModelSourceSpec, PublishConfig, QuantizationConfig, StorageConfig
from ultronforge.core.storage import extract_model_slug
from ultronforge.runner import run_compression_pipeline

slug = extract_model_slug(MODEL_INPUT)
hub_target = HF_REPO_ID.strip() or None

recipe = ForgeRecipe(
    name=slug,
    source=ModelSourceSpec(input=MODEL_INPUT.strip(), trust_remote_code=TRUST_REMOTE_CODE),
    storage=StorageConfig(mode=STORAGE_MODE, external_mount_path=EXTERNAL_STORAGE_PATH.strip() or "/content/drive/MyDrive/UltronForge_Workspace"),
    publish=PublishConfig(push_to_hub=bool(hub_target), hub_repo_id=hub_target, private=PRIVATE_HF_REPO),
)
_target_gb = float(globals().get("TARGET_SIZE_GB", 0.0) or 0.0)
_comp_tier = str(globals().get("COMPRESSION_TIER", "balanced_parity") or "balanced_parity").strip()
recipe.compress.tier = _comp_tier
_imat_mode = str(globals().get("IMATRIX_MODE", "gpu_only") or "gpu_only").strip().lower()
_enable_agd = bool(globals().get("ENABLE_AGD", True))
recipe.compress.quantization = QuantizationConfig(
    target_format=OUTPUT_FORMAT,
    target_size_gb=_target_gb if _target_gb > 0.0 else None,
    use_imatrix=(_imat_mode != "off"),
    imatrix_mode=_imat_mode,
    enable_fusable_rotation=_enable_agd,
    enable_intra_vo_mla_rotation=_enable_agd,
    enable_swiglu_gauge=_enable_agd,
    direct_gguf_streaming=bool(globals().get("DIRECT_GGUF_STREAMING", False)),
    enable_reap_moe_compaction=bool(globals().get("ENABLE_REAP_COMPACTION", True)),
    enable_on_policy_jsd=bool(globals().get("ENABLE_ON_POLICY_JSD", False)),
)

summary = run_compression_pipeline(recipe, auto_hessian_calib=bool(globals().get("AUTO_HESSIAN_CALIB", False)))
LAST_ARTIFACT_PATH = summary.get("output", {{}}).get("path", "")

print("\\n" + "=" * 72, flush=True)
print("ULTRONFORGE COMPRESSION & PUBLISH COMPLETE", flush=True)
print("=" * 72, flush=True)
out_info = summary.get("output", {{}})
print(f"Format       : {{out_info.get('format')}}", flush=True)
print(f"Final Size   : {{out_info.get('size_gb')}} GB (Compression: {{out_info.get('compression_ratio', 'N/A')}}x)", flush=True)
print(f"Local Output : {{out_info.get('path')}}", flush=True)
if hub_target:
    print(f"Hugging Face : https://huggingface.co/{{hub_target}}", flush=True)
    if str(out_info.get("path", "")).endswith(".gguf"):
        print(f"\\n[Run with Ollama]:", flush=True)
        print(f"  ollama run hf.co/{{hub_target}}", flush=True)
        print(f"\\n[Next Step -> Run Cell 4 with EVAL_PROFILE='standard' to measure all 9 suites & update HF README]", flush=True)
print("=" * 72, flush=True)
'''

    c4 = f'''# @title 4. Run 9-Suite Benchmark & Update Hugging Face Evaluation Results (GGUF / HF / Remote API)
import importlib, os, subprocess, sys
from pathlib import Path

MODEL_TO_EVAL = ""  # @param {{type:"string"}}
GGUF_FILE_PATTERN = ""  # @param {{type:"string"}}
EVAL_PROFILE = "standard"  # @param ["quick", "standard", "full"]
EVAL_MODE = "full"  # @param ["full", "legacy_capped"]
THINKING = "auto"  # @param ["auto", "on", "off"]
SAMPLING = "native"  # @param ["native", "deterministic"]
MAX_TOKENS = "unlimited"  # @param {{type:"string"}}
REASONING_BUDGET = "unlimited"  # @param {{type:"string"}}
SUITES = "all"  # @param {{type:"string"}}
CONCURRENCY = 0  # @param {{type:"integer"}}
CTX_SIZE = "auto"  # @param {{type:"string"}}
KV_CACHE = "q8_0"  # @param ["q8_0", "f16", "q4_0"]
API_URL = ""  # @param {{type:"string"}}
API_KEY = ""  # @param {{type:"string"}}
API_MODEL = ""  # @param {{type:"string"}}
MEASURE_WIKITEXT2_PPL = True  # @param {{type:"boolean"}}
AUTO_PUBLISH_TO_HF = True  # @param {{type:"boolean"}}
MOUNT_GOOGLE_DRIVE_EVAL = True  # @param {{type:"boolean"}}
EVAL_BACKEND = "native"  # @param ["native", "lm-eval"]
TRUST_REMOTE_CODE_EVAL = False  # @param {{type:"boolean"}}

if MOUNT_GOOGLE_DRIVE_EVAL:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Eval] Google Drive mounted -> per-item eval_details.jsonl auto-resumes across disconnects!", flush=True)
    except Exception as e:
        print(f"[Eval] Google Drive mount skipped: {{e}}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

{_colab_bootstrap_snippet(github_repo, github_branch)}

from ultronforge.eval.hf_evaluator import evaluate_hf_repo

target_eval = MODEL_TO_EVAL.strip()
local_eval_override = None
if not target_eval:
    _last_art = str(globals().get("LAST_ARTIFACT_PATH", "") or "").strip()
    if "HF_REPO_ID" in globals() and str(HF_REPO_ID).strip():
        target_eval = str(HF_REPO_ID).strip()
        if _last_art and Path(_last_art).exists():
            local_eval_override = _last_art
    elif _last_art and Path(_last_art).exists():
        target_eval = _last_art
    elif API_MODEL.strip():
        target_eval = API_MODEL.strip()
    else:
        raise ValueError(
            "Paste ANY Hugging Face Repo URL (https://huggingface.co/user/model-GGUF), Repo ID (user/model), "
            "or local .gguf / safetensors path into MODEL_TO_EVAL (or specify API_URL + API_MODEL)!"
        )

suite_list = None if SUITES.strip().lower() in ("", "all") else [s.strip() for s in SUITES.split(",") if s.strip()]
_conc = int(CONCURRENCY) if int(CONCURRENCY) > 0 else None
print(
    f"[UltronForge Eval v{__version__}] Benchmarking '{{target_eval}}' | profile={{EVAL_PROFILE}} | mode={{EVAL_MODE}} | "
    f"thinking={{THINKING}} | sampling={{SAMPLING}} | ctx={{CTX_SIZE}} | kv={{KV_CACHE}} | concurrency={{_conc or 'auto'}} | publish_to_hf={{AUTO_PUBLISH_TO_HF}}",
    flush=True,
)

eval_report = evaluate_hf_repo(
    target_eval,
    profile=EVAL_PROFILE,
    suites=suite_list,
    publish_to_hf=bool(AUTO_PUBLISH_TO_HF),
    concurrency=_conc,
    ctx_size=str(CTX_SIZE).strip() or "auto",
    kv_cache=str(KV_CACHE).strip() or "q8_0",
    eval_mode=str(EVAL_MODE).strip() or "full",
    thinking=str(THINKING).strip() or "auto",
    sampling=str(SAMPLING).strip() or "native",
    max_tokens=str(MAX_TOKENS).strip() or "unlimited",
    reasoning_budget=str(REASONING_BUDGET).strip() or "unlimited",
    api_url=API_URL.strip() or None,
    api_key=API_KEY.strip() or None,
    api_model=API_MODEL.strip() or None,
    measure_ppl=bool(MEASURE_WIKITEXT2_PPL),
    backend=EVAL_BACKEND,
    trust_remote_code=bool(TRUST_REMOTE_CODE_EVAL or globals().get("TRUST_REMOTE_CODE", False)),
    local_artifact_override=local_eval_override,
    gguf_pattern=str(globals().get("GGUF_FILE_PATTERN", "") or "").strip() or None,
    hf_token=os.environ.get("HF_TOKEN"),
)

if "suites" in eval_report:
    tel = eval_report.get("telemetry", {{}})
    print("\\n" + "=" * 78, flush=True)
    print(f"ULTRONFORGE 9-SUITE BENCHMARK SUMMARY ({{eval_report['profile'].upper()}}) — {{eval_report['model_id']}}", flush=True)
    print("=" * 78, flush=True)
    for _sk, _sv in eval_report["suites"].items():
        print(f"  {{_sv['display_name']:24s}} | {{_sv['score']:6.2f}}% ± {{_sv['stderr']:4.2f}}% (n={{_sv['total']:4d}}) | {{_sv['mean_decode_tok_s']:6.1f}} tok/s", flush=True)
    print("-" * 78, flush=True)
    print(f"  UNWEIGHTED MEAN SCORE    : {{eval_report['overall_score']:.2f}} / 100", flush=True)
    print(f"  Decode Speed (Mean/P50)  : {{tel.get('decode_tok_s_mean', 0):.2f}} / {{tel.get('decode_tok_s_p50', 0):.2f}} tok/s", flush=True)
    print(f"  TTFT Token / Answer P50  : {{tel.get('ttft_ms_p50', 0):.1f}} ms / {{tel.get('ttft_answer_ms_p50', 0):.1f}} ms", flush=True)
    print(f"  Truncation / Loop Rate   : {{tel.get('truncation_rate_pct', 0):.2f}}% ({{tel.get('truncation_count', 0)}} trunc, {{tel.get('loop_detected_count', 0)}} loops)", flush=True)
    print(f"  WikiText-2 Perplexity    : {{tel.get('wikitext2_ppl', 'N/A')}}", flush=True)
    print(f"  Artifact / Peak GPU VRAM : {{tel.get('artifact_size_gb', 0):.2f}} GB / {{tel.get('vram_used_gb', 0):.2f}} GB ({{tel.get('gpu_name', 'N/A')}})", flush=True)
    if eval_report.get("hf_publish"):
        print(f"  HF Scorecard Published   : {{eval_report['hf_publish']['repo_url']}}", flush=True)
    print("=" * 78, flush=True)
'''

    c5 = f'''# @title 5. Standalone: Download & Serve ANY Hugging Face / GGUF Model -> Public HTTPS Tunnel
import importlib, os, subprocess, sys
from pathlib import Path

MODEL_TO_SERVE = ""  # @param {{type:"string"}}
PORT = 8000  # @param {{type:"integer"}}
CTX_SIZE = 8192  # @param {{type:"integer"}}
PARALLEL_SLOTS = 4  # @param {{type:"integer"}}
ENABLE_PUBLIC_TUNNEL = True  # @param {{type:"boolean"}}
MOUNT_GOOGLE_DRIVE_CACHE = False  # @param {{type:"boolean"}}
API_KEY = ""  # @param {{type:"string"}}
TRUST_REMOTE_CODE_SERVE = False  # @param {{type:"boolean"}}

if MOUNT_GOOGLE_DRIVE_CACHE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Serve Cache] Google Drive mounted -> downloaded HF models persist across disconnects!", flush=True)
    except Exception as e:
        print(f"[Serve Cache] Google Drive mount skipped: {{e}}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

{_colab_bootstrap_snippet(github_repo, github_branch)}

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
            "local safetensors folder, or .gguf file into MODEL_TO_SERVE!"
        )

print(f"[UltronForge Serve] Launching OpenAI + Ollama API (with /health gate before Tunnel) for: {{target}}", flush=True)
serve_model(
    target,
    host="0.0.0.0",
    port=int(PORT),
    tunnel=bool(ENABLE_PUBLIC_TUNNEL),
    api_key=API_KEY.strip() or None,
    ctx_size=int(CTX_SIZE),
    parallel=int(PARALLEL_SLOTS),
    trust_remote_code=bool(TRUST_REMOTE_CODE_SERVE or globals().get("TRUST_REMOTE_CODE", False)),
    low_vram=True,
    hf_token=os.environ.get("HF_TOKEN"),
)
'''

    nb = new_notebook(
        cells=[
            new_markdown_cell(intro_md),
            new_code_cell(c1),
            new_code_cell(c2),
            new_code_cell(c3),
            new_code_cell(c4),
            new_code_cell(c5),
        ],
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    return nb


# ---------------------------------------------------------------------------
# Dedicated 3-Cell Serve Notebook (`notebooks/serve_ultronforge_colab.ipynb`)
# ---------------------------------------------------------------------------

def generate_serve_colab_notebook(
    output_path: str | Path,
    *,
    github_repo: str = "bamboysan/ultronforge",
    github_branch: str = "main",
) -> nbformat.NotebookNode:
    """Generate a lean 3-cell Serve-Only Colab notebook (Markdown + Setup + Serve & Tunnel)."""
    md = f"""# UltronForge v{__version__} — Instant Cloud Model Server (OpenAI & Ollama API + Public HTTPS Tunnel)

Paste ANY Hugging Face Repo URL/ID (`.gguf` via high-speed `llama-server` or standard HF safetensors) to launch an OpenAI & Ollama-compatible endpoint with a zero-signup Cloudflare HTTPS Tunnel URL!

- Set `HF_TOKEN` in Colab Secrets if accessing a private/gated repository.
- Tunnel opens strictly AFTER `/health == 200` confirms the model is fully loaded on GPU.
"""
    c1 = f'''# @title 1. Install UltronForge v{__version__} Runtime
import importlib, os, subprocess, sys
from pathlib import Path

GITHUB_REPO = "{github_repo}"  # @param {{type:"string"}}
GITHUB_BRANCH = "{github_branch}"  # @param {{type:"string"}}

{_colab_bootstrap_snippet(github_repo, github_branch)}
print("[UltronForge] Serve runtime ready.", flush=True)
'''
    c2 = f'''# @title 2. Download & Serve Model -> Instant Public HTTPS Tunnel
import importlib, os, subprocess, sys
from pathlib import Path

MODEL_TO_SERVE = ""  # @param {{type:"string"}}
PORT = 8000  # @param {{type:"integer"}}
CTX_SIZE = 8192  # @param {{type:"integer"}}
PARALLEL_SLOTS = 4  # @param {{type:"integer"}}
ENABLE_PUBLIC_TUNNEL = True  # @param {{type:"boolean"}}
MOUNT_GOOGLE_DRIVE_CACHE = False  # @param {{type:"boolean"}}
API_KEY = ""  # @param {{type:"string"}}
TRUST_REMOTE_CODE = False  # @param {{type:"boolean"}}

if not MODEL_TO_SERVE.strip():
    raise ValueError("Paste any Hugging Face URL or Repo ID (GGUF or safetensors) into MODEL_TO_SERVE.")

if MOUNT_GOOGLE_DRIVE_CACHE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("[Serve Cache] Google Drive mounted.", flush=True)
    except Exception as e:
        print(f"[Serve Cache] Google Drive mount skipped: {{e}}", flush=True)

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            os.environ["HF_TOKEN"] = _tok
    except Exception:
        pass

{_colab_bootstrap_snippet(github_repo, github_branch)}

from ultronforge.serve.server import serve_model

serve_model(
    MODEL_TO_SERVE.strip(),
    host="0.0.0.0",
    port=int(PORT),
    tunnel=bool(ENABLE_PUBLIC_TUNNEL),
    api_key=API_KEY.strip() or None,
    ctx_size=int(CTX_SIZE),
    parallel=int(PARALLEL_SLOTS),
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


# ---------------------------------------------------------------------------
# Recipe-Bound GitHub & Standalone Cloud Notebook / Python Script Compilers
# ---------------------------------------------------------------------------

def generate_github_colab_notebook(
    recipe: ForgeRecipe,
    output_path: Optional[str | Path] = None,
    *,
    github_repo: str = "bamboysan/ultronforge",
    github_branch: str = "main",
) -> nbformat.NotebookNode:
    """Compile a specific `ForgeRecipe` into a clean 4-cell GitHub-backed Cloud/Colab GPU notebook."""
    est = estimate_recipe_resources(recipe)
    src = recipe.get_primary_source()
    recipe_json = json.dumps(recipe.model_dump(mode="json"), indent=2, ensure_ascii=False)
    art_lines = "\n".join(f"- `{k}`: ~`{v:.2f} GB`" for k, v in est.artifact_sizes_gb.items()) or "- Compressed Output"

    md = f"""# UltronForge v{__version__} Recipe Runner: `{recipe.name}`

> {recipe.description or "Automated GGUF / FP8 LLM Quantization, 9-Suite Benchmark & HF Hub Publishing Pipeline."}

- **Source**: `{src.input}` (`revision: {src.revision}`)
- **Target Format**: `{recipe.compress.quantization.resolved_single_format()}`
- **Storage**: `{recipe.storage.mode}` (Resumable: `{recipe.storage.resumable}`)
- **Projected Artifact**:
{art_lines}
"""
    c1 = f'''# @title 1. Clone / Install UltronForge v{__version__}
import importlib, os, subprocess, sys
from pathlib import Path

{_colab_bootstrap_snippet(github_repo, github_branch)}
print("[UltronForge] Environment ready.", flush=True)
'''
    c2 = f'''# @title 2. Execute Recipe Compression & Publish (`ultronforge.runner`)
import json, os
from ultronforge.config import ForgeRecipe
from ultronforge.runner import run_compression_pipeline

if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass

RECIPE_DICT = json.loads(r"""{recipe_json}""")
recipe = ForgeRecipe.model_validate(RECIPE_DICT)
summary = run_compression_pipeline(recipe)
print(json.dumps(summary, indent=2), flush=True)
'''
    c3 = '''# @title 3. Run 9-Suite Benchmark & Auto-Update HF README
import os
from ultronforge.eval.hf_evaluator import evaluate_hf_repo

EVAL_PROFILE = "standard"  # @param ["quick", "standard", "full"]
AUTO_PUBLISH_TO_HF = True  # @param {type:"boolean"}

eval_target = recipe.publish.hub_repo_id or summary.get("output", {}).get("path", "")
eval_report = evaluate_hf_repo(
    eval_target,
    profile=EVAL_PROFILE,
    publish_to_hf=bool(AUTO_PUBLISH_TO_HF and recipe.publish.hub_repo_id),
    hf_token=os.environ.get("HF_TOKEN"),
)
print(f"[9-Suite Eval] Unweighted Mean Score: {eval_report.get('overall_score')}/100", flush=True)
'''
    nb = new_notebook(
        cells=[new_markdown_cell(md), new_code_cell(c1), new_code_cell(c2), new_code_cell(c3)],
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(out))
    return nb


def _standalone_cells_for_recipe(recipe: ForgeRecipe) -> list[str]:
    """Generate clean, hardware-agnostic, crash-resilient Python cells delegating directly to UltronForge."""
    recipe_json = json.dumps(recipe.model_dump(mode="json"), indent=2, ensure_ascii=False)
    c1 = f'''# @title 1. Runtime Detection, Crash-Safe Download Helpers & UltronForge v{__version__} Bootstrap
import importlib, os, platform, shutil, subprocess, sys, time
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def purge_file_and_blob(path: Path) -> None:
    """Delete both a downloaded shard and its resolved HF cache blob to keep disk bounded."""
    try:
        real_target = path.resolve()
    except Exception:
        real_target = None
    for candidate in (path, real_target):
        if candidate is not None and candidate.exists() and candidate.is_file():
            try:
                candidate.unlink()
            except OSError:
                pass

def download_with_retry(fn, *args, max_retries: int = 5, max_workers: int = 2, **kwargs):
    """Execute bounded-concurrency Hugging Face downloads (max_workers=2) with exponential backoff."""
    kwargs.setdefault("max_workers", max_workers)
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait_s = min(60, 4 * attempt)
            print(f"[Download Retry {{attempt}}/{{max_retries}}] {{exc}} -> waiting {{wait_s}}s...", flush=True)
            time.sleep(wait_s)

{_colab_bootstrap_snippet()}
print(f"[UltronForge v{__version__}] Runtime OS: {{platform.system()}}", flush=True)
'''
    c2 = f'''# @title 2. Load Declarative Recipe, Mount External Storage (Optional) & Authenticate HF
import json, os, re
from pathlib import Path
from ultronforge.config import ForgeRecipe

RECIPE = ForgeRecipe.model_validate(json.loads(r"""{recipe_json}"""))
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
        if HF_TOKEN:
            os.environ["HF_TOKEN"] = HF_TOKEN
    except Exception:
        HF_TOKEN = None

if RECIPE.storage.mode == "external_mount_spillover" and Path("/content").exists():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Storage] External mount skipped: {{exc}}", flush=True)
print(f"[Recipe] {{RECIPE.name}} | Format: {{RECIPE.compress.quantization.resolved_single_format()}}", flush=True)
'''
    c3 = '''# @title 3. Introspect Source Architecture & Execute Quantization + HF Publish
import json
from ultronforge.arch.introspector import inspect_model_architecture
from ultronforge.runner import run_compression_pipeline

resolved, profile = inspect_model_architecture(RECIPE.get_primary_source().input)
print(f"[Introspect] {resolved.repo_or_path} | {profile.model_type} | ~{profile.estimated_params_b:.2f}B | {profile.num_layers} layers", flush=True)
SUMMARY = run_compression_pipeline(RECIPE)
print(json.dumps(SUMMARY, indent=2), flush=True)
'''
    c4 = '''# @title 4. Run 9-Suite Benchmark & Auto-Update HF README
import os
from ultronforge.eval.hf_evaluator import evaluate_hf_repo

EVAL_TARGET = RECIPE.publish.hub_repo_id or SUMMARY.get("output", {}).get("path", "")
EVAL_REPORT = evaluate_hf_repo(
    EVAL_TARGET,
    profile="standard",
    publish_to_hf=bool(RECIPE.publish.push_to_hub and RECIPE.publish.hub_repo_id),
    hf_token=os.environ.get("HF_TOKEN"),
)
print(f"[9-Suite Eval] Unweighted Mean Score: {EVAL_REPORT.get('overall_score')}/100", flush=True)
'''
    return [c1, c2, c3, c4]


def compile_cloud_python_script(recipe: ForgeRecipe) -> str:
    """Render a clean runnable Python pipeline script (for Studio IDE split preview & CLI export)."""
    cells = _standalone_cells_for_recipe(recipe)
    return "\n\n# " + ("=" * 76) + "\n\n".join(cells)


def generate_colab_notebook(recipe: ForgeRecipe, output_path: Optional[str | Path] = None) -> nbformat.NotebookNode:
    """Compile any ForgeRecipe into a hardware-agnostic, crash-resilient Cloud/Colab GPU .ipynb notebook."""
    est = estimate_recipe_resources(recipe)
    src = recipe.get_primary_source()
    arch = recipe.architecture_transform
    art_lines = "\n".join(f"- `{k}`: ~`{v:.2f} GB`" for k, v in est.artifact_sizes_gb.items()) or "- Full Safetensors"
    header_md = f"""# UltronForge v{__version__} Pipeline: `{recipe.name}`

> {recipe.description or "Automated GGUF / FP8 LLM Quantization & Hugging Face Hub Publishing Pipeline."}

### Pipeline Specification
- **Source Input**: `{src.input}` (`revision: {src.revision}`, `trust_remote_code: {src.trust_remote_code}`)
- **Compression Tier**: `{recipe.compress.tier}` | **Outlier Rotation**: `{recipe.compress.rotation_mode}`
- **Architecture Transform**: `{arch.mode}` | **MTP Mode**: `{arch.mtp_mode}`
- **Sensitivity Mixed-Precision**: `{recipe.compress.sensitivity_mixed_precision}` | **KL Quality Gate**: `<= {recipe.compress.kl_quality_gate}`
- **Storage Strategy**: `{recipe.storage.mode}` (Auto Disk-Guard + Zero-Blob Streaming + Resumable: `{recipe.storage.resumable}`)
- **Publish Target**: `{recipe.publish.hub_repo_id or "Local Staging"}`

### Projected Artifacts
{art_lines}
"""
    cells = [new_markdown_cell(header_md)] + [new_code_cell(c) for c in _standalone_cells_for_recipe(recipe)]
    nb = new_notebook(
        cells=cells,
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(out))
    return nb
