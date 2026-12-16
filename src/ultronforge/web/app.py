"""FastAPI backend for UltronForge Full Code-Centric IDE Workbench."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from ultronforge import __version__
from ultronforge.arch.introspector import inspect_model_architecture
from ultronforge.colab.generator import (
    compile_cloud_python_script,
    generate_colab_notebook,
    generate_github_colab_notebook,
)
from ultronforge.compress.quantize import get_full_quantization_catalog
from ultronforge.config import ForgeRecipe, ModelSourceSpec, QuantizationConfig, StorageConfig
from ultronforge.core.backend import get_runtime_capabilities
from ultronforge.core.estimator import HARDWARE_PROFILES, estimate_recipe_resources
from ultronforge.hub.publisher import generate_hf_model_card

BASE_DIR = Path.cwd().resolve()
RECIPES_DIR = BASE_DIR / "recipes"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
RUNS_DIR = BASE_DIR / "runs"
STATIC_DIR = Path(__file__).parent / "static"

ALLOWED_READ_ROOTS = ("recipes", "notebooks", "runs", "src", "tests", "README.md", "pyproject.toml")
ALLOWED_WRITE_ROOTS = ("recipes", "runs")
ALLOWED_WRITE_EXTS = {".yaml", ".yml", ".json", ".md", ".txt"}
ALLOWED_CLI_COMMANDS = {"info", "inspect", "validate", "colab", "model-card", "bench", "eval-hf", "verify"}

app = FastAPI(title="UltronForge IDE Workbench API", version=__version__)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return slug or "ultron_pipeline"


def _resolve_safe_workspace_path(rel_path: str, *, for_write: bool = False) -> Path:
    """Resolve a workspace-relative path with strict path-traversal protection."""
    clean = rel_path.replace("\\", "/").lstrip("/")
    if ".." in Path(clean).parts:
        raise HTTPException(status_code=403, detail="Path traversal is not permitted.")
    target = (BASE_DIR / clean).resolve()
    try:
        rel = target.relative_to(BASE_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Path escapes workspace root.") from exc

    top = rel.parts[0] if rel.parts else ""
    if for_write:
        if top not in ALLOWED_WRITE_ROOTS:
            raise HTTPException(status_code=403, detail=f"Writing is only permitted inside {ALLOWED_WRITE_ROOTS}.")
        if target.suffix.lower() not in ALLOWED_WRITE_EXTS:
            raise HTTPException(status_code=403, detail=f"Unsupported file extension for IDE write: {target.suffix}")
    else:
        if top not in ALLOWED_READ_ROOTS:
            raise HTTPException(status_code=403, detail=f"Reading is restricted to {ALLOWED_READ_ROOTS}.")
    return target


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>UltronForge IDE frontend not found.</h1>", status_code=404)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    from ultronforge.kernels.cuda_ext import get_kernel_backend_status

    return {
        "version": __version__,
        "workspace": str(BASE_DIR),
        "local_capabilities": get_runtime_capabilities(),
        "kernel_backend": get_kernel_backend_status(),
        "hardware_profiles": HARDWARE_PROFILES,
        "quantization_catalog": get_full_quantization_catalog(),
    }


def _scan_dir_tree(directory: Path, max_depth: int = 3, _depth: int = 0) -> list[dict[str, Any]]:
    if not directory.exists() or _depth > max_depth:
        return []
    entries: list[dict[str, Any]] = []
    for item in sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if item.name.startswith(".") or item.name in ("__pycache__", "checkpoints"):
            continue
        rel = str(item.relative_to(BASE_DIR)).replace("\\", "/")
        if item.is_dir():
            entries.append(
                {
                    "name": item.name,
                    "path": rel,
                    "kind": "dir",
                    "children": _scan_dir_tree(item, max_depth=max_depth, _depth=_depth + 1),
                }
            )
        else:
            entries.append(
                {
                    "name": item.name,
                    "path": rel,
                    "kind": "file",
                    "ext": item.suffix.lower(),
                    "size_kb": round(item.stat().st_size / 1024.0, 1),
                }
            )
    return entries


@app.get("/api/files/tree")
def api_file_tree() -> dict[str, Any]:
    sections = []
    for root_name in ("recipes", "notebooks", "runs", "src"):
        p = BASE_DIR / root_name
        if p.exists():
            sections.append({"name": root_name, "path": root_name, "kind": "dir", "children": _scan_dir_tree(p)})
    for top_file in ("README.md", "pyproject.toml"):
        p = BASE_DIR / top_file
        if p.exists():
            sections.append(
                {
                    "name": p.name,
                    "path": p.name,
                    "kind": "file",
                    "ext": p.suffix.lower(),
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
    return {"tree": sections}


@app.get("/api/files/read")
def api_file_read(path: str = Query(..., description="Workspace-relative file path")) -> dict[str, Any]:
    target = _resolve_safe_workspace_path(path, for_write=False)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    if target.stat().st_size > 2_000_000:
        raise HTTPException(status_code=413, detail="File exceeds 2 MB IDE preview limit.")
    content = target.read_text(encoding="utf-8", errors="replace")
    writable = str(target.relative_to(BASE_DIR)).replace("\\", "/").split("/")[0] in ALLOWED_WRITE_ROOTS and target.suffix.lower() in ALLOWED_WRITE_EXTS
    return {
        "path": str(target.relative_to(BASE_DIR)).replace("\\", "/"),
        "ext": target.suffix.lower(),
        "writable": writable,
        "content": content,
    }


class FileWriteRequest(BaseModel):
    path: str
    content: str


@app.post("/api/files/write")
def api_file_write(req: FileWriteRequest) -> dict[str, Any]:
    target = _resolve_safe_workspace_path(req.path, for_write=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    return {"status": "saved", "path": str(target.relative_to(BASE_DIR)).replace("\\", "/"), "bytes": len(req.content.encode("utf-8"))}


class InspectRequest(BaseModel):
    model_input: str
    revision: str = "main"
    allow_network: bool = True


@app.post("/api/inspect")
def api_inspect_model(req: InspectRequest) -> dict[str, Any]:
    try:
        resolved, profile = inspect_model_architecture(
            req.model_input, revision=req.revision, allow_network=req.allow_network
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    slug = _safe_slug(resolved.repo_or_path.split("/")[-1].lower() + "_compressed")
    auto_storage_mode = "streaming_shard_by_shard" if profile.source_disk_gb >= 60.0 else "auto"
    target_fmt = resolved.inferred_target_format or "ULTRON_GGUF_DYNAMIC"
    starter = ForgeRecipe(
        name=slug,
        description=f"1-to-1 high-fidelity compressed release of {resolved.repo_or_path} ({target_fmt}, native architecture preserved).",
        source=ModelSourceSpec(
            input=resolved.repo_or_path,
            revision=resolved.revision,
            trust_remote_code=profile.requires_trust_remote_code,
            param_billions=round(profile.estimated_params_b, 2),
        ),
        storage=StorageConfig(mode=auto_storage_mode, resumable=True, cleanup_intermediates=True),
    )
    starter.compress.quantization = QuantizationConfig(target_format=target_fmt)
    return {
        "resolved": resolved.to_dict(),
        "profile": profile.to_dict(),
        "starter_yaml": starter.to_yaml(),
        "starter_recipe": starter.model_dump(mode="json"),
        "estimate": estimate_recipe_resources(starter).to_dict(),
    }


@app.delete("/api/files/delete")
def api_file_delete(path: str = Query(..., description="Workspace-relative file path inside recipes/ or runs/")) -> dict[str, Any]:
    target = _resolve_safe_workspace_path(path, for_write=True)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    target.unlink()
    return {"status": "deleted", "path": path}


class YamlValidateRequest(BaseModel):
    yaml_text: str


@app.post("/api/yaml/validate")
def api_validate_yaml(req: YamlValidateRequest) -> dict[str, Any]:
    try:
        recipe = ForgeRecipe.from_yaml_str(req.yaml_text)
    except ValidationError as exc:
        problems = [
            {"loc": ".".join(str(x) for x in err["loc"]), "msg": err["msg"], "type": err["type"]}
            for err in exc.errors()
        ]
        return {"valid": False, "problems": problems}
    except Exception as exc:
        return {"valid": False, "problems": [{"loc": "yaml", "msg": str(exc), "type": "parse_error"}]}

    est = estimate_recipe_resources(recipe)
    return {
        "valid": True,
        "problems": [],
        "recipe": recipe.model_dump(mode="json"),
        "normalized_yaml": recipe.to_yaml(),
        "estimate": est.to_dict(),
        "model_card": generate_hf_model_card(recipe),
        "cloud_script": compile_cloud_python_script(recipe),
    }


@app.get("/api/recipes")
def api_list_recipes() -> dict[str, Any]:
    items = []
    if RECIPES_DIR.exists():
        for p in sorted(RECIPES_DIR.glob("*.yaml")):
            try:
                rec = ForgeRecipe.from_yaml(p)
                items.append(
                    {
                        "filename": p.name,
                        "path": f"recipes/{p.name}",
                        "recipe": rec.model_dump(mode="json"),
                        "yaml": rec.to_yaml(),
                        "estimate": estimate_recipe_resources(rec).to_dict(),
                    }
                )
            except Exception as exc:
                items.append({"filename": p.name, "path": f"recipes/{p.name}", "error": str(exc)})
    return {"recipes": items}


@app.post("/api/estimate")
def api_estimate(recipe: ForgeRecipe) -> dict[str, Any]:
    est = estimate_recipe_resources(recipe)
    return {
        "estimate": est.to_dict(),
        "yaml": recipe.to_yaml(),
        "model_card": generate_hf_model_card(recipe),
        "cloud_script": compile_cloud_python_script(recipe),
    }


@app.post("/api/publish/preview")
def api_publish_preview(recipe: ForgeRecipe) -> dict[str, Any]:
    return {"model_card": generate_hf_model_card(recipe)}


@app.post("/api/colab/generate")
def api_generate_colab(
    recipe: ForgeRecipe,
    mode: str = Query("github", description="'github' (clean 3-cell private GitHub runner) or 'standalone' (self-contained)."),
) -> dict[str, Any]:
    slug = _safe_slug(recipe.name)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    RECIPES_DIR.mkdir(parents=True, exist_ok=True)
    recipe.save_yaml(RECIPES_DIR / f"{slug}.yaml")
    suffix = "colab_github" if mode == "github" else "colab_standalone"
    nb_filename = f"{slug}_{suffix}.ipynb"
    nb_path = NOTEBOOKS_DIR / nb_filename
    if mode == "github":
        generate_github_colab_notebook(recipe, nb_path)
    else:
        generate_colab_notebook(recipe, nb_path)
    return {
        "status": "ok",
        "mode": mode,
        "notebook_filename": nb_filename,
        "notebook_path": f"notebooks/{nb_filename}",
        "download_url": f"/api/notebooks/{nb_filename}",
        "estimate": estimate_recipe_resources(recipe).to_dict(),
    }


class CliExecRequest(BaseModel):
    command: str


@app.post("/api/cli/exec")
def api_cli_exec(req: CliExecRequest) -> dict[str, Any]:
    """Execute allowlisted `ultronforge` CLI subcommands without shell=True."""
    raw = req.command.strip()
    if raw.lower().startswith("ultronforge "):
        raw = raw[len("ultronforge ") :].strip()
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid command syntax: {exc}") from exc

    if not tokens or tokens[0] not in ALLOWED_CLI_COMMANDS:
        raise HTTPException(
            status_code=403,
            detail=f"Command not in IDE allowlist. Allowed subcommands: {sorted(ALLOWED_CLI_COMMANDS)}",
        )

    proc = subprocess.run(
        [sys.executable, "-m", "ultronforge.cli", *tokens],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        timeout=180,
        shell=False,
    )
    return {
        "command": "ultronforge " + " ".join(tokens),
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


@app.get("/api/notebooks")
def api_list_notebooks() -> dict[str, Any]:
    nbs = []
    if NOTEBOOKS_DIR.exists():
        for p in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            nbs.append(
                {
                    "filename": p.name,
                    "path": f"notebooks/{p.name}",
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "download_url": f"/api/notebooks/{p.name}",
                }
            )
    return {"notebooks": nbs}


@app.get("/api/notebooks/{filename}")
def api_download_notebook(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = NOTEBOOKS_DIR / safe_name
    if not target.exists() or target.suffix != ".ipynb":
        raise HTTPException(status_code=404, detail="Notebook not found")
    return FileResponse(str(target), media_type="application/x-ipynb+json", filename=safe_name)


class BenchArenaRequest(BaseModel):
    seed: int = 42


@app.post("/api/bench/arena")
def api_bench_arena(req: BenchArenaRequest) -> dict[str, Any]:
    from ultronforge.eval.arena import run_three_architecture_arena

    out_dir = RUNS_DIR / f"bench_arena_seed{req.seed}"
    report = run_three_architecture_arena(seed=req.seed, output_dir=out_dir)
    return {
        "report": report,
        "artifacts": {
            "json": str((out_dir / "arena_report.json").relative_to(BASE_DIR)).replace("\\", "/"),
            "markdown": str((out_dir / "arena_report.md").relative_to(BASE_DIR)).replace("\\", "/"),
            "svg": str((out_dir / "arena_pareto.svg").relative_to(BASE_DIR)).replace("\\", "/"),
        },
    }


@app.post("/api/bench/gguf-v2")
def api_bench_gguf_v2(req: BenchArenaRequest) -> dict[str, Any]:
    from ultronforge.eval.arena import run_gguf_v2_benchmark

    out_dir = RUNS_DIR / f"bench_gguf_v2_seed{req.seed}"
    report = run_gguf_v2_benchmark(seed=req.seed, output_dir=out_dir)
    return {
        "report": report,
        "artifact_json": str((out_dir / "gguf_v2_arena_report.json").relative_to(BASE_DIR)).replace("\\", "/"),
    }


@app.post("/api/bench/gguf-next")
def api_bench_gguf_next(req: BenchArenaRequest) -> dict[str, Any]:
    from ultronforge.eval.arena import run_gguf_next_benchmark

    out_dir = RUNS_DIR / f"bench_gguf_next_seed{req.seed}"
    report = run_gguf_next_benchmark(seed=req.seed, output_dir=out_dir)
    return {
        "report": report,
        "artifact_json": str((out_dir / "gguf_next_arena_report.json").relative_to(BASE_DIR)).replace("\\", "/"),
    }


@app.get("/api/eval/suites")
def api_eval_suites() -> dict[str, Any]:
    from ultronforge.eval.frontier_suite import EVAL_PROFILES, FRONTIER_SUITE_CATALOG

    return {"suites": FRONTIER_SUITE_CATALOG, "profiles": EVAL_PROFILES}


@app.get("/api/reports")
def api_list_reports() -> dict[str, Any]:
    reports = []
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.rglob("eval_report.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                reports.append({"path": str(p.relative_to(BASE_DIR)).replace("\\", "/"), "report": data})
            except Exception:
                continue
    return {"reports": reports}


@app.post("/api/reports/upload")
async def api_upload_report(file: UploadFile) -> JSONResponse:
    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON file: {exc}") from exc

    run_name = _safe_slug(str(data.get("run_name", "cloud_import")))
    out_dir = RUNS_DIR / f"import_{run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_report.json"
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return JSONResponse({"status": "ok", "saved_to": str(out_path.relative_to(BASE_DIR)).replace("\\", "/"), "report": data})


# ---------------------------------------------------------------------------
# Live WebSocket Streaming Job Runner (/api/jobs/start + /ws/jobs/{job_id})
# ---------------------------------------------------------------------------

_LIVE_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


class LiveJobRequest(BaseModel):
    command: str


@app.post("/api/jobs/start")
def api_start_live_job(req: LiveJobRequest) -> dict[str, Any]:
    """Start an allowlisted UltronForge CLI job in the background with live WebSocket log streaming."""
    tokens = shlex.split(req.command.strip())
    if not tokens:
        raise HTTPException(status_code=400, detail="Empty command.")
    if tokens[0] == "ultronforge":
        tokens = tokens[1:]
    if not tokens or tokens[0] not in ALLOWED_CLI_COMMANDS:
        raise HTTPException(
            status_code=403,
            detail=f"Live jobs only permit allowlisted subcommands: {sorted(ALLOWED_CLI_COMMANDS)}",
        )
    if any(t in (";", "&&", "||", "|", ">", "<") for t in tokens):
        raise HTTPException(status_code=403, detail="Shell chaining operators are not allowed.")

    job_id = f"job-{uuid.uuid4().hex[:10]}"
    full_cmd = [sys.executable, "-m", "ultronforge.cli", *tokens]
    job_rec: dict[str, Any] = {
        "job_id": job_id,
        "command": "ultronforge " + " ".join(tokens),
        "status": "running",
        "exit_code": None,
        "lines": [],
        "started_at": time.time(),
    }
    with _JOBS_LOCK:
        _LIVE_JOBS[job_id] = job_rec

    def _runner() -> None:
        try:
            proc = subprocess.Popen(
                full_cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with _JOBS_LOCK:
                    job_rec["lines"].append(line.rstrip("\r\n"))
            rc = proc.wait()
            with _JOBS_LOCK:
                job_rec["exit_code"] = rc
                job_rec["status"] = "completed" if rc == 0 else "failed"
        except Exception as exc:
            with _JOBS_LOCK:
                job_rec["lines"].append(f"[Error] {exc}")
                job_rec["exit_code"] = 1
                job_rec["status"] = "failed"

    threading.Thread(target=_runner, daemon=True).start()
    return {"job_id": job_id, "command": job_rec["command"], "status": "running", "ws_url": f"/ws/jobs/{job_id}"}


@app.get("/api/jobs/{job_id}")
def api_get_job_status(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _LIVE_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {
            "job_id": job["job_id"],
            "command": job["command"],
            "status": job["status"],
            "exit_code": job["exit_code"],
            "line_count": len(job["lines"]),
            "lines": list(job["lines"]),
        }


@app.websocket("/ws/jobs/{job_id}")
async def ws_stream_job(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    cursor = 0
    try:
        while True:
            with _JOBS_LOCK:
                job = _LIVE_JOBS.get(job_id)
                if job is None:
                    await websocket.send_json({"type": "error", "message": "Job not found."})
                    await websocket.close(code=1008)
                    return
                new_lines = job["lines"][cursor:]
                cursor += len(new_lines)
                status = job["status"]
                exit_code = job["exit_code"]

            for ln in new_lines:
                await websocket.send_json({"type": "log", "line": ln})

            if status != "running":
                await websocket.send_json({"type": "done", "status": status, "exit_code": exit_code})
                await websocket.close()
                return
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return


# ---------------------------------------------------------------------------
# Built-In Studio Chat Playground Proxy (/api/chat/proxy)
# ---------------------------------------------------------------------------

class ChatProxyRequest(BaseModel):
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = ""
    model: str = "ultronforge-model"
    messages: list[dict[str, str]]
    temperature: float = 0.7
    max_tokens: int = 512


@app.post("/api/chat/proxy")
def api_chat_proxy(req: ChatProxyRequest) -> dict[str, Any]:
    """Forward Studio Chat Playground prompts to any OpenAI-compatible UltronForge / vLLM / llama-server endpoint."""
    import httpx

    base = req.base_url.strip().rstrip("/")
    if not (base.startswith("http://") or base.startswith("https://")):
        raise HTTPException(status_code=400, detail="base_url must start with http:// or https://")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if req.api_key.strip():
        headers["Authorization"] = f"Bearer {req.api_key.strip()}"

    t0 = time.perf_counter()
    try:
        timeout_cfg = httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
        with httpx.Client(timeout=timeout_cfg) as client:
            r = client.post(
                url,
                headers=headers,
                json={
                    "model": req.model or "ultronforge-model",
                    "messages": req.messages,
                    "temperature": req.temperature,
                    "max_tokens": req.max_tokens,
                    "stream": False,
                },
            )
            r.raise_for_status()
            body = r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream inference server error: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
    usage = body.get("usage", {})
    c_toks = int(usage.get("completion_tokens", max(1, len(content.split()))))
    tok_s = round(c_toks / max(elapsed_ms / 1000.0, 1e-4), 1)
    return {"content": content, "usage": usage, "elapsed_ms": elapsed_ms, "tok_s": tok_s}


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatProxyRequest) -> Any:
    """Real-time SSE streaming proxy for Studio Chat Playground (prevents tunnel idle timeouts!)."""
    import httpx
    from fastapi.responses import StreamingResponse

    base = req.base_url.strip().rstrip("/")
    if not (base.startswith("http://") or base.startswith("https://")):
        raise HTTPException(status_code=400, detail="base_url must start with http:// or https://")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if req.api_key.strip():
        headers["Authorization"] = f"Bearer {req.api_key.strip()}"

    payload = {
        "model": req.model or "ultronforge-model",
        "messages": req.messages,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": True,
    }

    def _gen():
        timeout_cfg = httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
        try:
            with httpx.Client(timeout=timeout_cfg) as client:
                with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        err_txt = resp.read().decode("utf-8", errors="ignore")[:300]
                        yield f"data: {json.dumps({'error': f'HTTP {resp.status_code}: {err_txt}'})}\n\n"
                        return
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        if line.startswith("data:"):
                            yield f"{line}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': f'Upstream inference server error: {exc}'})}\n\n"

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
