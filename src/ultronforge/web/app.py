"""FastAPI backend for UltronForge Full Code-Centric IDE Workbench."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, UploadFile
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
from ultronforge.demo import run_local_sandbox_forge
from ultronforge.hub.publisher import generate_hf_model_card

BASE_DIR = Path.cwd().resolve()
RECIPES_DIR = BASE_DIR / "recipes"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
RUNS_DIR = BASE_DIR / "runs"
STATIC_DIR = Path(__file__).parent / "static"

ALLOWED_READ_ROOTS = ("recipes", "notebooks", "runs", "src", "tests", "README.md", "pyproject.toml")
ALLOWED_WRITE_ROOTS = ("recipes", "runs")
ALLOWED_WRITE_EXTS = {".yaml", ".yml", ".json", ".md", ".txt"}
ALLOWED_CLI_COMMANDS = {"info", "inspect", "validate", "colab", "model-card", "demo", "prove", "bench"}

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
    return {
        "version": __version__,
        "workspace": str(BASE_DIR),
        "local_capabilities": get_runtime_capabilities(),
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
    target_fmt = resolved.inferred_target_format or "Q4_K_M"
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
        timeout=45,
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


class SandboxRequest(BaseModel):
    merge_method: str = "della"
    seed: int = 42


@app.post("/api/sandbox/run")
def api_run_sandbox(req: SandboxRequest) -> dict[str, Any]:
    slug = _safe_slug(f"sandbox_{req.merge_method}")
    return run_local_sandbox_forge(output_root=RUNS_DIR / slug, merge_method=req.merge_method, seed=req.seed)


@app.get("/api/prove/ultron-x")
def api_prove_ultron_x() -> dict[str, Any]:
    from ultronforge.compress.ultron_x_proof import run_ultron_x_scientific_proof

    return run_ultron_x_scientific_proof()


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
