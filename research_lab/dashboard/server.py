"""Live Preview Web App for the UltronForge Autonomous AI Research Lab (`research_lab/dashboard/`).

Strictly isolated from `src/ultronforge/`. Serves an auto-refreshing interactive dashboard at
http://127.0.0.1:8799 displaying live hypothesis verdicts (H1-H9), real experiment telemetry from
`state/experiments.jsonl`, Phase 1 & Phase 2 visual analytics, Red-Team audit logs, and the v6 blueprint.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

DASHBOARD_DIR = Path(__file__).resolve().parent
LAB_ROOT = DASHBOARD_DIR.parent
STATE_DIR = LAB_ROOT / "state"
EXPERIMENTS_DIR = LAB_ROOT / "experiments"
PAPERS_DIR = LAB_ROOT / "papers"

# Each entry maps script_key -> (script_path, default_cli_args)
ALLOWED_EXPERIMENTS: dict[str, tuple[Path, list[str]]] = {
    "exp_001": (EXPERIMENTS_DIR / "exp_001_roofline_moe_storage_physics.py", []),
    "exp_002": (EXPERIMENTS_DIR / "exp_002_dfloat11_lossless_entropy_coding.py", []),
    "exp_002b": (EXPERIMENTS_DIR / "exp_002b_cond_ulp_v2.py", []),
    "exp_003": (EXPERIMENTS_DIR / "exp_003_speculative_tree_moe_coalescing.py", []),
    "exp_003b": (EXPERIMENTS_DIR / "exp_003b_moe_specstop_cold_budget.py", []),
    "exp_004": (EXPERIMENTS_DIR / "exp_004_tiered_hot_expert_prefetch_sim.py", []),
    "exp_005": (EXPERIMENTS_DIR / "exp_005_adaptive_precision_verifier_hybrid.py", []),
    "exp_006": (EXPERIMENTS_DIR / "exp_006_multilayer_moe_specstop.py", []),
    "exp_007": (EXPERIMENTS_DIR / "exp_007_condulp_v2_gpu_parallel_format.py", []),
    "exp_008": (EXPERIMENTS_DIR / "exp_008_hybrid_cpu_gpu_cold_compute.py", []),
    "exp_009": (
        EXPERIMENTS_DIR / "exp_009_colab_real_gpu_validation_harness.py",
        ["--smoke", "--output", str(STATE_DIR / "smoke_gate1_report.json")],
    ),
    "exp_010": (EXPERIMENTS_DIR / "exp_010_culp_v2_cuda_triton_kernel.py", []),
    "exp_011": (EXPERIMENTS_DIR / "exp_011_e2e_culp2_slab_engine_sim.py", []),
    "exp_011b": (EXPERIMENTS_DIR / "exp_011b_shared_layer_lut_slab_engine.py", []),
    "exp_012": (EXPERIMENTS_DIR / "exp_012_verify_colab_gate_suite.py", []),
    "exp_014": (EXPERIMENTS_DIR / "exp_014_v6_alpha_engine_e2e_poc.py", []),
    "exp_015": (EXPERIMENTS_DIR / "exp_015_fused_shared_lut_batched_kernel.py", []),
    "exp_016": (EXPERIMENTS_DIR / "exp_016_verify_gate3_live_moe_notebook.py", []),
}

app = FastAPI(title="UltronForge Autonomous AI Research Lab — Live Dashboard", version="4.0.0")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/lab/state")
def get_lab_state() -> dict[str, Any]:
    hyp_path = STATE_DIR / "hypotheses.json"
    exp_path = STATE_DIR / "experiments.jsonl"
    find_path = STATE_DIR / "findings.md"
    paper_path = PAPERS_DIR / "breakthrough_blueprint_v6.md"

    hypotheses = json.loads(hyp_path.read_text(encoding="utf-8")) if hyp_path.exists() else {"hypotheses": []}
    experiments: list[dict[str, Any]] = []
    if exp_path.exists():
        for line in exp_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                experiments.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    # Latest record per exp_id for clean summary charts while preserving full append-only history
    latest_by_exp: dict[str, dict[str, Any]] = {}
    for rec in experiments:
        latest_by_exp[str(rec.get("exp_id", ""))] = rec

    return {
        "hypotheses_doc": hypotheses,
        "experiments": experiments,
        "latest_by_exp": latest_by_exp,
        "findings_md": find_path.read_text(encoding="utf-8") if find_path.exists() else "",
        "paper_md": paper_path.read_text(encoding="utf-8") if paper_path.exists() else "",
        "available_scripts": sorted(ALLOWED_EXPERIMENTS.keys()),
    }


@app.post("/api/lab/run/{script_key}")
def run_experiment_script(script_key: str) -> dict[str, Any]:
    entry = ALLOWED_EXPERIMENTS.get(script_key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown experiment script '{script_key}'")
    script, cli_args = entry
    if not script.is_file():
        raise HTTPException(status_code=404, detail=f"Experiment script missing: '{script_key}'")
    proc = subprocess.run(
        [sys.executable, str(script), *cli_args],
        shell=False,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    return {
        "script_key": script_key,
        "exit_code": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-2000:],
    }


if __name__ == "__main__":
    import uvicorn

    print("[UltronForge Research Lab] Live Dashboard v2.0 -> http://127.0.0.1:8799", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8799, log_level="info")
