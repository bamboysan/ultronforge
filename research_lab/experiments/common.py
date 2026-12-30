"""Shared utilities for the UltronForge Autonomous AI Research Lab (`research_lab/`).

Provides structured append-only JSONL telemetry logging, hypothesis registry updates,
and reproducible hardware/environment stamping without touching `src/ultronforge/`.
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

LAB_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = LAB_ROOT / "state"
EXPERIMENTS_LOG = STATE_DIR / "experiments.jsonl"
HYPOTHESES_PATH = STATE_DIR / "hypotheses.json"
FINDINGS_PATH = STATE_DIR / "findings.md"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "cuda_available": False,
        "gpu_name": "CPU-only",
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass
    return info


def log_experiment(
    *,
    exp_id: str,
    hypothesis_id: str,
    title: str,
    status: str,  # "PASS" | "MIXED" | "FAIL"
    metrics: dict[str, Any],
    red_team_notes: list[str],
    summary: str,
    runtime_sec: float,
) -> dict[str, Any]:
    """Append a structured experiment record to `research_lab/state/experiments.jsonl`."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": utc_now_iso(),
        "exp_id": exp_id,
        "hypothesis_id": hypothesis_id,
        "title": title,
        "status": status,
        "runtime_sec": round(float(runtime_sec), 3),
        "summary": summary,
        "metrics": metrics,
        "red_team_notes": red_team_notes,
        "env": collect_env_info(),
    }
    with EXPERIMENTS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def update_hypothesis_verdict(
    hypothesis_id: str,
    *,
    status: str,  # "CONFIRMED" | "PARTIALLY_CONFIRMED" | "FALSIFIED"
    verdict: str,
    exp_id: str,
    measured_highlights: Optional[dict[str, Any]] = None,
) -> None:
    """Update a hypothesis entry inside `research_lab/state/hypotheses.json`."""
    if not HYPOTHESES_PATH.exists():
        return
    data = json.loads(HYPOTHESES_PATH.read_text(encoding="utf-8"))
    data["updated_at_utc"] = utc_now_iso()
    for h in data.get("hypotheses", []):
        if h.get("id") == hypothesis_id:
            h["status"] = status
            h["verdict"] = verdict
            ev = list(h.get("evidence_exp_ids") or [])
            if exp_id not in ev:
                ev.append(exp_id)
            h["evidence_exp_ids"] = ev
            if measured_highlights is not None:
                h["measured_highlights"] = measured_highlights
            break
    HYPOTHESES_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
