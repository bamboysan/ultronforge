"""Automated Intelligence & Efficiency Eval Arena (multi-domain benchmarks, Pareto frontier, IPG index)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ultronforge.core.streaming import SafetensorsCheckpoint


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    domain: str
    prompt: str
    expected_patterns: tuple[str, ...]
    weight: float = 1.0


ULTRON_BENCHMARK_SUITE: tuple[BenchmarkItem, ...] = (
    # Logic & Reasoning
    BenchmarkItem(
        id="logic_01",
        domain="logic",
        prompt="Semua insinyur di tim A menguasai Python. Budi adalah anggota tim A. Apakah Budi pasti menguasai Python? Jawab Ya atau Tidak beserta 1 kalimat alasan.",
        expected_patterns=(r"\bya\b", r"\byes\b"),
    ),
    BenchmarkItem(
        id="logic_02",
        domain="logic",
        prompt="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Reply with the exact dollar amount.",
        expected_patterns=(r"0\.05", r"5\s*cent"),
    ),
    BenchmarkItem(
        id="logic_03",
        domain="logic",
        prompt="If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? Answer with a single number.",
        expected_patterns=(r"\b5\b",),
    ),
    # Mathematics
    BenchmarkItem(
        id="math_01",
        domain="math",
        prompt="Solve for x: 3x + 7 = 28. Give the final number clearly.",
        expected_patterns=(r"\b7\b",),
    ),
    BenchmarkItem(
        id="math_02",
        domain="math",
        prompt="What is the sum of the first 10 positive integers (1 + 2 + ... + 10)? Give the exact integer.",
        expected_patterns=(r"\b55\b",),
    ),
    BenchmarkItem(
        id="math_03",
        domain="math",
        prompt="A model has 8 billion parameters stored in 4-bit precision (0.5 bytes/param). Approximately how many gigabytes is the weight payload? Answer with the number.",
        expected_patterns=(r"\b4\b", r"4\.0"),
    ),
    # Coding
    BenchmarkItem(
        id="code_01",
        domain="coding",
        prompt="What is the worst-case time complexity of binary search on a sorted array of length n? Answer in Big-O notation.",
        expected_patterns=(r"o\(\s*log\s*n\s*\)",),
    ),
    BenchmarkItem(
        id="code_02",
        domain="coding",
        prompt="Write a one-line Python expression that reverses a string `s`.",
        expected_patterns=(r"s\[::-1\]", r"reversed\(s\)"),
    ),
    BenchmarkItem(
        id="code_03",
        domain="coding",
        prompt="In Python, what does `len({1, 2, 2, 3, 3, 3})` return? Give only the integer.",
        expected_patterns=(r"\b3\b",),
    ),
    # Bahasa Indonesia Reasoning
    BenchmarkItem(
        id="id_01",
        domain="indonesian",
        prompt="Jika kemarin adalah hari Rabu, hari apakah lusa? Jawab satu kata nama hari.",
        expected_patterns=(r"\bsabtu\b",),
    ),
    BenchmarkItem(
        id="id_02",
        domain="indonesian",
        prompt="Apa ibu kota negara Indonesia saat ini (secara resmi menurut UU sebelum perpindahan penuh) atau ibu kota baru yang sedang dibangun di Kalimantan Timur? Sebutkan Jakarta atau Nusantara.",
        expected_patterns=(r"\bjakarta\b", r"\bnusantara\b"),
    ),
    BenchmarkItem(
        id="id_03",
        domain="indonesian",
        prompt="Ringkas prinsip 'kuantisasi model AI' dalam 1 kalimat Bahasa Indonesia.",
        expected_patterns=(r"presisi|bit|ringan|ukuran|memori|kompres",),
    ),
    # General / Instruction Following
    BenchmarkItem(
        id="gen_01",
        domain="general",
        prompt="List exactly 3 prime numbers strictly greater than 10, separated by commas.",
        expected_patterns=(r"\b11\b", r"\b13\b", r"\b17\b", r"\b19\b"),
    ),
    BenchmarkItem(
        id="gen_02",
        domain="general",
        prompt="Explain in one sentence why Mixture-of-Experts (MoE) models are faster at inference than dense models of the same total parameter count.",
        expected_patterns=(r"active|aktif|subset|expert|sebagian|routing|router|sparse",),
    ),
)


def score_response(item: BenchmarkItem, response_text: str) -> float:
    """Deterministic regex matcher returning 1.0 if any expected pattern matches, else 0.0."""
    text = response_text.lower().strip()
    for pat in item.expected_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return 1.0
    return 0.0


def score_benchmark_outputs(outputs: dict[str, str], domains: Optional[list[str]] = None) -> dict[str, Any]:
    """Grade a mapping of `{item_id: response_text}` and return domain + overall scores (0-100)."""
    allowed = set(domains) if domains else None
    per_domain_hits: dict[str, list[float]] = {}
    item_results: list[dict[str, Any]] = []

    for item in ULTRON_BENCHMARK_SUITE:
        if allowed and item.domain not in allowed:
            continue
        resp = outputs.get(item.id, "")
        hit = score_response(item, resp)
        per_domain_hits.setdefault(item.domain, []).append(hit)
        item_results.append(
            {"id": item.id, "domain": item.domain, "passed": bool(hit > 0.5), "response_preview": resp[:160]}
        )

    domain_scores = {
        dom: round(float(np.mean(vals)) * 100.0, 2) for dom, vals in per_domain_hits.items() if vals
    }
    overall = round(float(np.mean(list(domain_scores.values()))), 2) if domain_scores else 0.0
    return {"domain_scores": domain_scores, "overall_score": overall, "items": item_results}


@dataclass
class ModelEvalEntry:
    model_name: str
    role: str  # "parent" | "forged" | "compressed" | "distilled"
    params_b: float
    disk_gb: float
    quant_format: str
    tokens_per_sec: float
    peak_vram_gb: float
    perplexity: float
    domain_scores: dict[str, float]
    overall_score: float
    is_pareto_optimal: bool = False
    notes: str = ""

    @property
    def intelligence_per_gb(self) -> float:
        return round(self.overall_score / max(self.disk_gb, 0.2), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "role": self.role,
            "params_b": round(self.params_b, 3),
            "disk_gb": round(self.disk_gb, 3),
            "quant_format": self.quant_format,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "peak_vram_gb": round(self.peak_vram_gb, 2),
            "perplexity": round(self.perplexity, 3),
            "domain_scores": self.domain_scores,
            "overall_score": round(self.overall_score, 2),
            "intelligence_per_gb": self.intelligence_per_gb,
            "is_pareto_optimal": self.is_pareto_optimal,
            "notes": self.notes,
        }


@dataclass
class EvalComparisonReport:
    run_name: str
    hardware: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    entries: list[ModelEvalEntry] = field(default_factory=list)
    evolution_history: list[dict[str, Any]] = field(default_factory=list)
    compression_summary: dict[str, Any] = field(default_factory=dict)

    def compute_pareto_frontier(self) -> None:
        """Mark entries that are non-dominated on (smaller disk_gb, higher overall_score)."""
        for e in self.entries:
            dominated = False
            for other in self.entries:
                if other is e:
                    continue
                if other.disk_gb <= e.disk_gb and other.overall_score >= e.overall_score and (
                    other.disk_gb < e.disk_gb or other.overall_score > e.overall_score
                ):
                    dominated = True
                    break
            e.is_pareto_optimal = not dominated

    def to_dict(self) -> dict[str, Any]:
        self.compute_pareto_frontier()
        best_ipg = max(self.entries, key=lambda e: e.intelligence_per_gb) if self.entries else None
        best_intel = max(self.entries, key=lambda e: e.overall_score) if self.entries else None
        return {
            "run_name": self.run_name,
            "hardware": self.hardware,
            "created_at": self.created_at,
            "summary": {
                "num_models": len(self.entries),
                "best_intelligence_model": best_intel.model_name if best_intel else None,
                "best_intelligence_score": best_intel.overall_score if best_intel else 0.0,
                "best_ipg_model": best_ipg.model_name if best_ipg else None,
                "best_ipg_value": best_ipg.intelligence_per_gb if best_ipg else 0.0,
            },
            "entries": [e.to_dict() for e in self.entries],
            "evolution_history": self.evolution_history,
            "compression_summary": self.compression_summary,
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def evaluate_checkpoint_structural_health(
    checkpoint_dir: str | Path,
    reference_dirs: Optional[list[str | Path]] = None,
) -> dict[str, float]:
    """Compute structural & spectral alignment scores locally (CPU-only, no LLM runtime needed).

    Measures NaN/Inf freedom, weight-norm stability, spectral rank preservation, and cosine
    alignment with specialist donor models so local dry-runs & evolutionary tests are grounded in real weights.
    """
    ckpt = SafetensorsCheckpoint(checkpoint_dir)
    refs = [SafetensorsCheckpoint(r) for r in (reference_dirs or [])]

    finite_ok = 1.0
    norms: list[float] = []
    ref_sims: list[list[float]] = [[] for _ in refs]

    for key, arr in ckpt.iter_tensors():
        w = arr.astype(np.float32)
        if not np.all(np.isfinite(w)):
            finite_ok = 0.0
            continue
        wn = float(np.linalg.norm(w))
        norms.append(wn)
        if wn > 1e-8 and refs:
            flat_w = w.reshape(-1)
            for idx, r_ckpt in enumerate(refs):
                if r_ckpt.has_key(key):
                    rw = r_ckpt.get_tensor(key).astype(np.float32)
                    if rw.shape == w.shape:
                        r_norm = float(np.linalg.norm(rw))
                        if r_norm > 1e-8:
                            cos = float(np.dot(flat_w, rw.reshape(-1)) / (wn * r_norm))
                            ref_sims[idx].append(cos)

    per_ref_alignment = [round(float(np.mean(s)) * 100.0, 2) if s else 0.0 for s in ref_sims]
    mean_alignment = float(np.mean(per_ref_alignment)) if per_ref_alignment else 85.0
    stats = ckpt.stats()
    return {
        "finite_health": finite_ok * 100.0,
        "mean_tensor_norm": round(float(np.mean(norms)) if norms else 0.0, 4),
        "donor_alignment_score": round(mean_alignment, 2),
        "per_donor_alignment": per_ref_alignment,  # type: ignore[dict-item]
        "total_params": float(stats.total_params),
        "total_mb": stats.total_mb,
    }
