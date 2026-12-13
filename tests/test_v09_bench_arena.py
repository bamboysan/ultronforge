"""Milestone 3 (v0.9.0) Real PyTorch Benchmark Arena Tests:
- Reproducible 3-Architecture Frontier Stress Arena (Dense, 2D Separated-Expert MoE, 3D Fused MoE + PLE N-Gram)
- Scientific superiority verification: ULTRON-X vs uniform INT2_RTN & Pareto frontier membership
- GSM8K numeric answer extractor & scorer + live PyTorch model Perplexity/KL benchmark
- CLI `ultronforge bench` + Studio API `POST /api/bench/arena` + JSON/Markdown/SVG artifact validation
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn


def test_gsm8k_numeric_extractor_and_scorer() -> None:
    from ultronforge.eval.arena import GSM8K_EVAL_ITEMS, extract_numeric_answer, score_gsm8k_outputs

    assert extract_numeric_answer("3 * 12 = 36, 4 * 2.5 = 10, total = 46.\n#### 46") == 46.0
    assert extract_numeric_answer("The total is $9,000 tokens.") == 9000.0
    assert extract_numeric_answer("Inactive share is 96.875%.") == 96.875
    assert extract_numeric_answer("No digits here") is None

    perfect = {item["id"]: f"Step-by-step... #### {item['answer']}" for item in GSM8K_EVAL_ITEMS}
    res = score_gsm8k_outputs(perfect)
    assert res["accuracy_pct"] == 100.0
    assert res["correct"] == len(GSM8K_EVAL_ITEMS)


def test_three_architecture_frontier_arena_and_artifacts(tmp_path: Path) -> None:
    from ultronforge.eval.arena import run_three_architecture_arena

    out_dir = tmp_path / "arena_out"
    report = run_three_architecture_arena(seed=42, device="cpu", output_dir=out_dir)

    assert set(report["architectures"].keys()) == {"dense_swiglu", "moe_2d_separated", "moe_3d_fused_ple"}

    for arch_key, rows in report["architectures"].items():
        by_meth = {r["method"]: r for r in rows}
        assert {"BF16", "FP8_E4M3", "INT4_RTN", "INT2_RTN", "ULTRON_X_ULTRA", "ULTRON_X_EXTREME", "ULTRON_X_SUB10GB"} <= set(by_meth)

        # Reference BF16 must have exact 0.0 KL & 100% Top-1 agreement
        assert by_meth["BF16"]["kl_div"] == 0.0
        assert by_meth["BF16"]["top1_agree_pct"] == 100.0
        assert by_meth["BF16"]["is_pareto"] is True

        # ULTRON-X ULTRA & EXTREME must strictly crush naive uniform INT2_RTN on Logit KL-Divergence!
        assert by_meth["ULTRON_X_ULTRA"]["kl_div"] < by_meth["INT2_RTN"]["kl_div"], f"{arch_key}: ULTRA vs INT2"
        assert by_meth["ULTRON_X_EXTREME"]["kl_div"] < by_meth["INT2_RTN"]["kl_div"], f"{arch_key}: EXTREME vs INT2"

        # On both MoE architectures, ULTRON_X_SUB10GB must achieve strong compression (> 4.5x) & beat INT2 on KL!
        if "moe" in arch_key:
            assert by_meth["ULTRON_X_SUB10GB"]["ratio_vs_bf16"] >= 4.5
            assert by_meth["ULTRON_X_SUB10GB"]["kl_div"] < by_meth["INT2_RTN"]["kl_div"]
            assert by_meth["ULTRON_X_SUB10GB"]["top1_agree_pct"] >= by_meth["INT2_RTN"]["top1_agree_pct"]

    # Validate exported JSON, Markdown, and well-formed SVG Pareto chart
    json_p = out_dir / "arena_report.json"
    md_p = out_dir / "arena_report.md"
    svg_p = out_dir / "arena_pareto.svg"
    assert json_p.exists() and md_p.exists() and svg_p.exists()

    parsed_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert parsed_json["seed"] == 42
    md_text = md_p.read_text(encoding="utf-8")
    assert "ULTRON_X_SUB10GB" in md_text and "Logit KL" in md_text
    svg_root = ET.fromstring(svg_p.read_text(encoding="utf-8"))
    assert svg_root.tag.endswith("svg")


def test_benchmark_live_model_local_pytorch_ppl_kl_and_gsm8k(tmp_path: Path) -> None:
    from ultronforge.eval.arena import benchmark_live_model

    class TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 32) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **kwargs):
            # Deterministic stub emitting "#### 46" encoded as ASCII bytes
            ans_ids = torch.tensor([[ord(c) % 128 for c in " #### 46"]], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, ans_ids], dim=1)

    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, text: str, return_tensors: str = "pt"):
            ids = [max(1, ord(c) % 128) for c in text[:48]]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "".join(chr(int(i)) for i in ids)

    torch.manual_seed(5)
    ref = TinyCausalLM().eval()
    cand = TinyCausalLM().eval()
    cand.load_state_dict(ref.state_dict())
    with torch.no_grad():
        cand.head.weight.add_(torch.randn_like(cand.head.weight) * 0.02)

    res = benchmark_live_model(
        "synthetic-live-model",
        reference_target="synthetic-ref",
        max_new_tokens=8,
        device="cpu",
        output_dir=tmp_path / "live_out",
        _injected_model=cand,
        _injected_tokenizer=TinyTokenizer(),
        _injected_ref_model=ref,
    )
    assert res["mode"] == "local_pytorch"
    assert res["perplexity"] > 1.0
    assert res["eval_tokens"] > 50
    assert res["kl_div_vs_ref"] is not None and res["kl_div_vs_ref"] >= 0.0
    assert res["top1_agree_vs_ref_pct"] is not None and res["top1_agree_vs_ref_pct"] > 50.0
    assert res["decode_tok_s"] > 0.0
    assert res["gsm8k"]["correct"] >= 1
    assert (tmp_path / "live_out" / "live_bench_report.json").exists()


def test_cli_bench_and_studio_api_bench_arena(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    from ultronforge.cli import app as cli_app
    from ultronforge.web.app import app as web_app

    runner = CliRunner()
    out_dir = tmp_path / "cli_arena"
    cli_res = runner.invoke(cli_app, ["bench", "--arena", "--seed", "7", "-o", str(out_dir)])
    assert cli_res.exit_code == 0, cli_res.output
    assert "Arena Complete" in cli_res.output
    assert (out_dir / "arena_pareto.svg").exists()

    import shutil
    from ultronforge.web import app as web_mod

    client = TestClient(web_app)
    try:
        r = client.post("/api/bench/arena", json={"seed": 7})
        assert r.status_code == 200
        body = r.json()
        assert "dense_swiglu" in body["report"]["architectures"]
        assert body["artifacts"]["svg"].endswith("arena_pareto.svg")
    finally:
        shutil.rmtree(web_mod.RUNS_DIR / "bench_arena_seed7", ignore_errors=True)
