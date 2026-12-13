"""Milestone 4 (v1.0.0) Global Release Tests:
- vLLM Quantization Plugin Bridge (`UltronXQuantConfig`, Zero-Materialization `UltronXLinearMethod` & `UltronXMoEMethod`)
- Studio UI v1.0.0 Benchmark Arena integration
- Launch Package Documentation (`WHITEPAPER.md`, `VLLM_INTEGRATION.md`, `LAUNCH_PLAYBOOK.md`) & global cleanliness
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def test_vllm_plugin_config_and_zero_materialization_linear_equivalence(tmp_path: Path) -> None:
    from ultronforge.compress.ultron_x_runtime import _build_base3_lut_runtime
    from ultronforge.compress.ultron_x_stream_pt import _compress_2d_dense_pt
    from ultronforge.eval.arena import _reconstruct_ultron_x_2d
    from ultronforge.serve.vllm_plugin import (
        UltronXLinearMethod,
        UltronXMoEMethod,
        UltronXQuantConfig,
        get_vllm_launch_command,
        register_ultron_x_vllm_plugin,
    )

    # Checkpoint config parsing
    cfg_dir = tmp_path / "ux_ckpt"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps({"ultron_x_codec": {"version": "4.0", "mode": "ULTRON_X_EXTREME", "group_size": 64}}),
        encoding="utf-8",
    )
    qcfg = UltronXQuantConfig.from_checkpoint(cfg_dir)
    assert qcfg.get_name() == "ultron_x"
    assert qcfg.mode == "ULTRON_X_EXTREME"
    assert qcfg.group_size == 64
    assert isinstance(qcfg.get_quant_method(object(), prefix="mlp.gate_proj"), UltronXLinearMethod)
    assert isinstance(qcfg.get_quant_method(object(), prefix="mlp.experts"), UltronXMoEMethod)

    # Registration returns clean structured status regardless of whether vllm is installed
    reg = register_ultron_x_vllm_plugin()
    assert reg["method"] == "ultron_x"
    assert "registered" in reg

    # Launch command helper
    cmd = get_vllm_launch_command("./my_model", port=8080)
    assert "--quantization" in cmd and "ultron_x" in cmd and "8080" in cmd

    # Real PyTorch exact equivalence: UltronXLinearMethod.apply vs unpacked dense reconstruction
    torch.manual_seed(123)
    m, n = 128, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.05
    packed, meta = _compress_2d_dense_pt(
        w, core_rank_ratio=0.10, salient_fraction=0.015, num_planes=1, group_size=64, device="cpu"
    )
    lut = _build_base3_lut_runtime(torch.device("cpu"))
    w_rec = _reconstruct_ultron_x_2d(packed, meta, lut)

    u = (packed["core_u_q"].float() * packed["core_u_scale"].float().unsqueeze(1))
    v = (packed["core_v_q"].float() * packed["core_v_scale"].float().unsqueeze(1))
    layer_tensors = {
        "core_u": u,
        "core_v": v,
        "outlier_idx": packed["outlier_idx"],
        "outlier_val": packed["outlier_val"],
        "planes_packed": [packed["plane0_packed"]],
        "planes_scale": [packed["plane0_scale"]],
    }
    x = torch.randn((3, 4, n), dtype=torch.float32)
    bias = torch.randn(m, dtype=torch.float32) * 0.1

    lin_method = UltronXLinearMethod(qcfg)
    y_factored = lin_method.apply(
        layer_tensors,
        x,
        out_features=m,
        in_features=n,
        hadamard_block=meta["hadamard_block"],
        group_size=meta["group_size"],
        bias=bias,
    )
    y_ref = F.linear(x, w_rec, bias)
    assert tuple(y_factored.shape) == (3, 4, m)
    assert (y_factored - y_ref).abs().max().item() < 1e-4


def test_v10_studio_ui_and_launch_docs_completeness() -> None:
    from fastapi.testclient import TestClient

    from ultronforge import __version__
    from ultronforge.web.app import app as studio_app

    assert __version__ >= "1.0.0"

    client = TestClient(studio_app)
    html = client.get("/").text
    assert "runBenchArena()" in html
    assert "Run 3-Arch Benchmark Arena" in html
    assert "bench --arena" in html

    root = Path(__file__).resolve().parents[1]
    for doc_rel in (
        "docs/WHITEPAPER.md",
        "docs/VLLM_INTEGRATION.md",
        "docs/LAUNCH_PLAYBOOK.md",
        "docs/assets/banner.svg",
        "docs/assets/benchmark_pareto.svg",
    ):
        p = root / doc_rel
        assert p.exists(), f"Missing v1.0.0 launch asset: {doc_rel}"
        txt = p.read_text(encoding="utf-8").lower()
        for forbidden in ("bamboyid", "colab l4", "nvidia l4", "5tb", "laptop 14", "upload_large_folder"):
            assert forbidden not in txt, f"Forbidden phrase '{forbidden}' found in {doc_rel}"
