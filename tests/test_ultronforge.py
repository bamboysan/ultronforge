"""Core unit & end-to-end integration tests for UltronForge streaming, recipes, eval, and Studio API."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import numpy as np
from fastapi.testclient import TestClient

from ultronforge.colab.generator import generate_colab_notebook
from ultronforge.compress.quantize import quantize_groupwise_symmetric
from ultronforge.config import ForgeRecipe
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.core.streaming import (
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
)
from ultronforge.eval.benchmarks import ULTRON_BENCHMARK_SUITE, score_benchmark_outputs
from ultronforge.web.app import app


def test_sharded_streaming_roundtrip(tmp_path: Path) -> None:
    writer = ShardedSafetensorsWriter(tmp_path / "sharded", max_shard_size_bytes=2048)
    tensors = {
        f"model.layers.{i}.weight": np.full((16, 16), float(i + 1), dtype=np.float32)
        for i in range(6)
    }
    for k, v in tensors.items():
        writer.add_tensor(k, v)
    stats = writer.finalize(config={"num_hidden_layers": 6})
    assert stats.num_shards >= 3
    assert (tmp_path / "sharded" / "model.safetensors.index.json").exists()

    ckpt = SafetensorsCheckpoint(tmp_path / "sharded")
    assert set(ckpt.keys()) == set(tensors.keys())
    for k, expected in tensors.items():
        np.testing.assert_allclose(ckpt.get_tensor(k), expected)


def test_quantize_groupwise_symmetric_sqnr() -> None:
    rng = np.random.default_rng(123)
    w = rng.normal(size=(32, 64)).astype(np.float32)
    _, sqnr, _, _, q_bytes = quantize_groupwise_symmetric(w, bits=4, group_size=64)
    assert sqnr > 14.0
    assert q_bytes < w.size * 2


def test_flagship_recipes_and_colab_notebooks_syntax_valid(tmp_path: Path) -> None:
    recipes_dir = Path("recipes")
    yaml_files = sorted(recipes_dir.glob("*.yaml"))
    assert len(yaml_files) >= 3

    for yf in yaml_files:
        rec = ForgeRecipe.from_yaml(yf)
        est = estimate_recipe_resources(rec)
        assert est.feasibility in ("READY", "ADVISORY")
        assert len(est.artifact_sizes_gb) >= 1

        nb_out = tmp_path / f"{rec.name}.ipynb"
        generate_colab_notebook(rec, nb_out)
        assert nb_out.exists()
        reloaded = nbformat.read(str(nb_out), as_version=4)
        code_cells = [c for c in reloaded.cells if c.cell_type == "code"]
        assert len(code_cells) >= 3
        for cell in code_cells:
            ast.parse(cell.source)


def test_eval_suite_scoring() -> None:
    perfect = {
        "logic_01": "Ya, Budi pasti menguasai Python.",
        "logic_02": "$0.05",
        "logic_03": "5",
        "math_01": "x = 7",
        "math_02": "55",
        "math_03": "4 GB",
        "code_01": "O(log n)",
        "code_02": "s[::-1]",
        "code_03": "3",
        "id_01": "Sabtu",
        "id_02": "Jakarta",
        "id_03": "Kuantisasi menurunkan presisi bit bobot agar ukuran model ringan.",
        "gen_01": "11, 13, 17",
        "gen_02": "Only a sparse subset of active experts runs per token.",
    }
    res = score_benchmark_outputs(perfect)
    assert res["overall_score"] == 100.0
    assert len(res["items"]) == len(ULTRON_BENCHMARK_SUITE)


def test_studio_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/recipes").status_code == 200
    r_est = client.post(
        "/api/estimate",
        json={
            "name": "api_test_7b",
            "source": {"input": "org/model-7b", "param_billions": 7.0},
        },
    )
    assert r_est.status_code == 200
    assert r_est.json()["estimate"]["feasibility"] in ("READY", "ADVISORY")
