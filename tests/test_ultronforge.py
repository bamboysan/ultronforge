"""Comprehensive unit & end-to-end integration tests for UltronForge."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ultronforge.colab.generator import generate_colab_notebook
from ultronforge.compress.engine import CompressionEngine
from ultronforge.compress.pruning import (
    compute_block_influence,
    prune_layers_streaming,
    prune_semi_structured_2_4,
    prune_wanda,
)
from ultronforge.compress.quantize import profile_checkpoint_quantization, quantize_groupwise_symmetric
from ultronforge.compress.svd import compress_matrix_svd
from ultronforge.config import (
    CompressionConfig,
    DepthPruningConfig,
    ForgeRecipe,
    MergeConfig,
    ModelSpec,
    QuantizationConfig,
    RuntimeConfig,
    SVDConfig,
    WeightPruningConfig,
)
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.core.streaming import (
    SafetensorsCheckpoint,
    ShardedSafetensorsWriter,
    create_synthetic_checkpoint,
)
from ultronforge.demo import run_local_sandbox_forge
from ultronforge.eval.benchmarks import ULTRON_BENCHMARK_SUITE, score_benchmark_outputs
from ultronforge.heal.distill import (
    TopKLogitCache,
    compute_distillation_loss,
    fuse_teacher_topk_distributions,
)
from ultronforge.merge.algorithms import (
    merge_dare_ties,
    merge_della,
    merge_linear,
    merge_slerp,
    merge_task_arithmetic,
    merge_ties,
)
from ultronforge.merge.engine import MergeEngine
from ultronforge.merge.evolutionary import EvolutionaryMergeOptimizer, LayerGenome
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


def test_merge_algorithms_math_properties() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=(32, 32)).astype(np.float32)
    d1 = base + rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)
    d2 = base + rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)

    lin, _ = merge_linear([d1, d2], [0.25, 0.75], normalize=True)
    np.testing.assert_allclose(lin, 0.25 * d1 + 0.75 * d2, atol=1e-5)

    # SLERP preserves interpolated norm
    slerp_mid, _ = merge_slerp(d1, d2, t=0.5)
    expected_norm = 0.5 * (np.linalg.norm(d1) + np.linalg.norm(d2))
    assert abs(np.linalg.norm(slerp_mid) - expected_norm) < 1e-3

    # Task arithmetic exactness
    ta, _ = merge_task_arithmetic(base, [d1, d2], [0.5, 0.5], lambda_scale=1.0)
    np.testing.assert_allclose(ta, base + 0.5 * (d1 - base) + 0.5 * (d2 - base), atol=1e-5)

    # TIES, DARE-TIES, DELLA all produce finite, bounded updates & valid agreement stats
    for fn, kwargs in [
        (merge_ties, {"densities": [0.5, 0.5]}),
        (merge_dare_ties, {"drop_rate": 0.3, "density": 0.6, "seed": 11}),
        (merge_della, {"drop_rate": 0.3, "epsilon": 0.15, "seed": 11}),
    ]:
        out, diag = fn(base, [d1, d2], [1.0, 1.0], **kwargs)
        assert np.all(np.isfinite(out))
        assert 0.0 <= diag.sign_agreement_rate <= 1.0
        assert diag.delta_l2_norm > 0.0


def test_streaming_merge_and_frankenmoe(tmp_path: Path) -> None:
    b_dir = tmp_path / "base"
    c_dir = tmp_path / "coder"
    m_dir = tmp_path / "math"
    create_synthetic_checkpoint(b_dir, num_layers=4, hidden_size=32, intermediate_size=64, seed=1)
    create_synthetic_checkpoint(c_dir, num_layers=4, hidden_size=32, intermediate_size=64, seed=2, base_checkpoint=b_dir)
    create_synthetic_checkpoint(m_dir, num_layers=4, hidden_size=32, intermediate_size=64, seed=3, base_checkpoint=b_dir)

    ckpt_map = {"base": b_dir, "coder": c_dir, "math": m_dir}

    # Test DELLA merge
    rec_della = ForgeRecipe(
        name="t_della",
        models=[
            ModelSpec(id="base", role="base", weight=1.0),
            ModelSpec(id="coder", role="donor", weight=0.6),
            ModelSpec(id="math", role="donor", weight=0.6),
        ],
        merge=MergeConfig(enabled=True, method="della"),
        runtime=RuntimeConfig(dtype="float32"),
    )
    rep = MergeEngine(rec_della).run(ckpt_map, tmp_path / "out_della")
    assert rep.output_stats.num_layers == 4
    assert (tmp_path / "out_della" / "ultron_manifest.json").exists()

    # Test FrankenMoE Sparse Upcycling
    rec_moe = ForgeRecipe(
        name="t_moe",
        models=[
            ModelSpec(id="base", role="base", weight=1.0),
            ModelSpec(id="coder", role="donor", weight=1.0),
            ModelSpec(id="math", role="donor", weight=1.0),
        ],
        merge=MergeConfig(enabled=True, method="frankenmoe", moe_num_experts_per_tok=2),
        runtime=RuntimeConfig(dtype="float32"),
    )
    moe_rep = MergeEngine(rec_moe).run(ckpt_map, tmp_path / "out_moe")
    moe_ckpt = SafetensorsCheckpoint(tmp_path / "out_moe")
    assert moe_ckpt.load_config()["num_local_experts"] == 3
    assert moe_ckpt.has_key("model.layers.0.mlp.gate.weight")
    assert moe_ckpt.has_key("model.layers.0.mlp.experts.2.gate_proj.weight")
    assert moe_rep.extra["num_experts"] == 3


def test_surgical_compression_modules(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # ShortGPT Block Influence: identity layer -> BI ~ 0; orthogonal transform -> BI ~ 1
    x = rng.normal(size=(8, 32)).astype(np.float32)
    assert compute_block_influence(x, x) < 1e-5
    assert compute_block_influence(x, -x) > 1.9

    # Wanda per-row sparsity
    w = rng.normal(size=(32, 64)).astype(np.float32)
    act = rng.uniform(0.5, 3.0, size=(64,)).astype(np.float32)
    w_pruned, sp = prune_wanda(w, act, sparsity=0.25)
    assert 0.22 <= sp <= 0.28

    # 2:4 semi-structured exactness: every block of 4 must have at most 2 non-zeros
    w_24, sp_24 = prune_semi_structured_2_4(w, act)
    assert abs(sp_24 - 0.5) < 1e-6
    blocks = w_24.reshape(32, 16, 4)
    assert np.all(np.count_nonzero(blocks, axis=-1) == 2)

    # ASVD low-rank compression preserves energy
    u_true = rng.normal(size=(48, 8)).astype(np.float32)
    v_true = rng.normal(size=(8, 48)).astype(np.float32)
    low_rank_w = u_true @ v_true + rng.normal(0.0, 0.01, size=(48, 48)).astype(np.float32)
    svd_res = compress_matrix_svd(low_rank_w, rank_ratio=0.5, min_energy=0.95, activation_scales=rng.uniform(0.5, 2.0, size=48))
    assert svd_res.energy_retained >= 0.95
    assert svd_res.relative_frobenius_error < 0.1

    # Group-wise INT4 quantization SQNR sanity
    _, sqnr, _, _, q_bytes = quantize_groupwise_symmetric(w, bits=4, group_size=64)
    assert sqnr > 14.0
    assert q_bytes < w.size * 2

    # End-to-end streaming CompressionEngine
    src = tmp_path / "src_model"
    create_synthetic_checkpoint(src, num_layers=6, hidden_size=32, intermediate_size=64, seed=9)
    rec = ForgeRecipe(
        name="t_comp",
        models=[ModelSpec(id="src_model", role="base")],
        compress=CompressionConfig(
            depth_pruning=DepthPruningConfig(enabled=True, drop_layers=2, protect_first_n=1, protect_last_n=1),
            weight_pruning=WeightPruningConfig(enabled=True, method="wanda", sparsity=0.25),
            svd=SVDConfig(enabled=True, method="asvd", rank_ratio=0.75, min_energy=0.9),
            quantization=QuantizationConfig(enabled=True, format="simulated_int4", group_size=32),
        ),
        runtime=RuntimeConfig(dtype="float32"),
    )
    crep = CompressionEngine(rec).run(src, tmp_path / "comp_model")
    assert crep.output_stats.num_layers == 4
    assert len(crep.dropped_layers) == 2
    assert crep.structural_param_reduction_pct > 20.0
    assert crep.quantization_profile["compression_ratio"] > 2.5


def test_evolutionary_optimizer_improves_fitness() -> None:
    target_w = np.array([[0.8, 0.2], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8]])

    def eval_fn(g: LayerGenome) -> float:
        err = np.mean(np.abs(g.layer_weights - target_w))
        return float(92.0 - err * 45.0)

    opt = EvolutionaryMergeOptimizer(
        num_layers=4, num_donors=2, population_size=8, generations=10, size_penalty=0.1, seed=42
    )
    res = opt.optimize(eval_fn)
    assert res.history[-1].best_fitness >= res.history[0].best_fitness
    assert len(res.pareto_front) >= 1


def test_multi_teacher_offline_topk_confidence_fusion(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    n, vocab = 10, 64
    t1_logits = rng.normal(0.0, 0.5, size=(n, vocab)).astype(np.float32)
    t2_logits = rng.normal(0.0, 0.5, size=(n, vocab)).astype(np.float32)
    gt = rng.integers(0, vocab, size=(n,), dtype=np.int32)
    # T1 super sharp on rows 0..4, T2 super sharp on rows 5..9
    for i in range(n):
        if i < 5:
            t1_logits[i, gt[i]] += 9.0
        else:
            t2_logits[i, gt[i]] += 9.0

    c1 = TopKLogitCache.from_dense_logits("coder", t1_logits, top_k=16, temperature=1.5)
    c2 = TopKLogitCache.from_dense_logits("math", t2_logits, top_k=16, temperature=1.5)
    saved = c1.save(tmp_path / "t1.npz")
    c1_reloaded = TopKLogitCache.load(saved)
    np.testing.assert_array_equal(c1.token_ids, c1_reloaded.token_ids)

    fused_ids, fused_probs, eff_w = fuse_teacher_topk_distributions([c1_reloaded, c2], [1.0, 1.0], confidence_weighted=True)
    # Confidence weighting MUST give teacher 1 dominant weight on rows 0..4, teacher 2 on rows 5..9
    assert float(np.mean(eff_w[:5, 0])) > 0.75
    assert float(np.mean(eff_w[5:, 1])) > 0.75

    for loss_type in ("forward_kl", "reverse_kl", "jsd"):
        metrics = compute_distillation_loss(
            0.5 * (t1_logits + t2_logits),
            fused_ids,
            fused_probs,
            gt,
            loss_type=loss_type,  # type: ignore[arg-type]
        )
        assert np.isfinite(metrics["total_loss"]) and metrics["total_loss"] >= 0.0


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
        assert len(code_cells) >= 6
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


def test_local_sandbox_and_studio_api(tmp_path: Path) -> None:
    sandbox_res = run_local_sandbox_forge(output_root=tmp_path / "sb", merge_method="della")
    assert Path(sandbox_res["report_path"]).exists()
    assert len(sandbox_res["eval_report"]["entries"]) == 5

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/recipes").status_code == 200
    r_est = client.post(
        "/api/estimate",
        json={
            "name": "api_test_7b",
            "models": [
                {"id": "Qwen/Qwen2.5-7B-Instruct", "role": "base", "weight": 1.0},
                {"id": "Qwen/Qwen2.5-Coder-7B-Instruct", "role": "donor", "weight": 0.6},
            ],
        },
    )
    assert r_est.status_code == 200
    assert r_est.json()["estimate"]["feasibility"] in ("READY", "ADVISORY")
