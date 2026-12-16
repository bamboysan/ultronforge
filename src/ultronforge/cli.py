"""UltronForge Enterprise CLI: inspect, validate, compile cloud notebooks, model-card, compress, merge, demo, and IDE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ultronforge import __version__
from ultronforge.arch.introspector import inspect_model_architecture
from ultronforge.colab.generator import generate_colab_notebook, generate_github_colab_notebook
from ultronforge.compress.engine import CompressionEngine
from ultronforge.config import ForgeRecipe
from ultronforge.core.backend import get_runtime_capabilities
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.demo import run_local_sandbox_forge
from ultronforge.hub.publisher import generate_hf_model_card
from ultronforge.merge.engine import MergeEngine

app = typer.Typer(
    name="ultronforge",
    help="UltronForge — Universal High-Fidelity LLM Compression, Quantization & Hugging Face Publishing Platform.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def info() -> None:
    """Display local runtime capabilities, fused kernel tier, and UltronForge version."""
    from ultronforge.kernels.cuda_ext import get_kernel_backend_status

    caps = get_runtime_capabilities()
    kstat = get_kernel_backend_status()
    console.print(
        Panel.fit(
            f"[bold cyan]UltronForge v{__version__}[/bold cyan]\n"
            f"Runtime Device: [green]{caps['device_name']}[/green]\n"
            f"PyTorch: {caps['has_torch']} | CUDA: {caps['has_cuda']} | BF16: {caps['bf16_supported']}\n"
            f"Kernel Tier: [bold]{kstat['active_tier']}[/bold] (CUDA C++: {kstat['cuda_cpp_ext_ready']} | Triton: {kstat['triton_cuda_ready']})",
            title="Runtime Capabilities",
        )
    )


@app.command()
def inspect(
    model_input: str = typer.Argument(..., help="HF URL, HF Repo ID, 'ollama run ...' tag, or local path."),
    offline: bool = typer.Option(False, "--offline", help="Disable network metadata queries."),
) -> None:
    """Resolve and dynamically introspect any LLM architecture without downloading weights."""
    resolved, prof = inspect_model_architecture(model_input, allow_network=not offline)
    table = Table(title=f"Architecture Introspection: {prof.repo_or_path}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Source Kind", f"{resolved.source_kind} ({resolved.resolution_note})")
    table.add_row("Model Type / Class", f"{prof.model_type} / {prof.architecture_class}")
    table.add_row("Topology", f"Sparse MoE ({prof.num_experts} experts, top-{prof.num_active_experts})" if prof.is_moe else "Dense Transformer")
    table.add_row("Attention / Layers", f"{prof.attention_type} | {prof.num_layers} layers (prefix: {prof.layer_prefix})")
    table.add_row("Dimensions", f"hidden={prof.hidden_size} | inter={prof.intermediate_size} | vocab={prof.vocab_size}")
    table.add_row("Native MTP", f"Yes ({prof.mtp_num_layers} layers)" if prof.has_native_mtp else "No")
    table.add_row("Source Precision", f"{prof.source_dtype} (FP8 pre-quantized: {prof.is_prequantized_fp8})")
    table.add_row("Est. Parameters / Disk", f"~{prof.estimated_params_b:.2f}B (~{prof.source_disk_gb:.1f} GB across {prof.num_shards} shard(s))")
    table.add_row("GGUF Pre-Flight", prof.gguf_compatibility)
    table.add_row("trust_remote_code Needed", str(prof.requires_trust_remote_code))
    console.print(table)
    for w in prof.warnings:
        console.print(f"  [yellow]![/yellow] {w}")


@app.command()
def validate(recipe_path: Path = typer.Argument(..., exists=True, help="Path to ForgeRecipe YAML file.")) -> None:
    """Validate a ForgeRecipe YAML and compute artifact sizes, memory footprint, and storage strategy."""
    recipe = ForgeRecipe.from_yaml(recipe_path)
    est = estimate_recipe_resources(recipe)

    color = {"READY": "green", "ADVISORY": "yellow", "HIGH_RESOURCE": "red"}.get(est.feasibility, "cyan")
    table = Table(title=f"UltronForge Validation: {recipe.name} [{color}]{est.feasibility}[/{color}]")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Source", recipe.get_primary_source().input)
    table.add_row("Compression Tier / Arch", f"{recipe.compress.tier} | {recipe.architecture_transform.mode} | MTP: {recipe.architecture_transform.mtp_mode}")
    table.add_row("Output / Active Params", f"{est.effective_output_params_b:.2f}B total ({est.active_params_b:.2f}B active)")
    table.add_row("Streaming Peak RAM", f"{est.streaming_peak_ram_gb:.2f} GB")
    table.add_row("Calibration Peak VRAM", f"{est.calibration_peak_vram_gb:.2f} GB ({recipe.compress.calibration_mode})")
    table.add_row("Recommended Storage Mode", est.recommended_storage_mode)
    table.add_row("Total Output Artifacts", f"{est.total_output_artifacts_gb:.2f} GB across {len(est.artifact_sizes_gb)} artifact(s)")
    if est.artifact_sizes_gb:
        art_str = " | ".join(f"{k}: {v:.2f}GB" for k, v in est.artifact_sizes_gb.items())
        table.add_row("Artifact Matrix", art_str)
    console.print(table)
    for note in est.notes:
        console.print(f"  [dim]•[/dim] {note}")


@app.command()
def colab(
    recipe_path: Path = typer.Argument(..., exists=True, help="Path to ForgeRecipe YAML."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output .ipynb path."),
    mode: str = typer.Option("github", "--mode", "-m", help="Notebook mode: 'github' (private GitHub runner) or 'standalone'."),
) -> None:
    """Compile a ForgeRecipe YAML into a Cloud/Colab GPU notebook (.ipynb)."""
    recipe = ForgeRecipe.from_yaml(recipe_path)
    suffix = "colab_github" if mode == "github" else "colab_standalone"
    out_path = output or Path("notebooks") / f"{recipe.name}_{suffix}.ipynb"
    if mode == "github":
        generate_github_colab_notebook(recipe, out_path)
    else:
        generate_colab_notebook(recipe, out_path)
    console.print(f"[bold green]Cloud Notebook ({mode}) compiled![/bold green] -> [cyan]{out_path}[/cyan]")


@app.command("model-card")
def model_card(
    recipe_path: Path = typer.Argument(..., exists=True, help="Path to ForgeRecipe YAML."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Optional output README.md path."),
) -> None:
    """Generate a Hugging Face Model Card (README.md) from a recipe."""
    recipe = ForgeRecipe.from_yaml(recipe_path)
    card = generate_hf_model_card(recipe)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(card, encoding="utf-8")
        console.print(f"[green]Model Card saved -> {output}[/green]")
    else:
        console.print(card)


@app.command()
def compress(
    recipe_path: Path = typer.Argument(..., exists=True, help="Path to ForgeRecipe YAML."),
    input_dir: Path = typer.Argument(..., exists=True, help="Input local safetensors checkpoint directory."),
    output_dir: Optional[Path] = typer.Option(None, "-o", "--output", help="Output compressed checkpoint directory."),
) -> None:
    """Execute local out-of-core surgical compression on a checkpoint directory."""
    recipe = ForgeRecipe.from_yaml(recipe_path)
    out = output_dir or Path(recipe.runtime.output_dir) / "compressed"
    rep = CompressionEngine(recipe).run(input_dir, out)
    console.print_json(json.dumps(rep.to_dict()))


@app.command()
def merge(
    recipe_path: Path = typer.Argument(..., exists=True, help="Path to Phase 2 Merge ForgeRecipe YAML."),
    output_dir: Optional[Path] = typer.Option(None, "-o", "--output", help="Output checkpoint directory."),
) -> None:
    """Execute Phase 2 out-of-core streaming model merge on local checkpoints."""
    recipe = ForgeRecipe.from_yaml(recipe_path)
    out = output_dir or Path(recipe.runtime.output_dir) / "merged"
    ckpt_map = {m.id: Path(m.id) for m in recipe.models}
    rep = MergeEngine(recipe).run(ckpt_map, out)
    console.print_json(json.dumps(rep.to_dict()))


@app.command()
def demo(
    method: str = typer.Option("della", "--method", "-m", help="Sandbox pipeline mode."),
    output: Path = typer.Option(Path("runs/sandbox_demo"), "-o", "--output", help="Output directory."),
) -> None:
    """Run an end-to-end local verification pipeline (safetensors streaming + rotation + compression + parity eval)."""
    console.print(f"[bold cyan]Running UltronForge Local Verification Pipeline ({method})...[/bold cyan]")
    res = run_local_sandbox_forge(output_root=output, merge_method=method)

    table = Table(title=f"Verification Complete in {res['elapsed_seconds']}s — Parity & Pareto Arena")
    table.add_column("Artifact", style="cyan")
    table.add_column("Size (GB)", justify="right")
    table.add_column("Score /100", justify="right", style="bold green")
    table.add_column("IPG (Score/GB)", justify="right", style="yellow")
    table.add_column("Pareto", justify="center")
    for e in res["eval_report"]["entries"]:
        table.add_row(
            e["model_name"],
            f"{e['disk_gb']:.2f}",
            f"{e['overall_score']:.1f}",
            f"{e['intelligence_per_gb']:.1f}",
            "[bold green]OPTIMAL[/bold green]" if e["is_pareto_optimal"] else "[dim]-[/dim]",
        )
    console.print(table)
    console.print(f"Report saved -> [green]{res['report_path']}[/green]")


@app.command()
def prove(seed: int = typer.Option(42, help="Random seed for reproducible numerical proof.")) -> None:
    """Run live head-to-head scientific proof comparing ULTRON-X HSR-Codec vs INT4, INT2, BitNet 1.58-bit & ASVD."""
    from ultronforge.compress.ultron_x_proof import run_ultron_x_scientific_proof

    res = run_ultron_x_scientific_proof(seed=seed)
    t_dense = Table(title=f"Proof A — Heavy-Tailed Dense Projection ({res['elapsed_seconds']}s)")
    t_dense.add_column("Method", style="cyan")
    t_dense.add_column("BPW", justify="right")
    t_dense.add_column("Ratio", justify="right")
    t_dense.add_column("Out SQNR (dB)", justify="right", style="bold green")
    t_dense.add_column("Out Cosine", justify="right", style="yellow")
    for row in res["dense_benchmark"]:
        t_dense.add_row(row["method"], str(row["effective_bpw"]), f"{row['ratio_vs_bf16']}x", str(row["output_sqnr_db"]), f"{row['output_cosine']:.5f}")
    console.print(t_dense)

    t_moe = Table(title="Proof B — Sparse MoE Block + Top-4 Routing + Logit Parity (Projected to 114 GB Model)")
    t_moe.add_column("Method", style="cyan")
    t_moe.add_column("Expert BPW", justify="right")
    t_moe.add_column("114GB -> Size", justify="right", style="bold magenta")
    t_moe.add_column("Hidden Cos", justify="right")
    t_moe.add_column("Logit KL ↓", justify="right", style="yellow")
    t_moe.add_column("Top-1 Agree ↑", justify="right", style="bold green")
    for row in res["moe_benchmark"]:
        t_moe.add_row(
            row["method"],
            str(row["expert_bpw"]),
            f"{row['projected_114gb_to_gb']} GB ({row['compression_ratio']}x)",
            f"{row['hidden_cosine']:.5f}",
            f"{row['logit_kl_div']:.3f}",
            f"{row['top1_agreement_pct']}%",
        )
    console.print(t_moe)


@app.command()
def bench(
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Optional local ULTRON-X dir, HF Repo ID, or OpenAI HTTP URL to benchmark live. Omit to run the 3-Architecture Frontier Arena.",
    ),
    reference: Optional[str] = typer.Option(
        None,
        "--reference",
        "-r",
        help="Optional full-precision reference model for exact Logit KL-Divergence & Top-1 Agreement.",
    ),
    arena: bool = typer.Option(
        False,
        "--arena",
        help="Run the reproducible 3-Architecture Frontier Stress Arena (Dense, 2D MoE, 3D MoE+PLE).",
    ),
    gguf_arena: bool = typer.Option(
        False,
        "--gguf-arena",
        help="Run the HYPERION-GGUF v3.0 Head-to-Head Arena (AGD + Coupled BRECQ + OBC + DCD + On-Policy JSD vs Stock GGUF).",
    ),
    gguf_next_arena: bool = typer.Option(
        False,
        "--gguf-next-arena",
        help="Run the Fase 5 GGUF-Next Arena (GGML_TYPE_QTIP_2B zero-LUT trellis & GGML_TYPE_DELTAMOE_SVQ breaking single-matrix Shannon!).",
    ),
    anti_lobotomy: bool = typer.Option(
        False,
        "--anti-lobotomy",
        help="Run the 4-Layer Anti-Lobotomy Protocol (Logit KL/JSD + Math/Logic + Strict JSON/Coding + Long-Context Needle).",
    ),
    gguf_file: Optional[Path] = typer.Option(
        None,
        "--gguf-file",
        help="Optional compiled .gguf v3 file for Gate 1 Anti-Lobotomy Logit Fidelity verification.",
    ),
    source_dir: Optional[Path] = typer.Option(
        None,
        "--source-dir",
        help="Optional BF16 source safetensors directory matching --gguf-file.",
    ),
    api_url: Optional[str] = typer.Option(
        None,
        "--api-url",
        help="Optional live OpenAI/Ollama base URL (e.g. http://127.0.0.1:11434/v1) for Gates 2-4.",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducible arena execution."),
    output: Path = typer.Option(Path("runs/bench_arena"), "-o", "--output", help="Output directory for JSON/MD/SVG benchmark artifacts."),
    max_new_tokens: int = typer.Option(96, "--max-new-tokens", help="Max generated tokens per GSM8K/reasoning item in live mode."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Explicit opt-in for custom repo Python code."),
) -> None:
    """Run UltronForge Public Benchmark Arena (ULTRON-X 3-Arch, HYPERION-GGUF v3.0, GGUF-Next Fase 5, Anti-Lobotomy, OR Live Model/API)."""
    from ultronforge.eval.arena import (
        benchmark_live_model,
        run_gguf_next_benchmark,
        run_gguf_v2_benchmark,
        run_three_architecture_arena,
    )

    if gguf_next_arena:
        console.print(f"[bold cyan]Running HYPERION-GGUF Fase 5 (GGUF-Next) Proof Arena (seed={seed})...[/bold cyan]")
        rep_gn = run_gguf_next_benchmark(seed=seed, output_dir=output)
        t1 = Table(title="1. GGML_TYPE_QTIP_2B (Zero-LUT Register Trellis) vs Stock Q2_K & Shannon Limit")
        t1.add_column("Codec", style="cyan")
        t1.add_column("Eff. BPW", justify="right")
        t1.add_column("LUT Bytes", justify="right")
        t1.add_column("Gaussian SQNR (dB)", justify="right", style="bold green")
        for r in rep_gn["single_matrix_qtip_2b"]:
            t1.add_row(r["method"], f"{r['effective_bpw']:.4f}", str(r["lut_bytes"]), f"{r['sqnr_db']:.2f}")
        console.print(t1)

        t2 = Table(title="2. GGML_TYPE_DELTAMOE_SVQ (32E MoE, 0 Experts Pruned -> Breaking Single-Matrix Shannon!)")
        t2.add_column("Method", style="cyan")
        t2.add_column("Eff. BPW", justify="right")
        t2.add_column("Ratio", justify="right", style="magenta")
        t2.add_column("ActOut SQNR", justify="right", style="bold green")
        t2.add_column("vs Shannon", justify="right", style="yellow")
        for r in rep_gn["deltamoe_svq_3d_moe"]:
            t2.add_row(
                r["method"],
                f"{r['effective_bpw']:.3f}",
                f"{r['ratio_vs_bf16']:.2f}x",
                f"{r['act_out_sqnr_db']:.2f} dB",
                f"{r['gain_above_shannon_db']:+.2f} dB",
            )
        console.print(t2)
        console.print(f"[bold green]Complete in {rep_gn['elapsed_seconds']}s[/bold green] -> [cyan]{output / 'gguf_next_arena_report.json'}[/cyan]")
        return

    if anti_lobotomy:
        from ultronforge.eval.anti_lobotomy import build_openai_generate_fn, run_anti_lobotomy_protocol

        gen_fn = build_openai_generate_fn(api_url, model=model or "ultronforge") if api_url else None
        if gen_fn is None and (gguf_file is None or source_dir is None):
            console.print("[red]Provide --api-url <url> and/or both --gguf-file <path> and --source-dir <dir>.[/red]")
            raise typer.Exit(code=1)
        console.print("[bold cyan]Running HYPERION-GGUF 4-Layer Anti-Lobotomy Evaluation Protocol...[/bold cyan]")
        rep_al = run_anti_lobotomy_protocol(
            generate_fn=gen_fn,
            gguf_path=gguf_file,
            source_dir=source_dir,
            output_dir=output,
        )
        tbl_al = Table(title=f"Anti-Lobotomy Verdict: {rep_al['verdict']} (Overall {rep_al['overall_score']}/100)")
        tbl_al.add_column("Gate", style="cyan")
        tbl_al.add_column("Score", justify="right", style="bold")
        tbl_al.add_column("Status", justify="center")
        for gname, gdata in rep_al["gates"].items():
            tbl_al.add_row(
                gname,
                f"{gdata['score']:.2f}",
                "[bold green]PASS[/bold green]" if gdata.get("passed") else "[bold red]FAIL[/bold red]",
            )
        console.print(tbl_al)
        console.print(f"Saved report -> [cyan]{output / 'anti_lobotomy_report.json'}[/cyan]")
        return

    if gguf_arena:
        console.print(f"[bold cyan]Running HYPERION-GGUF v3.0 Head-to-Head Arena (seed={seed})...[/bold cyan]")
        rep = run_gguf_v2_benchmark(seed=seed, output_dir=output)
        rot_r = rep["rotation_report"]
        console.print(
            f"[green]Offline-Fusable Rotation:[/green] Kurtosis {rot_r['mean_kurtosis_before']} -> "
            f"{rot_r['mean_kurtosis_after']} ({rot_r['outlier_kurtosis_reduction']}x smoother) | "
            f"Exact Invariance KL={rep['rotation_invariance_kl']:.7f}"
        )
        tbl = Table(title="HYPERION-GGUF v3.0 vs Stock llama.cpp (100% Native Ollama Binary Blocks, 0% Runtime Overhead)")
        tbl.add_column("Method", style="cyan", no_wrap=True)
        tbl.add_column("Eff. BPW", justify="right")
        tbl.add_column("Ratio", justify="right", style="magenta")
        tbl.add_column("PPL", justify="right")
        tbl.add_column("Logit KL ↓", justify="right", style="yellow")
        tbl.add_column("Top-1 ↑", justify="right", style="bold green")
        tbl.add_column("Gate 1", justify="center")
        for r in rep["results"]:
            tbl.add_row(
                f"[bold]{r['method']}[/bold]" if ("ULTRON-GGUF" in r["method"] or "HYPERION" in r["method"]) else r["method"],
                f"{r['effective_bpw']:.2f}",
                f"{r['ratio_vs_bf16']:.2f}x",
                f"{r['ppl']:.3f}",
                f"{r['kl_div']:.5f}",
                f"{r['top1_agree_pct']:.1f}%",
                str(r.get("anti_lobotomy_tier", "-")),
            )
        console.print(tbl)
        console.print(f"[bold green]Complete in {rep['elapsed_seconds']}s[/bold green] -> [cyan]{output / 'gguf_v2_arena_report.json'}[/cyan]")
        return

    if model and not arena:
        console.print(f"[bold cyan]Benchmarking live target:[/bold cyan] {model}")
        res = benchmark_live_model(
            model,
            reference_target=reference,
            max_new_tokens=max_new_tokens,
            trust_remote_code=trust_remote_code,
            output_dir=output,
        )
        console.print_json(json.dumps(res, indent=2))
        console.print(f"Saved report -> [green]{output / 'live_bench_report.json'}[/green]")
        return

    console.print(f"[bold cyan]Running UltronForge v{__version__} 3-Architecture Benchmark Arena (seed={seed})...[/bold cyan]")
    report = run_three_architecture_arena(seed=seed, output_dir=output)

    arch_titles = {
        "dense_swiglu": "1. Frontier Dense Transformer (SwiGLU)",
        "moe_2d_separated": "2. 2D Separated-Expert MoE (16E top-2)",
        "moe_3d_fused_ple": "3. 3D Fused MoE + PLE N-Gram Hybrid (32E top-4)",
    }
    for key, title in arch_titles.items():
        tbl = Table(title=title)
        tbl.add_column("Method", style="cyan", no_wrap=True)
        tbl.add_column("Eff. BPW", justify="right")
        tbl.add_column("Ratio", justify="right", style="magenta")
        tbl.add_column("PPL", justify="right")
        tbl.add_column("Logit KL ↓", justify="right", style="yellow")
        tbl.add_column("Top-1 ↑", justify="right", style="bold green")
        tbl.add_column("Pareto", justify="center")
        for r in report["architectures"][key]:
            tbl.add_row(
                f"[bold]{r['method']}[/bold]" if r["method"].startswith("ULTRON_X") else r["method"],
                f"{r['effective_bpw']:.2f}",
                f"{r['ratio_vs_bf16']:.2f}x",
                f"{r['ppl']:.2f}",
                f"{r['kl_div']:.5f}",
                f"{r['top1_agree_pct']:.1f}%",
                "[bold green]YES[/bold green]" if r.get("is_pareto") else "[dim]-[/dim]",
            )
        console.print(tbl)

    console.print(
        f"[bold green]Arena Complete in {report['elapsed_seconds']}s![/bold green]\n"
        f"  JSON     -> [cyan]{output / 'arena_report.json'}[/cyan]\n"
        f"  Markdown -> [cyan]{output / 'arena_report.md'}[/cyan]\n"
        f"  SVG Chart-> [cyan]{output / 'arena_pareto.svg'}[/cyan]"
    )


@app.command()
def verify(
    original_dir: Path = typer.Argument(..., exists=True, help="Original full-precision checkpoint directory."),
    compressed_dir: Path = typer.Argument(..., exists=True, help="ULTRON-X compressed checkpoint directory."),
    max_tensors: int = typer.Option(12, "--max-tensors", help="Max tensors audited per codec type (0 = all)."),
) -> None:
    """Audit real numerical & activation-output fidelity between an original and ULTRON-X compressed checkpoint."""
    from ultronforge.compress.ultron_x_verify import verify_ultron_x_checkpoint

    rep = verify_ultron_x_checkpoint(original_dir, compressed_dir, max_tensors_per_codec=max_tensors)
    console.print_json(json.dumps(rep, indent=2))


@app.command()
def serve(
    model: str = typer.Argument(..., help="Local ULTRON-X folder, .gguf file, or Hugging Face Repo ID."),
    host: str = typer.Option("0.0.0.0", help="Server bind host."),
    port: int = typer.Option(8000, help="Server bind port."),
    tunnel: bool = typer.Option(False, "--tunnel", help="Expose an instant public HTTPS URL via Cloudflare Quick Tunnel."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Bearer API key protecting ALL OpenAI & Ollama endpoints."),
    expert_cache_fraction: float = typer.Option(
        1.0,
        "--expert-cache-fraction",
        min=0.05,
        max=1.0,
        help="Fraction of ULTRON-X MoE expert cores kept in GPU VRAM LRU cache (e.g. 0.30 for 200B-600B+ models).",
    ),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Explicit opt-in for custom repo Python code."),
) -> None:
    """Serve any ULTRON-X, GGUF, or Hugging Face model via OpenAI & Ollama-compatible API (+ optional public HTTPS tunnel)."""
    from ultronforge.serve.server import serve_model

    serve_model(
        model,
        host=host,
        port=port,
        tunnel=tunnel,
        api_key=api_key,
        expert_cache_fraction=expert_cache_fraction,
        trust_remote_code=trust_remote_code,
    )


@app.command()
def studio(
    host: str = typer.Option("127.0.0.1", help="Bind host (localhost recommended for IDE file access)."),
    port: int = typer.Option(8765, help="Bind port."),
) -> None:
    """Launch the UltronForge Full Code-Centric IDE Workbench."""
    import uvicorn

    console.print(
        Panel.fit(
            f"[bold cyan]UltronForge IDE Workbench[/bold cyan] running at [bold green]http://{host}:{port}[/bold green]\n"
            "Press Ctrl+C to stop.",
            title="UltronForge",
        )
    )
    uvicorn.run("ultronforge.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
