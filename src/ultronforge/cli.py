"""UltronForge CLI: inspect, validate, compile cloud notebooks, model-card, bench, eval-hf, verify, serve, and Studio UI."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ultronforge import __version__
from ultronforge.arch.introspector import inspect_model_architecture
from ultronforge.colab.generator import generate_colab_notebook, generate_github_colab_notebook
from ultronforge.config import ForgeRecipe
from ultronforge.core.backend import get_runtime_capabilities
from ultronforge.core.estimator import estimate_recipe_resources
from ultronforge.hub.publisher import generate_hf_model_card

app = typer.Typer(
    name="ultronforge",
    help="UltronForge — GGUF & FP8 LLM quantization pipeline, 9-suite benchmark runner, and HF publisher.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def info() -> None:
    """Display local runtime capabilities, llama.cpp toolchain status, and UltronForge version."""
    caps = get_runtime_capabilities()
    has_q = bool(shutil.which("llama-quantize"))
    has_srv = bool(shutil.which("llama-server"))
    has_im = bool(shutil.which("llama-imatrix"))
    console.print(
        Panel.fit(
            f"[bold cyan]UltronForge v{__version__}[/bold cyan] (HYPERION-GGUF Engine)\n"
            f"Runtime Device: [green]{caps['device_name']}[/green]\n"
            f"PyTorch: {caps['has_torch']} | CUDA: {caps['has_cuda']} | BF16: {caps['bf16_supported']}\n"
            f"llama.cpp PATH: quantize={has_q} | imatrix={has_im} | server={has_srv}",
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
    mode: str = typer.Option("github", "--mode", "-m", help="Notebook mode: 'github' (GitHub runner) or 'standalone'."),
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
def bench(
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Optional local HF dir, Repo ID, or OpenAI HTTP URL to benchmark live. Omit to run the HYPERION-GGUF Arena.",
    ),
    reference: Optional[str] = typer.Option(
        None,
        "--reference",
        "-r",
        help="Optional full-precision reference model for exact Logit KL-Divergence & Top-1 Agreement.",
    ),
    gguf_arena: bool = typer.Option(
        False,
        "--gguf-arena",
        help="Run the HYPERION-GGUF Head-to-Head Arena (AGD + Coupled BRECQ/OBC/DCD + On-Policy JSD vs Stock GGUF).",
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
    """Run UltronForge Benchmark Arena (HYPERION-GGUF Head-to-Head, Anti-Lobotomy Protocol, OR Live Model/API)."""
    from ultronforge.eval.arena import benchmark_live_model, run_gguf_v2_benchmark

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

    if model and not gguf_arena:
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

    console.print(f"[bold cyan]Running synthetic 3-layer HYPERION-GGUF unit benchmark (seed={seed})...[/bold cyan]")
    rep = run_gguf_v2_benchmark(seed=seed, output_dir=output)
    rot_r = rep["rotation_report"]
    console.print(
        f"[green]Offline Rotation:[/green] Kurtosis {rot_r['mean_kurtosis_before']} -> "
        f"{rot_r['mean_kurtosis_after']} ({rot_r['outlier_kurtosis_reduction']}x) | "
        f"Invariance KL={rep['rotation_invariance_kl']:.7f}"
    )
    tbl = Table(title="Synthetic 3-Layer Micro-Benchmark: HYPERION-GGUF vs Greedy ggml (d=256)")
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
    console.print(
        f"[bold green]Complete in {rep['elapsed_seconds']}s![/bold green]\n"
        f"  JSON     -> [cyan]{output / 'gguf_v2_arena_report.json'}[/cyan]\n"
        f"  Markdown -> [cyan]{output / 'gguf_v2_arena_report.md'}[/cyan]\n"
        f"  SVG Chart-> [cyan]{output / 'gguf_v2_arena_pareto.svg'}[/cyan]"
    )


@app.command("eval-hf")
def eval_hf(
    model_repo: str = typer.Argument(..., help="Hugging Face Repo URL/ID or local GGUF / safetensors path."),
    profile: str = typer.Option("standard", "--profile", "-p", help="Benchmark profile: 'quick' (~3m), 'standard' (~20m), or 'full' (leaderboard)."),
    suites: Optional[str] = typer.Option(None, "--suites", help="Comma-separated suite subset (default: all 9 suites)."),
    api_url: Optional[str] = typer.Option(None, "--api-url", help="Optional existing OpenAI API base URL (skips local server launch)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Bearer API key for --api-url."),
    api_model: Optional[str] = typer.Option(None, "--api-model", help="Optional explicit model ID/tag to send to --api-url (e.g. Ollama tag)."),
    publish_to_hf: bool = typer.Option(False, "--publish-to-hf", help="Auto-upload benchmarks/ & update HF Repo README.md with official model-index YAML."),
    eval_mode: str = typer.Option("full", "--eval-mode", help="Evaluation mode: 'full' (DEFAULT: uncapped native capability) or 'legacy_capped'."),
    thinking: str = typer.Option("auto", "--thinking", help="Reasoning/thinking toggle: 'auto' (model-native), 'on', or 'off'."),
    sampling: str = typer.Option("native", "--sampling", help="Sampling policy: 'native' (generation_config.json / official defaults) or 'deterministic' (temp=0.0)."),
    max_tokens: str = typer.Option("unlimited", "--max-tokens", help="Output token budget: 'unlimited' (DEFAULT in full mode) or explicit positive integer."),
    reasoning_budget: str = typer.Option("unlimited", "--reasoning-budget", help="Reasoning token budget: 'unlimited' (DEFAULT: no 65% throttle) or explicit integer."),
    concurrency: Optional[int] = typer.Option(None, "--concurrency", "-c", min=1, max=32, help="Concurrent request slots (default: VRAM-aware auto, scales down to preserve full per-slot ctx)."),
    ctx_size: str = typer.Option("auto", "--ctx-size", help="Per-slot context window: 'auto' (VRAM-aware >=32K), 'native' (full model max_position_embeddings), or explicit integer."),
    kv_cache: str = typer.Option("q8_0", "--kv-cache", help="KV cache precision for llama-server: 'q8_0' (default with flash-attn), 'f16', or 'q4_0'."),
    longctx_depths: Optional[str] = typer.Option(None, "--longctx-depths", help="Optional comma-separated LongCtx probe token depths (e.g. '4096,16384,32768', capped to per-slot ctx)."),
    resume_dir: Optional[Path] = typer.Option(None, "--resume-dir", "-o", help="Crash-safe resume directory storing eval_details.jsonl & artifacts."),
    backend: str = typer.Option("native", "--backend", help="Evaluation backend: 'native' (UltronForge 9-suite) or 'lm-eval'."),
    no_ppl: bool = typer.Option(False, "--no-ppl", help="Skip WikiText-2 llama-perplexity check."),
    gguf_pattern: Optional[str] = typer.Option(None, "--gguf-pattern", help="Optional filename/glob filter for multi-GGUF HF repos (e.g. 'UD-Q3_K_XL')."),
    offline_fixtures: bool = typer.Option(False, "--offline-fixtures", help="Use deterministic built-in smoke fixtures (zero dataset download)."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Explicit opt-in for custom repo Python code."),
) -> None:
    """Benchmark any HF Repo or OpenAI API (GGUF / Safetensors) across 9 suites at full native capability."""
    from ultronforge.eval.hf_evaluator import evaluate_hf_repo

    suite_list = [s.strip() for s in suites.split(",") if s.strip()] if suites else None
    depth_list = [int(x.strip()) for x in longctx_depths.split(",") if x.strip().isdigit()] if longctx_depths else None
    ctx_arg: str | int = int(ctx_size) if str(ctx_size).strip().isdigit() else str(ctx_size).strip().lower()
    mt_arg: str | int = int(max_tokens) if str(max_tokens).strip().isdigit() else str(max_tokens).strip().lower()
    rb_arg: str | int = int(reasoning_budget) if str(reasoning_budget).strip().isdigit() else str(reasoning_budget).strip().lower()

    console.print(
        f"[bold cyan]UltronForge v{__version__} 9-Suite Evaluation -> {model_repo} "
        f"(profile={profile}, eval_mode={eval_mode}, thinking={thinking}, sampling={sampling}, ctx={ctx_arg})[/bold cyan]"
    )
    rep = evaluate_hf_repo(
        model_repo,
        profile=profile,
        suites=suite_list,
        api_url=api_url,
        api_key=api_key,
        api_model=api_model,
        publish_to_hf=publish_to_hf,
        resume_dir=resume_dir,
        concurrency=concurrency,
        ctx_size=ctx_arg,
        kv_cache=kv_cache,
        eval_mode=eval_mode,
        thinking=thinking,
        sampling=sampling,
        max_tokens=mt_arg,
        reasoning_budget=rb_arg,
        longctx_depths=depth_list,
        measure_ppl=not no_ppl,
        backend=backend,
        trust_remote_code=trust_remote_code,
        offline_fixtures=offline_fixtures,
        gguf_pattern=gguf_pattern,
    )

    if "suites" in rep:
        tbl = Table(title=f"9-Suite Benchmark Summary — {rep['model_id']} (Mean: {rep['overall_score']}/100, profile={rep.get('profile', profile)})")
        tbl.add_column("Benchmark", style="cyan")
        tbl.add_column("Metric")
        tbl.add_column("Score (±SE)", justify="right", style="bold green")
        tbl.add_column("Samples", justify="right")
        tbl.add_column("Decode tok/s", justify="right", style="yellow")
        for s in rep["suites"].values():
            tbl.add_row(
                s["display_name"],
                s["metric_name"],
                f"{s['score']:.2f}% ± {s['stderr']:.2f}%",
                str(s["total"]),
                f"{s['mean_decode_tok_s']:.1f}",
            )
        console.print(tbl)
        tel = rep.get("telemetry") or {}
        console.print(
            f"[bold]Telemetry:[/bold] Decode {tel.get('decode_tok_s_mean', 0):.1f} tok/s (P50 {tel.get('decode_tok_s_p50', 0):.1f}) | "
            f"Prefill {tel.get('prefill_tok_s_mean', 0):.0f} tok/s | TTFT {tel.get('ttft_ms_p50', 0):.0f} ms "
            f"(Answer {tel.get('ttft_answer_ms_p50', 0):.0f} ms) | VRAM {tel.get('vram_used_gb', 0):.2f} GB | "
            f"Size {tel.get('artifact_size_gb', 0):.2f} GB | PPL {tel.get('wikitext2_ppl', 'N/A')} | "
            f"Trunc {tel.get('truncation_count', 0)} ({tel.get('truncation_rate_pct', 0):.1f}%) | Loops {tel.get('loop_detected_count', 0)}"
        )
        if rep.get("hf_publish"):
            console.print(f"[bold green]Published to Hugging Face ->[/bold green] {rep['hf_publish']['repo_url']}")


@app.command()
def compare(
    baseline_json: Path = typer.Argument(..., exists=True, help="Baseline eval_summary.json produced by `ultronforge eval-hf`."),
    candidate_json: Path = typer.Argument(..., exists=True, help="Candidate eval_summary.json produced by `ultronforge eval-hf`."),
    baseline_label: Optional[str] = typer.Option(None, "--baseline-label", "-a", help="Optional display label for baseline."),
    candidate_label: Optional[str] = typer.Option(None, "--candidate-label", "-b", help="Optional display label for candidate."),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Optional path to save Markdown comparison table."),
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON comparison object instead of Rich table."),
) -> None:
    """Compare two `eval-hf` summary JSON reports side-by-side (accuracy, weighted items, tok/s, TTFT, VRAM, PPL)."""
    from ultronforge.eval.compare import compare_eval_reports, render_comparison_markdown

    comp = compare_eval_reports(
        baseline_json,
        candidate_json,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )
    if output is not None:
        md = render_comparison_markdown(comp)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")

    if as_json:
        console.print_json(json.dumps(comp, indent=2))
        return

    tbl = Table(title=f"Head-to-Head Comparison: {comp['candidate_label']} vs {comp['baseline_label']}")
    tbl.add_column("Benchmark / Metric", style="cyan")
    tbl.add_column(comp["baseline_label"], justify="right")
    tbl.add_column(comp["candidate_label"], justify="right")
    tbl.add_column("Delta", justify="right", style="bold")

    for row in comp["suites"]:
        a_s = f"{row['baseline_score']:.2f}% ({row['baseline_correct']}/{row['baseline_total']})" if row["baseline_score"] is not None else "N/A"
        b_s = f"{row['candidate_score']:.2f}% ({row['candidate_correct']}/{row['candidate_total']})" if row["candidate_score"] is not None else "N/A"
        if row["delta_pts"] is not None:
            color = "green" if row["delta_pts"] > 0 else ("red" if row["delta_pts"] < 0 else "dim")
            sign = "+" if row["delta_pts"] > 0 else ""
            d_s = f"[{color}]{sign}{row['delta_pts']:.2f}%[/{color}]"
        else:
            d_s = "-"
        tbl.add_row(row["display_name"], a_s, b_s, d_s)

    s = comp["summary"]
    um = s["unweighted_mean"]
    if um["baseline"] is not None and um["candidate"] is not None:
        sign = "+" if (um["delta_pts"] or 0) > 0 else ""
        tbl.add_row("[bold]Unweighted Mean[/bold]", f"{um['baseline']:.2f}", f"{um['candidate']:.2f}", f"{sign}{um['delta_pts']:.2f} pts")

    wa = s["weighted_accuracy"]
    if wa["baseline_pct"] is not None and wa["candidate_pct"] is not None:
        sign_i = "+" if (wa["delta_items"] or 0) > 0 else ""
        tbl.add_row(
            "[bold]Weighted Total[/bold]",
            f"{wa['baseline_correct']}/{wa['baseline_total']} ({wa['baseline_pct']:.2f}%)",
            f"{wa['candidate_correct']}/{wa['candidate_total']} ({wa['candidate_pct']:.2f}%)",
            f"{sign_i}{wa['delta_items']} items",
        )

    dec = s["decode_tok_s_mean"]
    if dec["baseline"] is not None and dec["candidate"] is not None:
        sign = "+" if (dec["delta_pct"] or 0) > 0 else ""
        tbl.add_row("Decode Speed (Mean)", f"{dec['baseline']:.2f} tok/s", f"{dec['candidate']:.2f} tok/s", f"{sign}{dec['delta_pct']:.2f}%")

    ppl = s["wikitext2_ppl"]
    if ppl["baseline"] is not None or ppl["candidate"] is not None:
        pa = f"{ppl['baseline']:.3f}" if ppl["baseline"] is not None else "N/A"
        pb = f"{ppl['candidate']:.3f}" if ppl["candidate"] is not None else "N/A"
        pd = f"{'+' if (ppl['delta'] or 0) > 0 else ''}{ppl['delta']:.3f}" if ppl["delta"] is not None else "-"
        tbl.add_row("WikiText-2 PPL ↓", pa, pb, pd)

    console.print(tbl)
    if output is not None:
        console.print(f"[green]Markdown comparison saved -> {output}[/green]")


@app.command()
def presets(
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON catalog of UltronForge Dynamic GGUF presets."),
) -> None:
    """List named UltronForge Dynamic GGUF presets (`UF-*`) with auto-scaled BPW, role protection & size projections."""
    from ultronforge.compress.gguf_knapsack import UF_DYNAMIC_PRESETS

    if as_json:
        console.print_json(json.dumps({k: v.to_dict() for k, v in UF_DYNAMIC_PRESETS.items()}, indent=2))
        return

    tbl = Table(title=f"UltronForge Dynamic GGUF Presets (`UF-*`) — v{__version__} (Standard GGUF v3)")
    tbl.add_column("Preset ID", style="bold cyan", no_wrap=True)
    tbl.add_column("BPW", justify="right", style="green", no_wrap=True)
    tbl.add_column("~8B / 32B / 70B", justify="right", no_wrap=True)
    tbl.add_column("Protection Floors (Micro / Out / AttnVO / FFN)")

    for pid, p in UF_DYNAMIC_PRESETS.items():
        rm = p.role_min_quants
        sz_8 = (8.0 * p.target_bpw) / 8.0 + 0.12
        sz_32 = (32.0 * p.target_bpw) / 8.0 + 0.12
        sz_70 = (70.0 * p.target_bpw) / 8.0 + 0.12
        roles_str = (
            f"{rm.get('micro_critical','Q8_0')} / "
            f"{rm.get('lm_head','Q6_K')} / "
            f"{rm.get('attn_vo','Q4_K')} / "
            f"{rm.get('ffn_gate_up', p.base_quant)}"
        )
        tbl.add_row(
            pid,
            f"{p.target_bpw:.2f}",
            f"{sz_8:.1f} / {sz_32:.1f} / {sz_70:.1f} GB",
            roles_str,
        )
    console.print(tbl)
    console.print(
        "[dim]Usage: python -m ultronforge.runner --input <HF_REPO> --format UF-Q4_K_XL --push-to-hub <USER/REPO> "
        "(no manual --target-size-gb required; scales automatically to any model size).[/dim]"
    )


@app.command()
def verify(
    gguf_path: Path = typer.Argument(..., exists=True, help="Path to a .gguf artifact to audit."),
) -> None:
    """Verify GGUF binary header integrity, tensor bounds, and per-type quantization histogram."""
    import math
    import struct
    from ultronforge.compress.gguf_obc import GGML_ID_TO_NAME, inspect_gguf_tensors
    from ultronforge.core.storage import verify_gguf_file

    if not verify_gguf_file(gguf_path, min_bytes=64):
        console.print(f"[bold red]GGUF Verification FAILED:[/bold red] Invalid GGUF magic or truncated file: {gguf_path}")
        raise typer.Exit(code=1)

    with gguf_path.open("rb") as fh:
        fh.seek(4)
        gguf_ver = struct.unpack("<I", fh.read(4))[0]
    data_start, entries = inspect_gguf_tensors(gguf_path)
    file_sz = gguf_path.stat().st_size
    hist: Counter[str] = Counter()
    total_elems = 0
    for ent in entries.values():
        qname = GGML_ID_TO_NAME.get(ent.ggml_type, f"TYPE_{ent.ggml_type}")
        hist[qname] += 1
        total_elems += int(math.prod(ent.dims)) if ent.dims else 0

    report = {
        "file": str(gguf_path),
        "valid": True,
        "gguf_version": int(gguf_ver),
        "data_offset_bytes": int(data_start),
        "size_gb": round(file_sz / (1024.0**3), 3),
        "tensor_count": len(entries),
        "total_elements": total_elems,
        "avg_bpw": round((file_sz * 8.0) / max(total_elems, 1), 3),
        "quant_histogram": dict(hist.most_common()),
    }
    console.print_json(json.dumps(report, indent=2))


@app.command("pack-culp")
def pack_culp(
    source: Path = typer.Argument(..., exists=True, help="Path to a .safetensors file or checkpoint directory."),
    output: Path = typer.Option(..., "--output", "-o", help="Destination .culp2 archive path."),
    base_quant: str = typer.Option("Q4_K", "--base-quant", help="In-VRAM GGML draft base format (Q4_K, IQ4_NL, IQ4_XS, Q8_0)."),
    max_tensors: Optional[int] = typer.Option(None, "--max-tensors", min=1, help="Optional cap on number of 2D tensors to pack."),
    apply_agd: bool = typer.Option(False, "--apply-agd", help="Apply 64-block Hadamard AGD rotation before packing."),
    verify_roundtrip: bool = typer.Option(False, "--verify", help="Verify 0-bit-error CPU round-trip for every tensor."),
) -> None:
    """Pack bit-exact BF16 conditional residuals (.culp v2.2, 32 KB SRAM LUT) from safetensors weights."""
    from ultronforge.lossless.culp2 import pack_safetensors_to_culp2

    rep = pack_safetensors_to_culp2(
        source,
        output,
        base_quant=base_quant,
        max_tensors=max_tensors,
        apply_agd=apply_agd,
        verify_roundtrip=verify_roundtrip,
    )
    console.print_json(json.dumps(rep, indent=2))


@app.command("verify-culp")
def verify_culp(
    archive: Path = typer.Argument(..., exists=True, help="Path to a .culp2 archive to audit."),
    source: Optional[Path] = typer.Option(None, "--source", exists=True, help="Optional source .safetensors path for full 0-bit-error check."),
) -> None:
    """Verify .culp2 archive header integrity, 32 KB LUT bounds, and optional bit-exact BF16 equality."""
    from ultronforge.lossless.culp2 import verify_culp2_archive

    rep = verify_culp2_archive(archive, source_path=source)
    console.print_json(json.dumps(rep, indent=2))
    if rep.get("bit_exact_checked") and rep.get("bit_errors", 0) != 0:
        raise typer.Exit(code=1)


@app.command("bench-lossless")
def bench_lossless(
    num_weights: int = typer.Option(131072, "--num-weights", min=4096, help="Number of BF16 weights to benchmark."),
    base_quant: str = typer.Option("Q4_K", "--base-quant", help="GGML base format (Q4_K, IQ4_NL, IQ4_XS, Q8_0)."),
    repeats: int = typer.Option(30, "--repeats", min=1, help="CUDA event timing repetitions (when GPU is available)."),
    as_json: bool = typer.Option(False, "--json", help="Emit raw JSON telemetry."),
) -> None:
    """Run a self-contained .culp v2.2 bit-exactness, Shared-LUT KL, and live CUDA decode benchmark."""
    from ultronforge.lossless.cuda_kernel import benchmark_culp2_cuda_silicon

    rep = benchmark_culp2_cuda_silicon(num_weights=num_weights, base_quant=base_quant, repeats=repeats)
    if as_json:
        typer.echo(json.dumps(rep, indent=2))
    else:
        console.print_json(json.dumps(rep, indent=2))
    if not rep.get("bit_exact", False):
        raise typer.Exit(code=1)


@app.command()
def serve(
    model: str = typer.Argument(..., help="Local .gguf file, safetensors directory, or Hugging Face Repo ID."),
    host: str = typer.Option("0.0.0.0", help="Server bind host."),
    port: int = typer.Option(8000, help="Server bind port."),
    tunnel: bool = typer.Option(False, "--tunnel", help="Expose an instant public HTTPS URL via Cloudflare Quick Tunnel."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Bearer API key protecting ALL OpenAI & Ollama endpoints."),
    ctx_size: int = typer.Option(8192, "--ctx-size", min=512, help="Per-slot context window for GGUF llama-server."),
    parallel: int = typer.Option(4, "--parallel", min=1, max=32, help="Concurrent request slots for GGUF llama-server."),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Explicit opt-in for custom repo Python code."),
) -> None:
    """Serve any GGUF or Hugging Face model via OpenAI & Ollama-compatible API (+ optional public HTTPS tunnel)."""
    from ultronforge.serve.server import serve_model

    serve_model(
        model,
        host=host,
        port=port,
        tunnel=tunnel,
        api_key=api_key,
        ctx_size=ctx_size,
        parallel=parallel,
        trust_remote_code=trust_remote_code,
    )


@app.command()
def studio(
    host: str = typer.Option("127.0.0.1", help="Bind host (localhost recommended for IDE file access)."),
    port: int = typer.Option(8765, help="Bind port."),
) -> None:
    """Launch the UltronForge Studio Workbench."""
    import uvicorn

    console.print(
        Panel.fit(
            f"[bold cyan]UltronForge Studio v{__version__}[/bold cyan] running at [bold green]http://{host}:{port}[/bold green]\n"
            "Press Ctrl+C to stop.",
            title="UltronForge",
        )
    )
    uvicorn.run("ultronforge.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
