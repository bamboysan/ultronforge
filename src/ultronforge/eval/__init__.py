"""Automated Eval Arena exports."""

from ultronforge.eval.arena import (
    GSM8K_EVAL_ITEMS,
    WIKITEXT_EVAL_PASSAGES,
    benchmark_live_model,
    extract_numeric_answer,
    render_gguf_arena_markdown,
    render_gguf_arena_pareto_svg,
    run_gguf_v2_benchmark,
    score_gsm8k_outputs,
)
from ultronforge.eval.benchmarks import (
    ULTRON_BENCHMARK_SUITE,
    BenchmarkItem,
    EvalComparisonReport,
    ModelEvalEntry,
    evaluate_checkpoint_structural_health,
    score_benchmark_outputs,
    score_response,
)
from ultronforge.eval.compare import compare_eval_reports, render_comparison_markdown
from ultronforge.eval.frontier_suite import (
    ResolvedEvalParams,
    detect_repetition_loop,
    resolve_model_eval_params,
)
from ultronforge.eval.hf_evaluator import resolve_vram_aware_ctx_and_concurrency

__all__ = [
    "BenchmarkItem",
    "EvalComparisonReport",
    "GSM8K_EVAL_ITEMS",
    "ModelEvalEntry",
    "ResolvedEvalParams",
    "ULTRON_BENCHMARK_SUITE",
    "WIKITEXT_EVAL_PASSAGES",
    "benchmark_live_model",
    "compare_eval_reports",
    "detect_repetition_loop",
    "evaluate_checkpoint_structural_health",
    "extract_numeric_answer",
    "render_comparison_markdown",
    "render_gguf_arena_markdown",
    "render_gguf_arena_pareto_svg",
    "resolve_model_eval_params",
    "resolve_vram_aware_ctx_and_concurrency",
    "run_gguf_v2_benchmark",
    "score_benchmark_outputs",
    "score_gsm8k_outputs",
    "score_response",
]
