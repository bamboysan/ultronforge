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

__all__ = [
    "BenchmarkItem",
    "EvalComparisonReport",
    "GSM8K_EVAL_ITEMS",
    "ModelEvalEntry",
    "ULTRON_BENCHMARK_SUITE",
    "WIKITEXT_EVAL_PASSAGES",
    "benchmark_live_model",
    "compare_eval_reports",
    "evaluate_checkpoint_structural_health",
    "extract_numeric_answer",
    "render_comparison_markdown",
    "render_gguf_arena_markdown",
    "render_gguf_arena_pareto_svg",
    "run_gguf_v2_benchmark",
    "score_benchmark_outputs",
    "score_gsm8k_outputs",
    "score_response",
]
