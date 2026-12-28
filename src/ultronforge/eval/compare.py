"""Head-to-Head Benchmark Comparator for UltronForge `eval_summary.json` reports.

Computes exact per-suite accuracy deltas, weighted item totals across shared suites,
unweighted mean deltas, throughput/TTFT/VRAM/size ratios, and WikiText-2 perplexity
differences without extrapolating or hiding regressions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


def _load_report(report_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(report_or_path, dict):
        return report_or_path
    p = Path(report_or_path)
    return json.loads(p.read_text(encoding="utf-8"))


def _pct_delta(new_val: Optional[float], base_val: Optional[float]) -> Optional[float]:
    if new_val is None or base_val is None or base_val == 0:
        return None
    return round(((new_val - base_val) / base_val) * 100.0, 2)


def _num(d: dict[str, Any], key: str) -> Optional[float]:
    val = d.get(key)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def compare_eval_reports(
    baseline: dict[str, Any] | str | Path,
    candidate: dict[str, Any] | str | Path,
    *,
    baseline_label: Optional[str] = None,
    candidate_label: Optional[str] = None,
) -> dict[str, Any]:
    """Compare two UltronForge `eval_summary.json` reports (delta = candidate - baseline)."""
    rep_a = _load_report(baseline)
    rep_b = _load_report(candidate)

    label_a = baseline_label or str(rep_a.get("model_id") or "Baseline")
    label_b = candidate_label or str(rep_b.get("model_id") or "Candidate")

    suites_a: dict[str, Any] = rep_a.get("suites") or {}
    suites_b: dict[str, Any] = rep_b.get("suites") or {}

    ordered_keys: list[str] = list(suites_a.keys())
    for k in suites_b.keys():
        if k not in ordered_keys:
            ordered_keys.append(k)

    suite_rows: list[dict[str, Any]] = []
    shared_correct_a = 0
    shared_correct_b = 0
    shared_total_a = 0
    shared_total_b = 0
    shared_scores_a: list[float] = []
    shared_scores_b: list[float] = []

    for sk in ordered_keys:
        sa = suites_a.get(sk)
        sb = suites_b.get(sk)
        display_name = str((sb or sa or {}).get("display_name") or sk)

        score_a = _num(sa, "score") if isinstance(sa, dict) else None
        score_b = _num(sb, "score") if isinstance(sb, dict) else None
        stderr_a = _num(sa, "stderr") if isinstance(sa, dict) else None
        stderr_b = _num(sb, "stderr") if isinstance(sb, dict) else None
        tot_a = int(sa.get("total", 0)) if isinstance(sa, dict) else None
        tot_b = int(sb.get("total", 0)) if isinstance(sb, dict) else None

        corr_a: Optional[int] = None
        if isinstance(sa, dict):
            if "correct" in sa and sa["correct"] is not None:
                corr_a = int(sa["correct"])
            elif score_a is not None and tot_a is not None:
                corr_a = int(round((score_a / 100.0) * tot_a))

        corr_b: Optional[int] = None
        if isinstance(sb, dict):
            if "correct" in sb and sb["correct"] is not None:
                corr_b = int(sb["correct"])
            elif score_b is not None and tot_b is not None:
                corr_b = int(round((score_b / 100.0) * tot_b))

        delta_pts = round(score_b - score_a, 2) if (score_a is not None and score_b is not None) else None
        delta_items = (corr_b - corr_a) if (corr_a is not None and corr_b is not None) else None

        if score_a is not None and score_b is not None:
            shared_scores_a.append(score_a)
            shared_scores_b.append(score_b)
            if corr_a is not None and corr_b is not None and tot_a and tot_b:
                shared_correct_a += corr_a
                shared_correct_b += corr_b
                shared_total_a += tot_a
                shared_total_b += tot_b

        suite_rows.append(
            {
                "suite_key": sk,
                "display_name": display_name,
                "baseline_score": score_a,
                "baseline_stderr": stderr_a,
                "baseline_correct": corr_a,
                "baseline_total": tot_a,
                "candidate_score": score_b,
                "candidate_stderr": stderr_b,
                "candidate_correct": corr_b,
                "candidate_total": tot_b,
                "delta_pts": delta_pts,
                "delta_items": delta_items,
            }
        )

    mean_a = round(sum(shared_scores_a) / len(shared_scores_a), 2) if shared_scores_a else _num(rep_a, "overall_score")
    mean_b = round(sum(shared_scores_b) / len(shared_scores_b), 2) if shared_scores_b else _num(rep_b, "overall_score")
    mean_delta = round(mean_b - mean_a, 2) if (mean_a is not None and mean_b is not None) else None

    weighted_a = round((shared_correct_a / shared_total_a) * 100.0, 2) if shared_total_a > 0 else None
    weighted_b = round((shared_correct_b / shared_total_b) * 100.0, 2) if shared_total_b > 0 else None
    weighted_delta = round(weighted_b - weighted_a, 2) if (weighted_a is not None and weighted_b is not None) else None
    weighted_items_delta = (shared_correct_b - shared_correct_a) if (shared_total_a > 0 and shared_total_b > 0) else None

    tel_a: dict[str, Any] = rep_a.get("telemetry") or {}
    tel_b: dict[str, Any] = rep_b.get("telemetry") or {}

    dec_a = _num(tel_a, "decode_tok_s_mean")
    dec_b = _num(tel_b, "decode_tok_s_mean")
    dec_p50_a = _num(tel_a, "decode_tok_s_p50")
    dec_p50_b = _num(tel_b, "decode_tok_s_p50")
    pre_a = _num(tel_a, "prefill_tok_s_mean")
    pre_b = _num(tel_b, "prefill_tok_s_mean")
    ttft_a = _num(tel_a, "ttft_ms_p50")
    ttft_b = _num(tel_b, "ttft_ms_p50")
    vram_a = _num(tel_a, "vram_used_gb")
    vram_b = _num(tel_b, "vram_used_gb")
    size_a = _num(tel_a, "artifact_size_gb")
    size_b = _num(tel_b, "artifact_size_gb")
    ppl_a = _num(tel_a, "wikitext2_ppl")
    ppl_b = _num(tel_b, "wikitext2_ppl")
    trunc_a = _num(tel_a, "truncation_rate_pct")
    trunc_b = _num(tel_b, "truncation_rate_pct")
    ttft_ans_a = _num(tel_a, "ttft_answer_ms_p50")
    ttft_ans_b = _num(tel_b, "ttft_answer_ms_p50")

    return {
        "baseline_label": label_a,
        "candidate_label": label_b,
        "baseline_profile": rep_a.get("profile"),
        "candidate_profile": rep_b.get("profile"),
        "shared_suite_count": len(shared_scores_a),
        "suites": suite_rows,
        "summary": {
            "unweighted_mean": {"baseline": mean_a, "candidate": mean_b, "delta_pts": mean_delta},
            "weighted_accuracy": {
                "baseline_pct": weighted_a,
                "candidate_pct": weighted_b,
                "baseline_correct": shared_correct_a,
                "baseline_total": shared_total_a,
                "candidate_correct": shared_correct_b,
                "candidate_total": shared_total_b,
                "delta_pct": weighted_delta,
                "delta_items": weighted_items_delta,
            },
            "decode_tok_s_mean": {"baseline": dec_a, "candidate": dec_b, "delta_pct": _pct_delta(dec_b, dec_a)},
            "decode_tok_s_p50": {"baseline": dec_p50_a, "candidate": dec_p50_b, "delta_pct": _pct_delta(dec_p50_b, dec_p50_a)},
            "prefill_tok_s_mean": {"baseline": pre_a, "candidate": pre_b, "delta_pct": _pct_delta(pre_b, pre_a)},
            "ttft_ms_p50": {
                "baseline": ttft_a,
                "candidate": ttft_b,
                "delta_ms": round(ttft_b - ttft_a, 1) if (ttft_a is not None and ttft_b is not None) else None,
            },
            "vram_used_gb": {
                "baseline": vram_a,
                "candidate": vram_b,
                "delta_gb": round(vram_b - vram_a, 2) if (vram_a is not None and vram_b is not None) else None,
            },
            "artifact_size_gb": {
                "baseline": size_a,
                "candidate": size_b,
                "delta_gb": round(size_b - size_a, 2) if (size_a is not None and size_b is not None) else None,
            },
            "wikitext2_ppl": {
                "baseline": ppl_a,
                "candidate": ppl_b,
                "delta": round(ppl_b - ppl_a, 4) if (ppl_a is not None and ppl_b is not None) else None,
            },
            "truncation_rate_pct": {
                "baseline": trunc_a,
                "candidate": trunc_b,
                "delta_pct": round(trunc_b - trunc_a, 2) if (trunc_a is not None and trunc_b is not None) else None,
            },
            "ttft_answer_ms_p50": {
                "baseline": ttft_ans_a,
                "candidate": ttft_ans_b,
                "delta_ms": round(ttft_ans_b - ttft_ans_a, 1) if (ttft_ans_a is not None and ttft_ans_b is not None) else None,
            },
        },
    }


def render_comparison_markdown(comp: dict[str, Any]) -> str:
    """Render an objective GitHub-Flavored Markdown table from `compare_eval_reports(...)`."""
    la = comp["baseline_label"]
    lb = comp["candidate_label"]
    lines = [
        f"### Head-to-Head Benchmark Comparison: `{lb}` vs `{la}`",
        "",
        f"| Benchmark / Metric | {la} | {lb} | Delta (`{lb}` - `{la}`) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for row in comp["suites"]:
        a_s = (
            f"{row['baseline_score']:.2f}% ({row['baseline_correct']}/{row['baseline_total']})"
            if row["baseline_score"] is not None
            else "N/A"
        )
        b_s = (
            f"{row['candidate_score']:.2f}% ({row['candidate_correct']}/{row['candidate_total']})"
            if row["candidate_score"] is not None
            else "N/A"
        )
        if row["delta_pts"] is not None:
            sign = "+" if row["delta_pts"] > 0 else ""
            item_part = (
                f" ({'+' if row['delta_items'] > 0 else ''}{row['delta_items']})"
                if row["delta_items"] is not None
                else ""
            )
            d_s = f"{sign}{row['delta_pts']:.2f}%{item_part}"
        else:
            d_s = "—"
        lines.append(f"| {row['display_name']} | {a_s} | {b_s} | {d_s} |")

    s = comp["summary"]
    um = s["unweighted_mean"]
    if um["baseline"] is not None and um["candidate"] is not None:
        sign = "+" if (um["delta_pts"] or 0) > 0 else ""
        lines.append(
            f"| **Unweighted Mean** | **{um['baseline']:.2f} / 100** | **{um['candidate']:.2f} / 100** | "
            f"**{sign}{um['delta_pts']:.2f} pts** |"
        )

    wa = s["weighted_accuracy"]
    if wa["baseline_pct"] is not None and wa["candidate_pct"] is not None:
        sign_p = "+" if (wa["delta_pct"] or 0) > 0 else ""
        sign_i = "+" if (wa["delta_items"] or 0) > 0 else ""
        lines.append(
            f"| **Weighted Total** | {wa['baseline_correct']}/{wa['baseline_total']} ({wa['baseline_pct']:.2f}%) | "
            f"{wa['candidate_correct']}/{wa['candidate_total']} ({wa['candidate_pct']:.2f}%) | "
            f"{sign_p}{wa['delta_pct']:.2f}% ({sign_i}{wa['delta_items']} items) |"
        )

    dec = s["decode_tok_s_mean"]
    if dec["baseline"] is not None and dec["candidate"] is not None:
        sign = "+" if (dec["delta_pct"] or 0) > 0 else ""
        lines.append(
            f"| Decode Speed (Mean) | {dec['baseline']:.2f} tok/s | {dec['candidate']:.2f} tok/s | {sign}{dec['delta_pct']:.2f}% |"
        )

    pre = s["prefill_tok_s_mean"]
    if pre["baseline"] is not None and pre["candidate"] is not None:
        sign = "+" if (pre["delta_pct"] or 0) > 0 else ""
        lines.append(
            f"| Prefill Speed (Mean) | {pre['baseline']:.1f} tok/s | {pre['candidate']:.1f} tok/s | {sign}{pre['delta_pct']:.2f}% |"
        )

    ttft = s["ttft_ms_p50"]
    if ttft["baseline"] is not None and ttft["candidate"] is not None:
        sign = "+" if (ttft["delta_ms"] or 0) > 0 else ""
        lines.append(
            f"| TTFT P50 | {ttft['baseline']:.1f} ms | {ttft['candidate']:.1f} ms | {sign}{ttft['delta_ms']:.1f} ms |"
        )

    ppl = s["wikitext2_ppl"]
    if ppl["baseline"] is not None or ppl["candidate"] is not None:
        pa = f"{ppl['baseline']:.3f}" if ppl["baseline"] is not None else "N/A"
        pb = f"{ppl['candidate']:.3f}" if ppl["candidate"] is not None else "N/A"
        pd = f"{'+' if (ppl['delta'] or 0) > 0 else ''}{ppl['delta']:.3f}" if ppl["delta"] is not None else "—"
        lines.append(f"| WikiText-2 Perplexity ↓ | {pa} | {pb} | {pd} |")

    sz = s["artifact_size_gb"]
    if sz["baseline"] is not None and sz["candidate"] is not None:
        sign = "+" if (sz["delta_gb"] or 0) > 0 else ""
        lines.append(
            f"| Artifact Size | {sz['baseline']:.2f} GB | {sz['candidate']:.2f} GB | {sign}{sz['delta_gb']:.2f} GB |"
        )

    vr = s["vram_used_gb"]
    if vr["baseline"] is not None and vr["candidate"] is not None:
        sign = "+" if (vr["delta_gb"] or 0) > 0 else ""
        lines.append(
            f"| Peak GPU VRAM | {vr['baseline']:.2f} GB | {vr['candidate']:.2f} GB | {sign}{vr['delta_gb']:.2f} GB |"
        )

    tr = s.get("truncation_rate_pct") or {}
    if tr.get("baseline") is not None or tr.get("candidate") is not None:
        ta = f"{tr['baseline']:.2f}%" if tr.get("baseline") is not None else "N/A"
        tb = f"{tr['candidate']:.2f}%" if tr.get("candidate") is not None else "N/A"
        td = f"{'+' if (tr['delta_pct'] or 0) > 0 else ''}{tr['delta_pct']:.2f}%" if tr.get("delta_pct") is not None else "—"
        lines.append(f"| Truncation Rate ↓ | {ta} | {tb} | {td} |")

    return "\n".join(lines) + "\n"
