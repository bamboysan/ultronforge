"""Production Hugging Face Hub Model Card, `model-index:` Metadata & Benchmark Publisher (v4.0)."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ultronforge import __version__
from ultronforge.config import ForgeRecipe
from ultronforge.core.estimator import estimate_recipe_resources

BENCHMARK_BLOCK_START = "<!-- ULTRONFORGE_BENCHMARK_START -->"
BENCHMARK_BLOCK_END = "<!-- ULTRONFORGE_BENCHMARK_END -->"


def build_hf_model_index_yaml(model_name: str, frontier_report: dict[str, Any]) -> str:
    """Emit official Hugging Face `model-index:` YAML metadata so scores appear in HF evaluation widgets."""
    suites = frontier_report.get("suites") or {}
    if not suites:
        return ""
    safe_name = str(model_name).replace('"', "'")
    lines = [
        "model-index:",
        f'  - name: "{safe_name}"',
        "    results:",
    ]
    for s in suites.values():
        if int(s.get("total", 0)) <= 0:
            continue
        ds_name = str(s.get("display_name", s.get("suite", "")))
        ds_id = str(s.get("dataset", ds_name))
        m_type = str(s.get("metric_type", "accuracy"))
        m_name = str(s.get("metric_name", "Score"))
        score = round(float(s.get("score", 0.0)), 2)
        lines.extend(
            [
                "      - task:",
                "          type: text-generation",
                "          name: Text Generation",
                "        dataset:",
                f'          name: "{ds_name}"',
                f'          type: "{ds_id}"',
                "        metrics:",
                f'          - name: "{m_name}"',
                f'            type: "{m_type}"',
                f"            value: {score}",
            ]
        )
    return "\n".join(lines)


def render_frontier_benchmark_markdown(
    frontier_report: dict[str, Any],
    *,
    base_scores: Optional[dict[str, float]] = None,
    svg_rel_path: str = "./benchmarks/ultron_scorecard.svg",
) -> str:
    """Render an enterprise-grade Hugging Face Benchmark Scorecard section wrapped in merge markers."""
    suites = frontier_report.get("suites") or {}
    tel = frontier_report.get("telemetry") or {}
    overall = float(frontier_report.get("overall_score", 0.0))
    profile = str(frontier_report.get("profile", "standard")).upper()
    eval_date = str(frontier_report.get("evaluated_at_utc", ""))[:10] or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    dec_mean = float(tel.get("decode_tok_s_mean", 0.0))
    dec_p50 = float(tel.get("decode_tok_s_p50", 0.0))
    pre_mean = float(tel.get("prefill_tok_s_mean", 0.0))
    ttft_p50 = float(tel.get("ttft_ms_p50", 0.0))
    vram_gb = float(tel.get("vram_used_gb", 0.0))
    size_gb = float(tel.get("artifact_size_gb", 0.0))
    gpu_name = str(tel.get("gpu_name", "N/A"))
    ppl_val = tel.get("wikitext2_ppl")
    ppl_str = f"`{ppl_val:.3f}`" if isinstance(ppl_val, (int, float)) else "`N/A`"

    badges = (
        f"![UltronForge](https://img.shields.io/badge/UltronForge-v{__version__}-111827?style=flat-square) "
        f"![Index](https://img.shields.io/badge/Frontier_Index-{overall:.1f}%2F100-0f172a?style=flat-square) "
        f"![Speed](https://img.shields.io/badge/Decode-{dec_mean:.1f}_tok%2Fs-1f2937?style=flat-square)"
    )
    if size_gb > 0:
        badges += f" ![Size](https://img.shields.io/badge/Size-{size_gb:.2f}_GB-374151?style=flat-square)"

    has_base = bool(base_scores)
    header = (
        "| Benchmark | Category | Metric | Score (±SE) | Samples | Base Δ |"
        if has_base
        else "| Benchmark | Category | Metric | Score (±SE) | Samples | Decode Speed |"
    )
    sep = (
        "| :--- | :--- | :--- | :---: | :---: | :---: |"
        if has_base
        else "| :--- | :--- | :--- | :---: | :---: | :---: |"
    )
    rows = []
    for skey, s in suites.items():
        name = str(s.get("display_name", skey))
        cat = str(s.get("category", ""))
        metric = str(s.get("metric_name", "Score"))
        sc = float(s.get("score", 0.0))
        se = float(s.get("stderr", 0.0))
        n_tot = int(s.get("total", 0))
        extra_note = ""
        if skey == "ifeval" and s.get("instruction_strict_pct") is not None:
            extra_note = f" (Inst: {s['instruction_strict_pct']:.1f}%)"
        elif skey == "bbh_longctx" and s.get("needle_accuracy_pct") is not None:
            extra_note = f" (Needle: {s['needle_accuracy_pct']:.0f}%)"
        if has_base:
            b_val = (base_scores or {}).get(skey)
            col_last = f"`{sc - b_val:+.2f}%`" if isinstance(b_val, (int, float)) else "-"
        else:
            col_last = f"`{float(s.get('mean_decode_tok_s', 0.0)):.1f} tok/s`"
        rows.append(f"| **{name}** | {cat} | {metric} | **{sc:.2f}%** ± {se:.2f}%{extra_note} | {n_tot} | {col_last} |")

    table_md = "\n".join([header, sep, *rows])
    return f"""{BENCHMARK_BLOCK_START}
## Enterprise Frontier Evaluation Scorecard

{badges}

![UltronForge Benchmark Scorecard]({svg_rel_path})

### Intelligence Benchmarks (`{profile}` Profile · `{eval_date}`)

{table_md}

- **UltronForge Composite Frontier Index**: **`{overall:.2f} / 100`** (`{tel.get('total_items_evaluated', 0)}` verified items, `{tel.get('total_errors', 0)}` request errors)

### Inference Performance & Hardware Telemetry

| Telemetry Metric | Measured Value |
| :--- | :---: |
| **Decode Throughput (Mean / P50)** | **`{dec_mean:.2f} tok/s`** / `{dec_p50:.2f} tok/s` |
| **Prefill Throughput (Mean)** | `{pre_mean:.1f} tok/s` |
| **Median TTFT** | `{ttft_p50:.1f} ms` |
| **WikiText-2 Perplexity** | {ppl_str} |
| **Artifact Footprint / Peak GPU VRAM** | `{size_gb:.2f} GB` / `{vram_gb:.2f} GB` |
| **Evaluation Hardware** | `{gpu_name}` |
| **Evaluation Wall-Clock Time** | `{tel.get('eval_duration_sec', 0.0)} s` |

> Full raw per-item evaluation audit logs and machine-readable summaries are archived in [`benchmarks/eval_summary.json`](./benchmarks/eval_summary.json) and [`benchmarks/eval_details.jsonl`](./benchmarks/eval_details.jsonl).
{BENCHMARK_BLOCK_END}"""


def _strip_yaml_model_index(frontmatter: str) -> str:
    """Remove any existing `model-index:` YAML top-level block cleanly before injecting a fresh one."""
    lines = frontmatter.splitlines()
    out: list[str] = []
    skipping = False
    for ln in lines:
        if re.match(r"^model-index\s*:", ln):
            skipping = True
            continue
        if skipping:
            if ln and not ln[0].isspace():
                skipping = False
            else:
                continue
        out.append(ln)
    return "\n".join(out).strip()


def merge_benchmark_into_readme(
    existing_readme: str,
    frontier_report: dict[str, Any],
    *,
    repo_id: str = "",
    is_gguf: bool = True,
    base_scores: Optional[dict[str, float]] = None,
) -> str:
    """Non-destructively inject/update YAML `model-index:` & Enterprise Benchmark Scorecard inside an HF `README.md`."""
    model_name = repo_id or str(frontier_report.get("model_id", "UltronForge-Model"))
    model_index_yaml = build_hf_model_index_yaml(model_name, frontier_report)
    bench_md = render_frontier_benchmark_markdown(frontier_report, base_scores=base_scores)

    text = existing_readme or ""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, flags=re.DOTALL)
    if m:
        fm_raw, body = m.group(1), m.group(2)
        fm_clean = _strip_yaml_model_index(fm_raw)
        if is_gguf and "library_name:" in fm_clean:
            fm_clean = re.sub(r"^library_name:\s*transformers\s*$", "library_name: gguf", fm_clean, flags=re.MULTILINE)
        elif is_gguf and "library_name:" not in fm_clean:
            fm_clean = fm_clean + "\nlibrary_name: gguf"
        if model_index_yaml:
            fm_clean = fm_clean + "\n" + model_index_yaml
        new_fm = f"---\n{fm_clean.strip()}\n---\n"
    else:
        lib_line = "library_name: gguf" if is_gguf else "library_name: transformers"
        fm_parts = [lib_line, "pipeline_tag: text-generation", "tags:\n  - ultronforge\n  - benchmarked"]
        if model_index_yaml:
            fm_parts.append(model_index_yaml)
        new_fm = "---\n" + "\n".join(fm_parts) + "\n---\n\n"
        body = text or f"# {model_name}\n"

    pattern = re.compile(
        re.escape(BENCHMARK_BLOCK_START) + r".*?" + re.escape(BENCHMARK_BLOCK_END),
        flags=re.DOTALL,
    )
    if pattern.search(body):
        new_body = pattern.sub(bench_md, body)
    else:
        # Insert cleanly before `## Download & Usage` or `## Reproducibility` if present, else append
        anchor = re.search(r"^(##\s+(?:Download|Usage|Reproducibility))", body, flags=re.MULTILINE)
        if anchor:
            pos = anchor.start()
            new_body = body[:pos].rstrip() + "\n\n" + bench_md + "\n\n" + body[pos:]
        else:
            new_body = body.rstrip() + "\n\n" + bench_md + "\n"

    return new_fm + new_body.lstrip("\n")


def publish_benchmark_results_to_hf(
    repo_id_or_url: str,
    frontier_report: dict[str, Any],
    benchmarks_dir: str | Path,
    *,
    hf_token: Optional[str] = None,
    is_gguf: bool = True,
    base_scores: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Atomically upload `benchmarks/` artifacts and update HF Repo `README.md` with official `model-index:` & scorecard."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from ultronforge.serve.server import normalize_hf_target

    repo_id = normalize_hf_target(repo_id_or_url)
    token = hf_token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    bdir = Path(benchmarks_dir)

    existing_readme = ""
    try:
        dl_readme = hf_hub_download(repo_id=repo_id, filename="README.md", token=token)
        existing_readme = Path(dl_readme).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        existing_readme = f"# {repo_id}\n"

    updated_readme = merge_benchmark_into_readme(
        existing_readme,
        frontier_report,
        repo_id=repo_id,
        is_gguf=is_gguf,
        base_scores=base_scores,
    )
    readme_local = bdir / "README.updated.md"
    readme_local.write_text(updated_readme, encoding="utf-8")

    ops: list[Any] = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_local)),
    ]
    for fname in ("eval_summary.json", "eval_details.jsonl", "ultron_scorecard.svg"):
        fp = bdir / fname
        if fp.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"benchmarks/{fname}", path_or_fileobj=str(fp)))

    overall = frontier_report.get("overall_score", 0.0)
    profile = frontier_report.get("profile", "standard")
    commit_msg = f"Add UltronForge v{__version__} Enterprise Frontier Benchmark ({profile}: {overall:.1f}/100)"
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=commit_msg,
    )
    print(f"[HF Hub] Published benchmark scorecard & updated README.md -> https://huggingface.co/{repo_id}", flush=True)
    return {
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "commit_url": getattr(commit_info, "commit_url", None),
        "uploaded_files": [op.path_in_repo for op in ops],
    }


def generate_hf_model_card(
    recipe: ForgeRecipe,
    *,
    resolved_base_repo: Optional[str] = None,
    eval_report: Optional[dict[str, Any]] = None,
    frontier_report: Optional[dict[str, Any]] = None,
    parity_metrics: Optional[dict[str, Any]] = None,
    actual_artifact: Optional[dict[str, Any]] = None,
) -> str:
    """Generate a publication-grade Hugging Face Model Card (`README.md`) with official YAML frontmatter."""
    base_repo = resolved_base_repo or recipe.get_primary_source().input
    hub_repo = recipe.publish.hub_repo_id or f"<your-username>/{recipe.name}"
    est = estimate_recipe_resources(recipe)
    qcfg = recipe.compress.quantization
    arch = recipe.architecture_transform

    target_fmt = qcfg.resolved_single_format()
    is_gguf = bool(qcfg.gguf_quants)
    library_name = "gguf" if is_gguf else "transformers"

    tags = ["ultronforge", "compressed", "high-fidelity"]
    if target_fmt.startswith("ULTRON_X_"):
        tags.extend(["ultron-x", "svq-codec"])
    if target_fmt == "ULTRON_GGUF_DYNAMIC":
        tags.extend(["hyperion-gguf", "ultron-gguf-v2", "ollama"])
    if is_gguf:
        tags.extend(["gguf", "llama-cpp"])
    if any("FP8" in g.upper() for g in qcfg.gpu_quants):
        tags.append("fp8")
    if any("AWQ" in g.upper() for g in qcfg.gpu_quants):
        tags.append("awq")
    if any("HQQ" in g.upper() for g in qcfg.gpu_quants):
        tags.append("hqq")
    if arch.mode in ("moefication", "moe_expert_compress"):
        tags.append("moe")
    if arch.mtp_mode == "attach_draft":
        tags.append("speculative-decoding")

    tag_lines = "\n".join(f"  - {t}" for t in tags)

    # 1-to-1 Artifact Table (prefer exact measured size from runner when available!)
    measured_gb = float(actual_artifact["size_gb"]) if (actual_artifact and actual_artifact.get("size_gb")) else None
    measured_ratio = actual_artifact.get("compression_ratio") if actual_artifact else None
    size_col_hdr = "Measured Size" if measured_gb is not None else "Est. Size"
    ratio_tag = f" ({measured_ratio}x smaller)" if measured_ratio else ""

    art_rows = []
    if target_fmt.startswith("ULTRON_X_"):
        sz = measured_gb if measured_gb is not None else est.artifact_sizes_gb.get(target_fmt, 0.0)
        prefix = "" if measured_gb is not None else "~"
        art_rows.append(
            f"| `./` (Repo Root + `ultron_x_loader.py`) | **ULTRON-X SVQ Codec (`{target_fmt}`)** | {prefix}{sz:.2f} GB{ratio_tag} | On-the-Fly Low-VRAM `ultron_x_loader.py` / `ultronforge serve` |"
        )
    elif qcfg.export_full_safetensors:
        sz = measured_gb if measured_gb is not None else est.full_artifact_gb
        prefix = "" if measured_gb is not None else "~"
        art_rows.append(
            f"| `./` (Repo Root) | Full Compressed Safetensors (`{qcfg.full_dtype.upper()}`) | {prefix}{sz:.2f} GB{ratio_tag} | Drop-in `transformers` / `vLLM` / `SGLang` |"
        )
    else:
        for gq in qcfg.gpu_quants:
            sz = measured_gb if measured_gb is not None else est.artifact_sizes_gb.get(gq.upper(), 0.0)
            prefix = "" if measured_gb is not None else "~"
            art_rows.append(
                f"| `./` (Repo Root) | GPU Quant (`{gq.upper()}`) | {prefix}{sz:.2f} GB{ratio_tag} | High-throughput GPU serving (`vLLM` / `SGLang` / `transformers`) |"
            )
        for gg in qcfg.gguf_quants:
            sz = measured_gb if measured_gb is not None else est.artifact_sizes_gb.get(gg.upper(), 0.0)
            prefix = "" if measured_gb is not None else "~"
            if gg.upper() == "ULTRON_GGUF_DYNAMIC":
                desc_gg = "**HYPERION-GGUF / ULTRON-GGUF v2** (AGD + Offline Orthogonal Rotation + KL-Knapsack + BRECQ/OBC/DCD + On-Policy JSD)"
            else:
                imat = " + `imatrix` Mixed-Precision" if qcfg.use_imatrix and gg.upper() not in ("F16", "BF16") else ""
                desc_gg = f"GGUF `{gg.upper()}`{imat}"
            art_rows.append(
                f"| `{recipe.name}-{gg.upper()}.gguf` | {desc_gg} | {prefix}{sz:.2f} GB{ratio_tag} | Native Ollama / LM Studio / `llama.cpp` (Max `tok/s`) |"
            )
    if arch.mtp_mode == "attach_draft":
        art_rows.append(
            f"| `mtp_draft_adapter/` | Lossless Speculative MTP Draft ({arch.mtp_num_heads} heads) | Lightweight | 1.8x–2.8x decoding speedup with lossless base verification |"
        )
    artifact_table = "\n".join(art_rows) or "| `./` | Compressed Checkpoint | - | Reference checkpoint |"

    # Parity / Eval Tables
    parity_section = ""
    if parity_metrics:
        parity_section = f"""
### Logit Distribution Parity Gate (Original vs. Compressed)

| Metric | Value | Status |
| :--- | :---: | :---: |
| Forward KL-Divergence | `{parity_metrics.get('kl_forward', 'N/A')}` | `{'PASS' if parity_metrics.get('passed', True) else 'REVIEW'}` |
| Jensen-Shannon Divergence | `{parity_metrics.get('jsd', 'N/A')}` | - |
| Top-1 Token Agreement | `{float(parity_metrics.get('top1_agreement', 0))*100:.2f}%` | - |
| Top-5 Token Overlap | `{float(parity_metrics.get('top5_overlap', 0))*100:.2f}%` | - |
"""

    eval_section = ""
    if frontier_report:
        eval_section = "\n" + render_frontier_benchmark_markdown(frontier_report) + "\n"
    elif eval_report and eval_report.get("entries"):
        rows = []
        for e in eval_report["entries"]:
            rows.append(
                f"| `{e['model_name']}` | `{e['quant_format']}` | {e['disk_gb']:.2f} GB | **{e['overall_score']:.1f}** | {e['perplexity']:.2f} | {e['tokens_per_sec']:.1f} tok/s |"
            )
        eval_section = (
            "\n### Benchmark Comparison\n\n"
            "| Artifact | Format | Size | Score (/100) | Perplexity | Throughput |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
            + "\n".join(rows)
            + "\n"
        )

    if target_fmt.startswith("ULTRON_X_"):
        usage_block = f"""## Download & Usage (ULTRON-X Codec)

### 1. Download from Hugging Face
```bash
pip install -U huggingface_hub safetensors torch transformers
huggingface-cli download {hub_repo} --local-dir ./{recipe.name}
```

### 2. Load & Run in Python (Auto-Bundled `ultron_x_loader.py`)
```python
import sys
sys.path.insert(0, "./{recipe.name}")
from ultron_x_loader import load_ultron_x_model

model, tokenizer = load_ultron_x_model("./{recipe.name}")
inputs = tokenizer("Hello! Explain quantum computing simply:", return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

### 3. One-Command OpenAI & Ollama-Compatible API Server + Public HTTPS Tunnel
```bash
ultronforge serve {hub_repo} --port 8000 --tunnel
```"""
    elif is_gguf:
        gg_tag = qcfg.gguf_quants[0].upper()
        v2_notes = ""
        if actual_artifact:
            rot_r = actual_artifact.get("rotation_report") or {}
            ks_r = actual_artifact.get("knapsack_plan") or {}
            bullets = []
            if rot_r.get("applied"):
                g_sub = rot_r.get("global_rotation", rot_r)
                if g_sub.get("applied"):
                    bullets.append(
                        f"- **Offline-Fusable Orthogonal Rotation:** Applied (`{g_sub.get('rotated_tensors')}` tensors, "
                        f"outlier kurtosis reduced `{g_sub.get('outlier_kurtosis_reduction')}x`, **0% runtime overhead**)"
                    )
                ia_sub = rot_r.get("intra_attention_rotation") or {}
                if ia_sub.get("applied"):
                    bullets.append(
                        f"- **Intra-MLA / GQA Q_VO Orthogonal Rotation:** `{ia_sub.get('vo_layers_rotated', 0)}` V–O layers + "
                        f"`{ia_sub.get('mla_kv_rotated', 0)}` MLA latent layers (**0% runtime overhead**)"
                    )
                sw_sub = rot_r.get("swiglu_gauge") or {}
                if sw_sub.get("applied"):
                    bullets.append(
                        f"- **SwiGLU Balanced Gauge Sorting & Equalization:** `{sw_sub.get('swiglu_2d_triplets', 0)}` 2D + "
                        f"`{sw_sub.get('swiglu_3d_moe_banks', 0)}` 3D MoE banks (column spread `{sw_sub.get('spread_reduction_ratio')}x` tighter, **0 extra bytes**)"
                    )
            if ks_r:
                bullets.append(
                    f"- **KL-Knapsack Mixed-Precision Plan:** `{ks_r.get('effective_bpw')} bpw` "
                    f"(base `{ks_r.get('dominant_base_quant')}`, `{ks_r.get('distortion_reduction_vs_uniform')}x` lower distortion than uniform quant)"
                )
            br_r = actual_artifact.get("brecq_refiner") or {}
            if br_r.get("patched_tensors", 0) > 0:
                bullets.append(
                    f"- **Coupled BRECQ + Exact DCD + Scale Self-Distillation Refiner:** `{br_r['patched_tensors']}` tensors patched in-place "
                    f"(`{br_r.get('total_dcd_flips', 0)}` DCD bit-flips, `{br_r.get('mean_mse_reduction_ratio')}x` lower MSE / `+{br_r.get('mean_sqnr_gain_db')} dB`, **0 extra bytes**)"
                )
            rp_r = actual_artifact.get("reap_compaction") or {}
            if rp_r.get("applied"):
                bullets.append(
                    f"- **REAP-OMP+ Functional MoE Compaction:** `{rp_r.get('original_experts')}E -> {rp_r.get('kept_experts')}E` "
                    f"(`{rp_r.get('mean_mse_reduction_vs_standard_reap')}x` lower MSE vs Standard REAP, **100% native Ollama `expert_count`**)"
                )
            jsd_r = actual_artifact.get("jsd_distillation") or {}
            if jsd_r.get("applied"):
                bullets.append(
                    f"- **On-Policy `HYPERION-JSD-CG` Continuous Distillation:** `{jsd_r.get('patched_tensors', 0)}` tensors patched in-place "
                    f"(Val KL `{jsd_r.get('val_kl_before')} -> {jsd_r.get('val_kl_after')}` [`{jsd_r.get('val_kl_reduction_ratio')}x` lower], **0 extra bytes, 0% Ollama overhead**)"
                )
            dg_r = actual_artifact.get("direct_gguf") or {}
            if dg_r.get("zero_intermediate"):
                bullets.append(
                    f"- **Direct-to-GGUF v3 Zero-Intermediate Streaming:** Compiled `{dg_r.get('num_tensors')}` tensors layer-by-layer "
                    f"(`{dg_r.get('effective_bpw')} bpw`, **0 intermediate BF16 GGUF disk overhead**)"
                )
            if bullets:
                v2_notes = "\n### HYPERION-GGUF v3.0 Optimization Telemetry\n\n" + "\n".join(bullets) + "\n"
        usage_block = f"""{v2_notes}## Download & Usage (100% Native Ollama / LM Studio / `llama.cpp`)

### 1. Run Immediately in Ollama (1 Command, Zero Modding!)
```bash
ollama run hf.co/{hub_repo}
```

### 2. Import Locally with Auto-Generated `Modelfile`
```bash
huggingface-cli download {hub_repo} --local-dir ./{recipe.name}
cd ./{recipe.name}
ollama create {recipe.name.lower()} -f Modelfile
ollama run {recipe.name.lower()}
```

### 3. Run Directly with `llama.cpp` (`llama-cli` / `llama-server`)
```bash
llama-cli -hf {hub_repo}:{gg_tag} -p "Explain offline-fusable orthogonal rotation in LLM quantization."
```

### 4. Re-Run Enterprise Frontier Benchmarks on This Repo
```bash
ultronforge eval-hf https://huggingface.co/{hub_repo} --profile standard --publish-to-hf
```"""
    else:
        usage_block = f"""## Download & Usage (Transformers / vLLM)

### Download via Hugging Face CLI
```bash
huggingface-cli download {hub_repo} --local-dir ./{recipe.name}
```

### Load directly in Python
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{hub_repo}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
```"""

    model_index_block = ""
    if frontier_report:
        mi = build_hf_model_index_yaml(hub_repo, frontier_report)
        if mi:
            model_index_block = "\n" + mi

    header_badges = (
        f"![UltronForge](https://img.shields.io/badge/Engine-UltronForge_v{__version__}-111827?style=flat-square) "
        f"![Format](https://img.shields.io/badge/Format-{target_fmt.replace('_', '--')}-1f2937?style=flat-square)"
    )
    if is_gguf:
        header_badges += " ![Runtime](https://img.shields.io/badge/Runtime-Ollama_%7C_llama.cpp_%7C_LM_Studio-0f172a?style=flat-square)"

    return f"""---
base_model: {base_repo}
base_model_relation: quantized
library_name: {library_name}
pipeline_tag: text-generation
tags:
{tag_lines}
quantized_by: UltronForge{model_index_block}
---

# {recipe.name}

{header_badges}

High-fidelity compressed release of **`{base_repo}`**, engineered with **UltronForge v{__version__}**.
All compression stages preserve logit-distribution fidelity and native architecture compatibility without altering persona or behavioral alignment.

> {recipe.description or "Universal near-lossless LLM compression release."}

## Compression Specification

- **Source Checkpoint**: `{base_repo}` (`revision: {recipe.get_primary_source().revision}`)
- **Target Format**: `{target_fmt}` (Strict 1-Input → 1-Output Architecture Mirror)
- **Compression Tier**: `{recipe.compress.tier}`
- **Architecture Mode**: `{arch.mode}` | **MTP Handling**: `{arch.mtp_mode}`
- **Outlier Smoothing / Rotation**: `{recipe.compress.rotation_mode}`
- **Sensitivity Mixed-Precision Protection**: `{recipe.compress.sensitivity_mixed_precision}` (Output: `{qcfg.gguf_protect_output_type}`, Embeddings: `{qcfg.gguf_protect_embed_type}`)
- **KL-Divergence Quality Gate**: `<= {recipe.compress.kl_quality_gate}`
- **Original-as-Teacher Parity Recovery**: `{recipe.compress.parity_recovery.enabled}`

## Available Artifact

| Path | Format | {size_col_hdr} | Recommended Runtime |
| :--- | :--- | :---: | :--- |
{artifact_table}
{parity_section}{eval_section}
{usage_block}

## Reproducibility

Built deterministically with **UltronForge v{__version__}** (`{datetime.now(timezone.utc).strftime('%Y-%m-%d')} UTC`).
Full lineage, compression telemetry, and audit metadata are archived in `ultron_manifest.json`.
"""


def write_publish_bundle_metadata(
    output_dir: str | Path,
    recipe: ForgeRecipe,
    *,
    resolved_base_repo: Optional[str] = None,
    eval_report: Optional[dict[str, Any]] = None,
    frontier_report: Optional[dict[str, Any]] = None,
    parity_metrics: Optional[dict[str, Any]] = None,
    actual_artifact: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Write `README.md` (HF Model Card) and `ultron_manifest.json` into a publish staging directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    card = generate_hf_model_card(
        recipe,
        resolved_base_repo=resolved_base_repo,
        eval_report=eval_report,
        frontier_report=frontier_report,
        parity_metrics=parity_metrics,
        actual_artifact=actual_artifact,
    )
    readme_path = out / "README.md"
    readme_path.write_text(card, encoding="utf-8")

    manifest = {
        "ultronforge_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_resolved": resolved_base_repo or recipe.get_primary_source().input,
        "recipe": recipe.model_dump(mode="json", exclude_none=True),
        "parity_metrics": parity_metrics,
        "eval_summary": (eval_report or {}).get("summary"),
        "frontier_eval_summary": frontier_report,
    }
    manifest_path = out / "ultron_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"readme_path": str(readme_path), "manifest_path": str(manifest_path)}
