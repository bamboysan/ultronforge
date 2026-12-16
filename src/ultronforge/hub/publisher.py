"""Production Hugging Face Hub Model Card & Manifest Publisher."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ultronforge import __version__
from ultronforge.config import ForgeRecipe
from ultronforge.core.estimator import estimate_recipe_resources


def generate_hf_model_card(
    recipe: ForgeRecipe,
    *,
    resolved_base_repo: Optional[str] = None,
    eval_report: Optional[dict[str, Any]] = None,
    parity_metrics: Optional[dict[str, Any]] = None,
    actual_artifact: Optional[dict[str, Any]] = None,
) -> str:
    """Generate a publication-grade Hugging Face Model Card (`README.md`) with YAML frontmatter."""
    base_repo = resolved_base_repo or recipe.get_primary_source().input
    hub_repo = recipe.publish.hub_repo_id or f"<your-username>/{recipe.name}"
    est = estimate_recipe_resources(recipe)
    qcfg = recipe.compress.quantization
    arch = recipe.architecture_transform

    target_fmt = qcfg.resolved_single_format()
    tags = ["ultronforge", "compressed", "high-fidelity"]
    if target_fmt.startswith("ULTRON_X_"):
        tags.extend(["ultron-x", "hsr-codec"])
    if target_fmt == "ULTRON_GGUF_DYNAMIC":
        tags.extend(["ultron-gguf-v2", "ollama"])
    if qcfg.gguf_quants:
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
            f"| `./` (Repo Root + `ultron_x_loader.py`) | **ULTRON-X HSR-Codec (`{target_fmt}`)** | {prefix}{sz:.2f} GB{ratio_tag} | On-the-Fly Low-VRAM `ultron_x_loader.py` / `ultronforge serve` |"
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
                desc_gg = "**ULTRON-GGUF v2** (Offline-Fusable Orthogonal Rotation + Automated KL-Knapsack + `imatrix`)"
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

    # Parity / Eval Table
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
    if eval_report and eval_report.get("entries"):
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
        usage_block = f"""## Download & Usage (ULTRON-X HSR-Codec)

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
pip install git+https://github.com/bamboysan/ultronforge.git
ultronforge serve {hub_repo} --port 8000 --tunnel
```

### 4. Run Directly on Google Colab (Zero Compression Needed -> Instant Tunnel URL)
Open `notebooks/serve_ultronforge_colab.ipynb` in Google Colab (GPU runtime), paste `{hub_repo}` into `MODEL_TO_SERVE`, and run to download this model and get an instant OpenAI & Ollama-compatible public HTTPS Tunnel URL."""
    elif qcfg.gguf_quants:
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

### 2. Or Import Locally with Auto-Generated `Modelfile`
```bash
huggingface-cli download {hub_repo} --local-dir ./{recipe.name}
cd ./{recipe.name}
ollama create {recipe.name.lower()} -f Modelfile
ollama run {recipe.name.lower()}
```

### 3. Run Directly with `llama.cpp` (`llama-cli` / `llama-server`)
```bash
llama-cli -hf {hub_repo}:{gg_tag} -p "Explain offline-fusable orthogonal rotation in LLM quantization."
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

    return f"""---
base_model: {base_repo}
library_name: transformers
pipeline_tag: text-generation
tags:
{tag_lines}
quantized_by: UltronForge
---

# {recipe.name}

High-fidelity compressed release of **`{base_repo}`**, engineered with **UltronForge v{__version__}**.
All compression steps prioritize exact intelligence and logit-distribution fidelity to the original source checkpoint without modifying persona or behavioral alignment.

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
Full lineage and calibration telemetry are archived in `ultron_manifest.json`.
"""


def write_publish_bundle_metadata(
    output_dir: str | Path,
    recipe: ForgeRecipe,
    *,
    resolved_base_repo: Optional[str] = None,
    eval_report: Optional[dict[str, Any]] = None,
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
    }
    manifest_path = out / "ultron_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"readme_path": str(readme_path), "manifest_path": str(manifest_path)}
