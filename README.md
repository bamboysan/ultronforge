# UltronForge

**Universal 1-to-1 High-Fidelity Open-Source LLM Compression & Hugging Face Hub Publishing Platform.**

UltronForge compresses any open-weight Large Language Model—Dense, Sparse MoE, Hybrid Attention, or MTP-equipped, official or community-modified—into a **single compact, high-fidelity output artifact** whose architecture mirrors the source model 1:1 while preserving original intelligence.

---

## Core Design Principles

- **Strict 1 Input → 1 Output (1:1 Architecture Mirror)**: Input any model link (Hugging Face URL, Repo ID, `ollama run ...` command/tag, or local path) and pick **1 target format** (`FP8_E4M3`, `Q8_0`, `Q6_K`, `Q4_K_M`, `IQ4_XS`, `IQ3_M`, `HQQ`, etc.). Output faithfully mirrors the input model's exact architecture (Dense stays Dense, MoE stays MoE, MTP stays preserved).
- **Highest-Fidelity Compression Stack**:
  - On-the-fly FP8 block-wise dequantization (`weight_scale_inv`)
  - Offline-fusable SmoothQuant outlier smoothing (100% drop-in compatible with `llama.cpp`, `vLLM`, `SGLang`, `transformers`) + QuaRot block-Hadamard transforms ($Q^T Q = I$)
  - Sensitivity-guided Mixed-Precision protection (auto-protects `embed_tokens`, `lm_head`, MoE routers, MTP heads, and high-kurtosis attention tensors)
  - Balanced Multi-Domain `imatrix` calibration (Reasoning/CoT, Math, Code, JSON/Tools, Multilingual) + KL-Divergence Quality Gate
- **Crash-Safe Storage & Streaming**:
  - Bounded download workers (`max_workers=2`) + 5× retry with backoff
  - Dynamic **DiskGuard** inspecting exact checkpoint byte size prior to download
  - True **Zero-Blob Shard-by-Shard Streaming** (deletes both ephemeral files and resolved HF cache blobs after each shard) + external volume spillover + `resume_state.json`
- **Local Studio + Private GitHub-Backed Google Colab Runner**:
  - Run locally via CLI or the sleek **UltronForge Studio Web UI** (`http://127.0.0.1:8765`), OR run 100% in Google Colab by cloning directly from this private GitHub repository (`notebooks/run_ultronforge_colab.ipynb`).
- **Direct Hugging Face Hub Publishing**:
  - Strict `username/repo-name` validation, auto-generated Model Card (`README.md`), `ultron_manifest.json`, and resumable `upload_large_folder`.

---

## Quickstart

### 1. Local Studio & CLI

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e .

# Launch UltronForge Studio UI
ultronforge studio

# Inspect any model without downloading weights
ultronforge inspect https://huggingface.co/org/model-name
ultronforge inspect "ollama run namespace/model:tag"

# Run 1-to-1 compression directly
python -m ultronforge.runner \
  --input "https://huggingface.co/org/model-name" \
  --format Q4_K_M \
  --storage auto \
  --push-to-hub "username/my-compressed-model"
```

### 2. Google Colab (Cloning from Private GitHub Repo)

1. Upload [notebooks/run_ultronforge_colab.ipynb](notebooks/run_ultronforge_colab.ipynb) (or export a custom notebook directly from UltronForge Studio).
2. Add two Secrets in Colab (left sidebar key icon):
   - `GITHUB_TOKEN` (GitHub Personal Access Token with `repo` scope for private repo access)
   - `HF_TOKEN` (Hugging Face token with `Write` scope for Hub upload)
3. Set **Runtime → Change runtime type → GPU**, fill in `MODEL_INPUT`, `OUTPUT_FORMAT`, and `HF_REPO_ID`, then click **Run all**.
