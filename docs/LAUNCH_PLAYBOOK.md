# UltronForge v5.0.0 — Release & Verification Checklist

This checklist outlines the factual verification steps to complete before publishing **UltronForge v5.0.0** publicly.

---

## 1. Pre-Release Checklist

- [ ] Confirm GitHub Actions CI is green on `main` across Python 3.10, 3.11, and 3.12 (`pytest -v`).
- [ ] Run end-to-end compression on at least one real open-weight checkpoint and evaluate both the quantized GGUF and a baseline (original or stock `llama.cpp` preset at the same byte size) using `ultronforge eval-hf --profile standard` (not `quick`).
- [ ] Verify the Hugging Face Model Card (`README.md`), `benchmarks/ultron_scorecard.svg`, `benchmarks/eval_summary.json`, `benchmarks/eval_details.jsonl`, and `model-index:` widget all match the measured run (including exact sample count `n`, `±SE`, `WikiText-2 PPL`, and hardware telemetry).
- [ ] Add the measured real-model comparison table (with exact commands, model revision hashes, and hardware specs) to `README.md`.
- [ ] Create Git tag `v5.0.0` and switch repository visibility to **Public** when ready.

---

## 2. Factual Announcement Template (Data-Only)

When sharing on Hacker News (`Show HN`), `r/LocalLLaMA`, or Hugging Face, stick strictly to reproducible commands and measured results:

- **What it is:** MIT-licensed Python toolkit wrapping `llama.cpp` with offline gauge transforms (Pre-RMSNorm orthogonal rotation, Gated-Attention-safe `Q_VO`/MLA rotation, SwiGLU balanced gauge), exact-size KL-Knapsack mixed-precision allocation, MoE-offload `llama-imatrix`, optional in-place BRECQ/DCD/JSD refinement, and a 9-suite benchmark + Hugging Face auto-publisher.
- **Output format:** Standard GGUF v3 (and FP8/safetensors); runs directly in `llama.cpp`, Ollama, and LM Studio with no custom loader.
- **Evidence to include:** Side-by-side table of measured scores (`--profile standard` or `full`), sample sizes (`n`), `±SE`, `WikiText-2 PPL`, file size (GB), peak VRAM (GB), decode `tok/s`, GPU hardware, and raw `eval_details.jsonl` links.
- **Limitations to state upfront:** Trade-offs below ~3 bpw, CPU offload requirements for giant PLE/MoE tables, and differences between synthetic unit benchmarks and real LLM evaluations.
