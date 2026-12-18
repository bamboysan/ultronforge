# Changelog

All notable engineering changes to **UltronForge** are recorded here factually without unverified performance claims.

## [5.0.0] - 2026-12-18 (Clean-Room GGUF Focus & Strict Data-Only Reporting)
### Removed
- Removed experimental custom-loader codecs (`ULTRON-X`, `SVQ`, `GGUF-Next` non-standard block IDs), `src/ultronforge/kernels/`, `serve/vllm_plugin.py`, `docs/VLLM_INTEGRATION.md`, `docs/GGUF_NEXT_RFC.md`, `docs/RESEARCH_SUB20GB_GGUF_PARITY.md`, `ninja` dependency, and legacy custom-loader tests.

### Changed & Fixed
- **Strict Data-Only Reporting (`publisher.py`, `frontier_suite.py`, `anti_lobotomy.py`, `README.md`, SVGs):**
  - Updated Hugging Face `model-index:` metric names to always include evaluation profile and sample count (`(profile, n=...)`).
  - Added an explicit variance note on Hugging Face Model Cards whenever `--profile quick` is used.
  - Replaced legacy parity/lobotomy threshold labels in `anti_lobotomy.py` with objective drift tiers (`LOW_DRIFT`, `MODERATE_DRIFT`, `HIGH_DRIFT`, `SEVERE_DRIFT`).
  - Labeled `ultronforge bench --gguf-arena` explicitly as a **Synthetic 3-Layer Micro-Benchmark (`d=256`)** and added an active research/experimental status notice to `README.md`.
- **In-Place BRECQ Hybrid Gated-Q & MoE Shared-Expert Fix (`gguf_brecq.py`):**
  - Fixed `continue` on gated-Q attention layers (`q_proj.shape[0] != nh_q * head_dim`) that previously skipped the entire layer; now refines `q/k/v` per-tensor via OBC+DCD and runs Coupled SwiGLU BRECQ on both standard MLP and MoE Shared Experts (`ffn_{gate,up,down}_shexp.weight`) under strict calibration-MSE acceptance.
- **Native GGUF Structural Verifier (`ultronforge verify <file.gguf>`):**
  - Audits GGUF v2/v3 header validity, tensor count, element count, average BPW, and per-type `ggml` quantization histogram.
- **FP8 / Full Safetensors Metadata Sync (`runner.py`):**
  - Uses recursive `copy_checkpoint_metadata` so auxiliary subdirectories (e.g. `tokenizer-compat/`) are preserved consistently.

## [4.2.0 – 4.2.4] - 2026-12-16 (GGUF Pipeline & 9-Suite Evaluator Fixes)
- Added Gated-Attention guard in `gguf_gauge.py` to skip non-commuting `Q_VO` rotation whenever `q_proj` packs an output gate (`q_proj.shape[0] != num_heads * head_dim`).
- Fixed `strip_thinking_blocks` in `frontier_suite.py` to handle orphan `</think>` closing tags emitted by prompt-prefilled chat templates.
- Added direct JSONL download for `livecodebench/code_generation_lite` (with `evalplus/mbppplus` Parquet fallback) and CPU `-ngl 0` fallback for `llama-perplexity`.
- Added MoE expert CPU offload (`-ot "\.ffn_(gate|up|down|gate_up)_exps\.=CPU"`) during single-GPU `llama-imatrix` calibration.
- Fixed recursive `copy_checkpoint_metadata` sync, custom tokenizer `.vocab` compatibility shim in `convert_hf_to_gguf.py`, PLE `QK=32` (`IQ4_NL`) Knapsack legality, and cache invalidation when `TARGET_SIZE_GB` changes.

## [4.0.0 – 4.1.3] - 2026-12-16 (9-Suite Benchmark Runner, ManagedLlamaServer & Storage Router)
- Added 9-suite OpenAI-compatible evaluation runner (`MMLU-Pro`, `MMLU`, `GSM8K`, `MATH-500`, `GPQA Diamond`, `HumanEval+`, `LiveCodeBench`, `IFEval`, `BBH + LongCtx + ToolCall`) with per-item JSONL resume, `±SE` reporting, and Hugging Face `model-index:` publisher.
- Added `ManagedLlamaServer` with `/health` readiness gating before Cloudflare Quick Tunnel launch, automatic `-ot per_layer_token_embd=CPU` detection, and `-c >= 4096 * parallel` context scaling.
- Added dual-volume `DiskGuard` storage routing between local NVMe and mounted external storage, plus unified Colab notebook generation (`colab/generator.py`).

## [2.0.0 – 3.0.0] - 2026-12-14 (Standard GGUF Pipeline Modules)
- Implemented Pre-RMSNorm orthogonal rotation (`gguf_rotation.py`), intra-attention & SwiGLU balanced gauge transforms (`gguf_gauge.py`), Multiple-Choice KL-Knapsack allocator (`gguf_knapsack.py`), direct `ggml` OBC/DCD/BRECQ refinement (`gguf_obc.py`, `gguf_brecq.py`), optional `REAP-OMP+` MoE compaction (`gguf_reap.py`), 1-homogeneous superblock scale JSD refinement (`gguf_jsd.py`), and direct GGUF v3 streaming (`gguf_stream_writer.py`).
