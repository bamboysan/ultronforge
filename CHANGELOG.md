# Changelog

All notable engineering changes to **UltronForge** are recorded here factually without unverified performance claims.

## [5.1.1] - 2026-12-19 (Security Hardening)
### Security & Fixed
- **Eliminated `shell=True` in `runner.py` (`_run_live_cmd`):** Converted all `git`, `cmake`, `convert_hf_to_gguf.py`, `llama-imatrix`, and `llama-quantize` invocations (via new `KnapsackMixedPrecisionPlan.to_llama_quantize_argv()`) to explicit `list[str]` argv calls with `shell=False` and `stdin=subprocess.DEVNULL`.
- **Enforced strict opt-in `trust_remote_code=False` & removed untrusted auto-`pip install` (`runner.py`):** `_run_convert_hf_to_gguf` no longer silently enables `trust_remote_code=True` when custom `auto_map` / `.py` files are detected, and no longer runs `pip install` on package names parsed from untrusted checkpoint stderr/stdout.
- **Hardened coding evaluation (`anti_lobotomy.py`):** Replaced in-process `exec()` with AST dunder-attribute/dunder-name blocking plus isolated `python -I` subprocess execution with a 5-second wall-clock timeout.
- **Added SSRF metadata guard (`web/app.py`):** Blocked cloud metadata hostnames and link-local IPs (`169.254.0.0/16`, `fe80::/10`) on `/api/chat/proxy` and `/api/chat/stream`.
- **Cleaned `requirements.txt`:** Removed local editable filesystem path and replaced with portable dependency specs.
- **Updated `SECURITY.md`:** Documented subprocess isolation, strict `trust_remote_code`, local-only Studio guidance, and code-execution benchmark sandbox recommendations.

## [5.1.0] - 2026-12-19 (Head-to-Head Comparator, Fast Pipeline Controls & Empirical Benchmark Data)
### Added
- **Head-to-Head Benchmark Comparator (`ultronforge compare`, `eval/compare.py`):**
  - Compares any two `eval_summary.json` outputs produced by `ultronforge eval-hf`, calculating exact per-suite deltas, weighted accuracy across shared items (`correct/total`), unweighted mean deltas, decode/prefill throughput percentages, TTFT, peak VRAM, artifact size, and WikiText-2 perplexity differences, with Rich terminal table, JSON (`--json`), and Markdown (`-o comparison.md`) export.
- **Fast Pipeline Controls (`config.py`, `runner.py`, `colab/generator.py`):**
  - Added `imatrix_mode` (`"auto"`, `"gpu_only"`, `"cpu"`, `"off"`) and `--imatrix-mode`, `--no-agd`, `--no-brecq`, `--no-jsd` runner flags so large-model conversions can skip slow pure-CPU `imatrix` fallback or AGD shard duplication when prioritizing conversion speed.
  - Updated Colab Cell 2 defaults (`IMATRIX_MODE="gpu_only"`, `ENABLE_AGD=True`, `ENABLE_ON_POLICY_JSD=False`) to avoid multi-hour CPU stalls on 30B+ checkpoints.
- **Empirical Real-Model Head-to-Head Results (`README.md`):**
  - Documented the complete 730-item `--profile standard` comparison (`v5.0.0` vs `v5.0.1` vs third-party `UD-Q3_K_XL`) on `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3`, transparently reporting both the `+9.9%` decode / `+17.9%` prefill throughput gain and the `-1.63` unweighted point (`-7/730` items) accuracy trade-off.

## [5.0.1] - 2026-12-19 (Hybrid/mHC/PLE Knapsack Protection, CPU-Isolated imatrix & Multi-GGUF Eval Fixes)
### Fixed & Improved
- **Hybrid / mHC / Gated DeltaNet / PLE Knapsack Protection (`gguf_knapsack.py`):**
  - Mapped `attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`, `linear_attn.in_proj_{a,b,ba,qkv,z}`, and `ple.{key,value}_proj` to their canonical `llama.cpp` GGUF names (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`, `ssm_beta_alpha`, `attn_qkv_gate`, `ple_key`, `ple_value`) and protected them at `Q8_0` (`micro_critical` role) instead of dropping them to base `IQ4_XS`.
  - Prevented `mtp.layers.0.*` and multimodal vision/audio keys (`visual.*`, `vision_tower.*`, `audio_tower.*`) from shadowing decoder `blk.0..N.*` in `hf_key_to_gguf_name` and `gguf_brecq.py`.
  - Raised `output.weight` (`lm_head`), `attn_vo`, `attn_qk`, and `shared_expert` sensitivity weights so ~4+ bpw budgets keep full attention and output heads at `Q6_K`/`Q8_0`.
- **`llama-imatrix` Stability (`runner.py`):**
  - Combined multiple `-ot` tensor offload overrides into a single comma-separated `-ot "rule1=CPU,rule2=CPU"` flag (fixing `llama.cpp` deprecated repeated `-ot` dropping `per_layer_token_embd=CPU`).
  - Isolated CPU `-ngl 0` fallback with `CUDA_VISIBLE_DEVICES=""` so CUDA backend `collect_imatrix` size-mismatch bugs cannot hijack CPU imatrix retries; added `IQ3_S` to `imatrix_required_quants` when imatrix is unavailable.
- **Rotation Safety Guard (`gguf_rotation.py`):**
  - Ignored multimodal vision/audio tower biases when inspecting text-decoder norm equivariance while explicitly blocking global rotation on non-equivariant residual readers (`ple.key_proj`, `ple.value_proj`, `indexer.index_qk_proj`, `hyper_connection_mixer`).
- **Evaluation, Split-GGUF & Colab Operations (`hf_evaluator.py`, `storage.py`, `server.py`, `cli.py`, `colab/generator.py`):**
  - Switched WikiText-2 Perplexity loading to namespaced `"Salesforce/wikitext"` with direct Parquet fallback and `CUDA_VISIBLE_DEVICES=""` CPU fallback.
  - Upgraded `gguf_has_tensor_name` to scan split-GGUF sibling shards (`-00001-of-` + `-00002-of-`) so `per_layer_token_embd=CPU` triggers automatically on split GGUFs.
  - Added `--gguf-pattern` / `GGUF_FILE_PATTERN` (and automatic `/blob/main/*.gguf` URL extraction) to prevent downloading hundreds of GB from multi-GGUF repositories during `eval-hf`.
  - Fixed `/tree/main` URL slug extraction via shared `extract_model_slug` helper and bumped `knapsack_version` to `"5.0.1"` so cached `v5.0.0` GGUFs rebuild cleanly while reusing cached source & AGD checkpoints.

## [5.0.0] - 2026-12-18 (Clean-Room GGUF Focus & Strict Data-Only Reporting)
### Removed
- Removed deprecated custom-loader experimental codecs, custom GPU kernel sources, non-standard block format extensions, external plugin adapters, `ninja` build dependency, and legacy custom-loader tests.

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
