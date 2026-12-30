# Changelog

All notable engineering changes to **UltronForge** are recorded here factually without unverified performance claims.

## [6.0.0] - 2026-12-30 (`ultronforge.lossless` — Bit-Exact BF16 `.culp v2.2`, Shared-LUT, 32 KB Static-SRAM Batched CUDA Kernel & Multi-Layer MoE Scheduler)
### Added
- **Bit-Exact Conditional ULP Lossless Codec (`src/ultronforge/lossless/culp2.py`):**
  - Implemented `.culp v2.2` (`CLP2` / `CLPA` archive) encoding exact `uint16` BF16 residuals conditioned on in-VRAM `GGML Q4_K` / `IQ4_NL` / `IQ4_XS` / `Q8_0` draft weights with `L_max = 11` packed `uint16[8][2048]` LUTs (exact `32,768` bytes fitting 48 KB static CUDA shared memory on all NVIDIA GPUs) and pure-integer logarithmic ULP bucketing (zero floating-point rounding divergence).
  - Added per-layer `Shared-LUT` codebook calibration (`fit_shared_layer_codebook`) and 4-byte-aligned multi-expert batch stream packing (`pack_batch_shared_streams`), plus out-of-core `.safetensors` archive packing (`pack_safetensors_to_culp2`) and bit-exact verification (`verify_culp2_archive`).
- **Native 32 KB Static-SRAM CUDA C++ Kernel (`src/ultronforge/lossless/cuda_kernel.py`):**
  - Added `ultron_culp2_kernel` JIT module (`decode_into` & 2D-grid `decode_batch_shared_lut`) using 512-thread CTAs (`__launch_bounds__(512, 2)`), aligned `uint32_t` `__ldg` + `__byte_perm` zero-loop refill, 5-cycle `__shfl_xor_sync` integer group-max reduction, and active-stream launches for dual-stream H2D/decode pipelining.
  - Silicon-verified on a 24 GB Ada datacenter GPU (`Qwen4-35B-A3B` & `OLMoE-1B-7B-0125-Instruct`): `7.32–7.50 bpw` (`-30.35%` vs real DFloat11, `+0.005 bpw` unseen-56 KL gap), `83.68 GB/s` single / `98.5–100.8 GB/s` batched CUDA decode, `2.08x` real dual-stream PCIe doubling (`25.63 GB/s` over `12.34 GB/s` bus), `5.54` exact BF16 tokens/verify pass (`100.00%` exact match vs `0.00%` standalone Q4_K), and `0` bit errors.
- **Multi-Layer MoE Speculative Scheduler (`src/ultronforge/lossless/scheduler.py`):**
  - Added data-driven `solve_concave_cache_knapsack`, `DecayingLfuLruLayerCache`, online `OptimalJStarController`, and exact greedy/stochastic `exact_verify_speculative_tokens`.
- **CLI Commands & Tests (`src/ultronforge/cli.py`, `tests/test_v60_lossless_culp2_and_scheduler.py`):**
  - Added `ultronforge pack-culp`, `ultronforge verify-culp`, and `ultronforge bench-lossless` while preserving 100% backward compatibility with all `v5.3.0` `UF-*` GGUF presets, evaluation suites, and serving commands.

## [5.3.0] - 2026-12-30 (Named Auto-Scaled Dynamic GGUF Presets `UF-*`)
### Added & Improved
- **Named UltronForge Dynamic GGUF Presets (`UF-*`) (`compress/gguf_knapsack.py`, `config.py`, `compress/quantize.py`, `core/estimator.py`, `runner.py`):**
  - Added 8 BPW-normalized, architecture-aware named dynamic GGUF presets (`UF-IQ2_XXS`, `UF-Q2_K_XL`, `UF-Q3_K_XL`, `UF-IQ4_XS`, `UF-Q4_K_XL`, `UF-Q5_K_XL`, `UF-Q6_K_XL`, `UF-Q8_K_XL`) producing 100% standard GGUF v3 files (`<ModelName>-UF-Q4_K_XL.gguf`) without requiring manual `--target-size-gb` calculation.
  - Wired per-role protection floors (`micro_critical` mHC/DeltaNet/PLE, routers, `lm_head`, embeddings, attention V/O & Q/K, shared experts, and `QK=32`-legal PLE tables) directly into `solve_knapsack_mixed_precision(..., preset_id=...)` with automatic imatrix-free fallback and underscore alias normalization (`uf_q4_k_xl` -> `UF-Q4_K_XL`).
  - Kept `ULTRON_GGUF_DYNAMIC` (for explicit `--target-size-gb`, `--target-bpw`, or `--tier vram_24gb_fit`) and all fixed `llama.cpp` GGUF presets intact.
- **CLI, Colab Notebooks & Studio UI (`cli.py`, `colab/generator.py`, `web/static/app.js`, `README.md`):**
  - Added `ultronforge presets` (Rich table + `--json` output) showing BPW, role protection floors, and projected sizes for 8B / 32B / 70B models.
  - Updated `runner.py` CLI default `--format` and Colab Cell 2 `OUTPUT_FORMAT` dropdown to expose all `UF-*` presets (default `UF-Q4_K_XL`), and added `UF-*` cards to the Studio UI format grid.

## [5.2.0] - 2026-12-28 (Uncapped Native Evaluation, Streaming SSE Dual-TTFT, Modelfile/Server Parity & IQ4_NL Refinement)
### Added & Improved
- **Uncapped Full-Mode Evaluation Engine (`eval/frontier_suite.py`, `eval/hf_evaluator.py`, `eval/compare.py`, `cli.py`, `hub/publisher.py`):**
  - Added universal `resolve_model_eval_params(...)` inspecting `generation_config.json`, `config.json`, `tokenizer_config.json`, and standalone GGUF metadata (`read_gguf_metadata`), auto-detecting thinking models and resolving native sampling parameters without artificial `max_tokens` (`512`–`2048`) or 65% `reasoning_budget_tokens` caps in default `--eval-mode full`.
  - Switched `build_openai_telemetry_client` to SSE streaming (`stream=True`, 600s read timeout) with dual TTFT (`ttft_ms` and `ttft_answer_ms`), separate `reasoning_content` / `<think>` vs final answer telemetry, staged HTTP 400/422 vendor-field stripping, and a repetition-loop safety abort guard (`loop_detected=True`).
  - Added VRAM-aware per-slot context & concurrency planning (`resolve_vram_aware_ctx_and_concurrency`), new CLI options (`--eval-mode`, `--thinking`, `--sampling`, `--max-tokens`, `--reasoning-budget`, `--ctx-size`, `--kv-cache`, `--api-model`, `--longctx-depths`), and truncation/config transparency tables in `eval_summary.json`, `ultronforge compare`, and HF README scorecards.
- **Native Ollama `Modelfile` & Server Parity (`compress/quantize.py`, `serve/server.py`, `runner.py`):**
  - Updated `generate_ollama_modelfile` to raise default `num_ctx` to `32768` (clamped to `max_position_embeddings`), emit native sampling `PARAMETER` directives from `generation_config.json`, and omit `TEMPLATE` on modern thinking/tool architectures so Ollama preserves embedded GGUF `tokenizer.chat_template`.
  - Updated `ChatCompletionRequest` / `CompletionRequest` in `server.py` to default `max_tokens=None`, forward `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `reasoning_effort`, `think`, and `chat_template_kwargs`, and preserve `reasoning_content` across JSON and SSE responses.
- **Compression Fidelity & Transparency (`compress/gguf_obc.py`, `gguf_brecq.py`, `gguf_jsd.py`, `gguf_stream_writer.py`, `gguf_knapsack.py`, `config.py`, `core/estimator.py`, `runner.py`):**
  - Added bit-exact `IQ4_NL` (`QK=32`, `KVALUES_IQ4NL`) pack/unpack, OBC, DCD, and scale self-distillation, registered across Fase 2 BRECQ, Fase 4 JSD, and Direct-GGUF streaming.
  - Replaced silent Fase 2 (`brecq_refiner`) and Fase 4 (`jsd_distillation`) exception catches with structured `{"enabled", "applied", "reason", "error", "patched_tensors", ...}` records persisted in `ultron_run_summary.json` and `ultron_manifest.json`.
  - Added the optional `vram_24gb_fit` compression tier (`~21.0 GB` target via `--tier vram_24gb_fit`) and synced Colab notebooks (`run_ultronforge_colab.ipynb`, `serve_ultronforge_colab.ipynb`).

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
