"""End-to-End Hugging Face Repository Evaluator & Auto-Publisher (GGUF + Transformers Safetensors).

Given ANY Hugging Face Repo URL/ID or local directory/GGUF file:
  1. Crash-resumably downloads the artifact (if remote) and auto-detects `.gguf` vs `transformers` safetensors.
  2. Launches the appropriate high-speed inference backend (`ManagedLlamaServer` with `/health` gate for GGUF,
     or local OpenAI FastAPI server for HF safetensors) — or connects directly to `--api-url`.
  3. Runs the 9-Suite Benchmark (MMLU-Pro, MMLU, GSM8K, MATH-500, GPQA Diamond,
     HumanEval+, LiveCodeBench, IFEval, BBH+LongCtx+ToolCall) with concurrent workers and crash-safe JSONL resume.
  4. Optionally computes WikiText-2 Perplexity via `llama-perplexity` for GGUF artifacts.
  5. Renders `benchmarks/ultron_scorecard.svg`, saves `eval_summary.json` & `eval_details.jsonl`,
     and when `--publish-to-hf` is enabled, updates the Hugging Face repo's `README.md`
     with `model-index:` YAML metadata (including profile & sample counts) and the SVG chart.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ultronforge.eval.frontier_suite import (
    FRONTIER_SUITE_CATALOG,
    run_frontier_benchmark_suite,
    run_lm_eval_harness_bridge,
)
from ultronforge.hub.publisher import publish_benchmark_results_to_hf
from ultronforge.serve.server import (
    ManagedLlamaServer,
    build_torch_backend,
    create_openai_app,
    ensure_llama_cpp_binaries,
    ensure_local_model_dir,
    find_gguf_file,
    get_gpu_telemetry,
    normalize_hf_target,
    wait_for_server_health,
)


def _compute_artifact_fingerprint(gguf_file: Optional[Path], local_dir: Path) -> str:
    """Compute a <2 ms binary fingerprint (size + head/tail 64 KiB sha256) so new GGUF uploads reset stale eval caches."""
    target = gguf_file if (gguf_file is not None and gguf_file.is_file()) else None
    if target is None:
        sfs = sorted(local_dir.glob("*.safetensors")) if local_dir.is_dir() else []
        target = sfs[0] if sfs else None
    if target is None or not target.is_file():
        return "unknown"
    sz = target.stat().st_size
    h = hashlib.sha256()
    h.update(str(sz).encode("ascii"))
    try:
        with target.open("rb") as fh:
            h.update(fh.read(65536))
            if sz > 65536:
                fh.seek(max(0, sz - 65536))
                h.update(fh.read(65536))
    except OSError:
        pass
    return f"{sz}_{h.hexdigest()[:12]}"


def _sync_eval_resume_fingerprint(out_dir: Path, fingerprint: str) -> None:
    """Reset stale `eval_details.jsonl` automatically when a re-compressed/updated artifact is benchmarked."""
    fp_file = out_dir / "eval_artifact_fingerprint.txt"
    jsonl_p = out_dir / "eval_details.jsonl"
    prev = fp_file.read_text(encoding="utf-8").strip() if fp_file.exists() else ""
    if prev != fingerprint and jsonl_p.exists():
        print(
            f"[Eval-HF] Detected new/updated model artifact ({prev[:16] or 'legacy'} -> {fingerprint[:16]}) -> "
            "clearing stale eval_details.jsonl for a clean fresh benchmark!",
            flush=True,
        )
        try:
            jsonl_p.unlink()
        except OSError:
            pass
    fp_file.write_text(fingerprint, encoding="utf-8")


def _compute_artifact_size_gb(path: Path, gguf_file: Optional[Path]) -> float:
    if gguf_file is not None and gguf_file.exists():
        # Include split shards if this is a split GGUF (-00001-of-...)
        if "-00001-of-" in gguf_file.name.lower():
            prefix = gguf_file.name.lower().split("-00001-of-")[0]
            total = sum(
                f.stat().st_size
                for f in gguf_file.parent.glob("*.gguf")
                if f.name.lower().startswith(prefix)
            )
            return round(total / (1024.0**3), 3)
        return round(gguf_file.stat().st_size / (1024.0**3), 3)
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*.safetensors"))
        if total == 0:
            total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / (1024.0**3), 3)
    return 0.0


def measure_gguf_wikitext2_ppl(
    gguf_file: Path,
    *,
    ctx_size: int = 512,
    chunks: int = 32,
    hf_token: Optional[str] = None,
) -> Optional[float]:
    """Measure WikiText-2 Perplexity on a GGUF file using `llama-perplexity` (returns None if unavailable)."""
    try:
        bins = ensure_llama_cpp_binaries(("llama-perplexity",))
        ppl_bin = bins["llama-perplexity"]
    except Exception as exc:
        print(f"[Eval:PPL] Skipping llama-perplexity (binary unavailable: {exc})", flush=True)
        return None

    wiki_txt = ""
    tok_use = hf_token or os.environ.get("HF_TOKEN")
    last_exc: Optional[Exception] = None
    try:
        from datasets import load_dataset

        for ds_id in ("Salesforce/wikitext", "wikitext"):
            try:
                ds = load_dataset(ds_id, "wikitext-2-raw-v1", split="test", token=tok_use)
                wiki_txt = "\n\n".join(str(x["text"]) for x in ds if str(x.get("text", "")).strip())[:160_000]
                if len(wiki_txt) >= 2000:
                    break
            except Exception as exc_inner:
                last_exc = exc_inner
        if len(wiki_txt) < 2000:
            # Direct parquet fallback immune to HF dataset-script/URI changes
            from huggingface_hub import hf_hub_download

            pq = hf_hub_download(
                repo_id="Salesforce/wikitext",
                filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
                repo_type="dataset",
                token=tok_use,
            )
            ds = load_dataset("parquet", data_files=pq, split="train")
            wiki_txt = "\n\n".join(str(x["text"]) for x in ds if str(x.get("text", "")).strip())[:160_000]
    except Exception as exc:
        last_exc = exc
    if len(wiki_txt) < 2000:
        print(f"[Eval:PPL] Could not load WikiText-2 dataset ({last_exc}); skipping PPL measurement.", flush=True)
        return None

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(wiki_txt)
        corpus_path = tf.name
    try:
        from ultronforge.core.storage import gguf_has_tensor_name

        has_ple = gguf_has_tensor_name(gguf_file, "per_layer_token_embd")

        def _run_ppl(ngl_val: int, chunks_val: int) -> tuple[int, str]:
            cmd = [
                ppl_bin,
                "-m",
                str(gguf_file),
                "-f",
                corpus_path,
                "-c",
                str(ctx_size),
                "-b",
                str(min(ctx_size, 512)),
                "--chunks",
                str(chunks_val),
                "-ngl",
                str(ngl_val),
            ]
            if ngl_val > 0:
                cmd.extend(["-fa", "on"])
            if has_ple:
                cmd.extend(["-ot", "per_layer_token_embd=CPU"])
            run_env = os.environ.copy()
            if ngl_val == 0:
                run_env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False, env=run_env)
            return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")

        def _parse_ppl(out_text: str) -> Optional[float]:
            m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", out_text)
            if m:
                return round(float(m.group(1)), 4)
            matches = re.findall(r"\[(\d+)\]([0-9]+(?:\.[0-9]+)?)", out_text)
            if matches:
                return round(float(matches[-1][1]), 4)
            return None

        print(f"[Eval:PPL] Measuring WikiText-2 Perplexity ({chunks} chunks, ctx={ctx_size})...", flush=True)
        rc, out_all = _run_ppl(99, chunks)
        val = _parse_ppl(out_all)
        if val is not None:
            print(f"[Eval:PPL] WikiText-2 Perplexity = {val}", flush=True)
            return val
        tail_err = " | ".join(ln.strip() for ln in out_all.splitlines()[-5:] if ln.strip())
        print(f"[Eval:PPL] GPU perplexity attempt failed (rc={rc}: {tail_err[:240]}); retrying safely on CPU (-ngl 0)...", flush=True)
        rc2, out2 = _run_ppl(0, min(chunks, 16))
        val2 = _parse_ppl(out2)
        if val2 is not None:
            print(f"[Eval:PPL] WikiText-2 Perplexity (CPU) = {val2}", flush=True)
            return val2
        tail_err2 = " | ".join(ln.strip() for ln in out2.splitlines()[-5:] if ln.strip())
        print(f"[Eval:PPL] Perplexity unavailable (rc={rc2}: {tail_err2[:240]}).", flush=True)
        return None
    except Exception as exc:
        print(f"[Eval:PPL] Perplexity measurement failed cleanly: {exc}", flush=True)
        return None
    finally:
        try:
            os.unlink(corpus_path)
        except OSError:
            pass


def evaluate_hf_repo(
    model_repo_or_path: str | Path,
    *,
    profile: str = "standard",
    suites: Optional[list[str]] = None,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    publish_to_hf: bool = False,
    resume_dir: Optional[str | Path] = None,
    concurrency: int = 4,
    ctx_size: int = 8192,
    port: int = 8091,
    measure_ppl: bool = True,
    backend: str = "native",
    trust_remote_code: bool = False,
    hf_token: Optional[str] = None,
    offline_fixtures: bool = False,
    base_scores: Optional[dict[str, float]] = None,
    local_artifact_override: Optional[str | Path] = None,
    gguf_pattern: Optional[str] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Download, boot, benchmark across 9 frontier suites, and optionally auto-update the HF Repo README.md!"""
    raw_target = str(model_repo_or_path).strip()
    eff_pattern = (gguf_pattern or "").strip() or None
    if eff_pattern is None:
        # Auto-extract specific GGUF filename/prefix if user pasted a direct HF `/blob/<rev>/...gguf` URL!
        m_blob = re.match(
            r"^https?://(?:www\.)?huggingface\.co/[^/?#]+/[^/?#]+/(?:blob|resolve)/[^/?#]+/(.+\.gguf)$",
            raw_target,
            flags=re.IGNORECASE,
        )
        if m_blob:
            blob_file = m_blob.group(1)
            m_sp = re.search(r"-\d{5}-of-\d{5}\.gguf$", blob_file, flags=re.IGNORECASE)
            eff_pattern = (blob_file[: m_sp.start()] + "-*.gguf") if m_sp else blob_file

    norm_id = normalize_hf_target(raw_target)
    is_remote_hf = not Path(norm_id).exists() and "/" in norm_id
    slug = norm_id.replace("/", "__").replace("\\", "_").replace(":", "_")
    if eff_pattern:
        pat_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", eff_pattern).strip("._-")[:48]
        slug = f"{slug}__{pat_tag}" if pat_tag else slug

    if resume_dir is not None:
        out_dir = Path(resume_dir)
    elif Path("/content/drive/MyDrive").exists():
        out_dir = Path("/content/drive/MyDrive/UltronForge_EvalResults") / f"{slug}_{profile}"
    else:
        out_dir = Path("runs") / "frontier_evals" / f"{slug}_{profile}"
    out_dir.mkdir(parents=True, exist_ok=True)

    active_suites = suites or list(FRONTIER_SUITE_CATALOG.keys())
    is_gguf = False
    artifact_size_gb = 0.0
    ppl_val: Optional[float] = None

    if api_url:
        hw = get_gpu_telemetry()
        extra_tel = {**hw, "artifact_size_gb": 0.0, "wikitext2_ppl": None, "eval_backend": backend}
        if backend == "lm-eval":
            return run_lm_eval_harness_bridge(api_base_url=api_url, model_id=norm_id, output_dir=out_dir)
        report = run_frontier_benchmark_suite(
            model_id=norm_id,
            api_base_url=api_url,
            api_key=api_key,
            profile=profile,
            suites=active_suites,
            concurrency=concurrency,
            resume_dir=out_dir,
            offline_fixtures=offline_fixtures,
            hf_token=hf_token,
            extra_telemetry=extra_tel,
            seed=seed,
        )
    else:
        if local_artifact_override is not None and Path(local_artifact_override).exists():
            local_dir = Path(local_artifact_override)
            print(f"[Eval-HF] Reusing freshly compressed local artifact -> {local_dir} (0 GB re-download!)", flush=True)
        else:
            allow_pats = None
            if eff_pattern:
                # Accept either a glob (`*UD-Q3_K_XL*.gguf`) or a concise token (`UD-Q3_K_XL`)
                pat_glob = eff_pattern if ("*" in eff_pattern or eff_pattern.lower().endswith(".gguf")) else f"*{eff_pattern}*.gguf"
                allow_pats = [pat_glob]
            local_dir = ensure_local_model_dir(norm_id, hf_token=hf_token, allow_patterns=allow_pats)
        gguf_file = find_gguf_file(local_dir)
        is_gguf = gguf_file is not None
        artifact_size_gb = _compute_artifact_size_gb(local_dir, gguf_file)
        _sync_eval_resume_fingerprint(out_dir, _compute_artifact_fingerprint(gguf_file, local_dir))

        if gguf_file is not None:
            print(f"[Eval-HF] Detected GGUF artifact: {gguf_file.name} ({artifact_size_gb:.2f} GB)", flush=True)
            # In llama-server, `-c` is TOTAL KV-cache shared across `--parallel` slots!
            # Ensure every concurrent slot gets at least 4,096 tokens (prevents HTTP 400 on LongCtx/MATH-500!)
            par_slots = max(1, int(concurrency))
            total_server_ctx = max(int(ctx_size), 4096 * par_slots)
            with ManagedLlamaServer(
                gguf_file,
                host="127.0.0.1",
                port=port,
                ctx_size=total_server_ctx,
                n_gpu_layers=99,
                parallel=par_slots,
                flash_attn=True,
                jinja=True,
                metrics=True,
                echo_logs=False,
            ) as srv:
                hw = get_gpu_telemetry()
                extra_tel = {
                    **hw,
                    "artifact_size_gb": artifact_size_gb,
                    "artifact_file": gguf_file.name,
                    "artifact_format": "GGUF",
                    "wikitext2_ppl": None,
                    "eval_backend": backend,
                }
                if backend == "lm-eval":
                    report = run_lm_eval_harness_bridge(api_base_url=srv.base_url, model_id=norm_id, output_dir=out_dir)
                else:
                    report = run_frontier_benchmark_suite(
                        model_id=norm_id,
                        api_base_url=srv.base_url,
                        profile=profile,
                        suites=active_suites,
                        concurrency=concurrency,
                        resume_dir=out_dir,
                        offline_fixtures=offline_fixtures,
                        hf_token=hf_token,
                        extra_telemetry=extra_tel,
                        seed=seed,
                    )

            # After llama-server frees VRAM, optionally run exact WikiText-2 Perplexity
            if measure_ppl and not offline_fixtures and backend == "native":
                ppl_val = measure_gguf_wikitext2_ppl(gguf_file, hf_token=hf_token)
                if ppl_val is not None:
                    report["telemetry"]["wikitext2_ppl"] = ppl_val
                    # Re-write summary JSON & SVG with WikiText-2 PPL included!
                    from ultronforge.eval.frontier_suite import render_enterprise_scorecard_svg
                    import json

                    (out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    (out_dir / "ultron_scorecard.svg").write_text(render_enterprise_scorecard_svg(report), encoding="utf-8")
        else:
            import uvicorn

            print(f"[Eval-HF] Detected Safetensors checkpoint: {local_dir} ({artifact_size_gb:.2f} GB)", flush=True)
            tb = build_torch_backend(
                local_dir,
                model_alias=norm_id,
                trust_remote_code=trust_remote_code,
                low_vram=True,
                hf_token=hf_token,
            )
            api_app = create_openai_app(tb)
            uv_cfg = uvicorn.Config(api_app, host="127.0.0.1", port=port, log_level="warning")
            uv_srv = uvicorn.Server(uv_cfg)
            uv_srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            th = threading.Thread(target=uv_srv.run, daemon=True)
            th.start()
            try:
                wait_for_server_health(f"http://127.0.0.1:{port}", timeout_sec=60.0)
                hw = get_gpu_telemetry()
                extra_tel = {
                    **hw,
                    "artifact_size_gb": artifact_size_gb,
                    "artifact_format": "Safetensors",
                    "wikitext2_ppl": None,
                    "eval_backend": backend,
                }
                if backend == "lm-eval":
                    report = run_lm_eval_harness_bridge(
                        api_base_url=f"http://127.0.0.1:{port}/v1",
                        model_id=norm_id,
                        output_dir=out_dir,
                    )
                else:
                    report = run_frontier_benchmark_suite(
                        model_id=norm_id,
                        api_base_url=f"http://127.0.0.1:{port}/v1",
                        profile=profile,
                        suites=active_suites,
                        concurrency=1,  # PyTorch single-process backend serializes generation safely
                        resume_dir=out_dir,
                        offline_fixtures=offline_fixtures,
                        hf_token=hf_token,
                        extra_telemetry=extra_tel,
                        seed=seed,
                    )
            finally:
                uv_srv.should_exit = True
                th.join(timeout=8.0)

    if publish_to_hf and is_remote_hf and backend == "native":
        pub_info = publish_benchmark_results_to_hf(
            norm_id,
            report,
            out_dir,
            hf_token=hf_token,
            is_gguf=is_gguf,
            base_scores=base_scores,
        )
        report["hf_publish"] = pub_info

    return report
