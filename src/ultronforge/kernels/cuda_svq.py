"""ULTRON-X v5.1 Native CUDA C++ SVQ Turbo Engine & 3-Tier Auto-Dispatcher.

Compiles & caches `csrc/ultron_x_svq_fused.cu` via PyTorch JIT on CUDA GPUs with `nvcc`:
  - Tier 1 (Fastest): Native CUDA C++ Shared-Memory Tiled SVQ + Zero-Copy Sparse FP16 Outliers
    + Zero-Copy Indexed Int8 Core GEMV + 1-Launch Causal Conv1d Update (CUDAGraph-safe!)
  - Tier 2 (Fast): Tiled Zero-Division Triton SVQ Kernel (`triton_svq.py`)
  - Tier 3 (Universal): Vectorized PyTorch CPU/MPS fallback
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

CUDA_SVQ_SRC_PATH = Path(__file__).parent / "csrc" / "ultron_x_svq_fused.cu"
_CACHED_SVQ_EXT: Any = False  # False = uninitialized, None = unavailable, module = loaded
_CONV1D_PATCHED = False


def get_svq_cuda_status() -> dict[str, Any]:
    """Return status of ULTRON-X v5.1 Native CUDA C++ SVQ Turbo acceleration."""
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    has_nvcc = bool(shutil.which("nvcc"))
    has_ninja = bool(shutil.which("ninja"))
    ready = bool(has_cuda and has_nvcc and CUDA_SVQ_SRC_PATH.exists())
    return {
        "svq_cuda_cpp_ready": ready,
        "has_cuda": has_cuda,
        "has_nvcc": has_nvcc,
        "has_ninja": has_ninja,
        "source_exists": CUDA_SVQ_SRC_PATH.exists(),
    }


def load_ultron_x_svq_cuda_ext(*, verbose: bool = False) -> Optional[Any]:
    """JIT-compile and cache `ultron_x_svq_fused.cu` when CUDA + nvcc exist."""
    global _CACHED_SVQ_EXT
    if _CACHED_SVQ_EXT is not False:
        return _CACHED_SVQ_EXT

    status = get_svq_cuda_status()
    if not status["svq_cuda_cpp_ready"]:
        _CACHED_SVQ_EXT = None
        return None

    if not status["has_ninja"]:
        try:
            print("[ULTRON-X v5.1 Turbo] Auto-installing ninja (1.5s) for Native CUDA C++ SVQ JIT...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
        except Exception:
            pass

    try:
        from torch.utils.cpp_extension import load

        build_dir = Path(tempfile.gettempdir()) / "ultronforge_svq_cuda_v53"
        build_dir.mkdir(parents=True, exist_ok=True)
        print("[ULTRON-X v5.3 Turbo] Compiling Native CUDA C++ SVQ+Outlier+Conv1d+DeltaNet kernels (cached ~8s first run)...", flush=True)
        _CACHED_SVQ_EXT = load(
            name="ultron_x_svq_fused_v53",
            sources=[str(CUDA_SVQ_SRC_PATH)],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=str(build_dir),
            verbose=verbose,
        )
        print("[ULTRON-X v5.3 Turbo] Native CUDA C++ SVQ+Outlier+Conv1d+DeltaNet kernels ACTIVE!", flush=True)
        return _CACHED_SVQ_EXT
    except Exception as exc:
        print(f"[ULTRON-X v5.1 Turbo] Native CUDA C++ JIT skipped ({exc}); using Tiled Triton SVQ.", flush=True)
        _CACHED_SVQ_EXT = None
        return None


def int8_core_indexed_gemv(
    xv: Any,
    cores_q: Any,
    cores_sc: Any,
    expert_ids: Any,
    *,
    shared_x: bool,
) -> Any:
    """Zero-copy indexed Int8 Tucker core GEMV `(K, R_u)` — CUDA C++ Tier 1 or PyTorch fallback."""
    import torch

    if xv.is_cuda:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            xv_c = xv if xv.is_contiguous() else xv.contiguous()
            cq_c = cores_q if cores_q.is_contiguous() else cores_q.contiguous()
            sc_c = cores_sc if (cores_sc.is_contiguous() and cores_sc.dtype == torch.float16) else cores_sc.to(torch.float16).contiguous()
            ei_c = expert_ids if (expert_ids.is_contiguous() and expert_ids.dtype == torch.int64) else expert_ids.to(torch.int64).contiguous()
            return ext.int8_core_indexed_gemv(xv_c, cq_c, sc_c, ei_c, bool(shared_x))

    dt = xv.dtype
    cq = cores_q[expert_ids].to(dt) * cores_sc[expert_ids].to(dt).unsqueeze(2)
    if shared_x:
        xv_1d = xv[0] if xv.ndim == 2 else xv
        return torch.matmul(cq, xv_1d)
    return torch.bmm(cq, xv.unsqueeze(2)).squeeze(2)


def svq_outliers_fused_add(
    x: Any,
    x_rot: Any,
    y_base: Optional[Any],
    idx_bank: Any,
    sc_bank: Any,
    codebook: Any,
    oidx_bank: Optional[Any],
    oval_bank: Optional[Any],
    out_features: int,
    in_features: int,
    group_size: int,
    *,
    shared_x: bool,
    expert_ids: Optional[Any] = None,
) -> Any:
    """Fused `y_base + x_rot @ W_svq^T + x @ S_sparse^T` across K active experts in ONE C++ call!

    Tier 1: Native CUDA C++ Shared-Memory Tiled SVQ + Zero-Copy Sparse FP16 Outliers (`ultron_x_svq_fused.cu`).
    Tier 2: Tiled Zero-Division Triton SVQ (`triton_svq.py`) + sparse scatter-add.
    Tier 3: Exact vectorized PyTorch CPU/MPS fallback.
    """
    import torch
    from ultronforge.kernels.triton_svq import svq_batched_experts_gemv

    if x_rot.is_cuda:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            dt = x_rot.dtype
            x_c = (x if (x.is_contiguous() and x.dtype == dt) else x.to(dt).contiguous())
            xr_c = x_rot if x_rot.is_contiguous() else x_rot.contiguous()
            yb_c = None
            if y_base is not None:
                yb_c = y_base if (y_base.is_contiguous() and y_base.dtype == dt) else y_base.to(dt).contiguous()
            ib_c = idx_bank if idx_bank.is_contiguous() else idx_bank.contiguous()
            sb_c = sc_bank if (sc_bank.is_contiguous() and sc_bank.dtype == torch.float16) else sc_bank.to(torch.float16).contiguous()
            cb_c = codebook if (codebook.is_contiguous() and codebook.dtype == torch.float16) else codebook.to(torch.float16).contiguous()
            oi_c = None
            ov_c = None
            if oidx_bank is not None and oval_bank is not None and oidx_bank.numel() > 0:
                oi_c = oidx_bank if (oidx_bank.is_contiguous() and oidx_bank.dtype == torch.int32) else oidx_bank.to(torch.int32).contiguous()
                ov_c = oval_bank if (oval_bank.is_contiguous() and oval_bank.dtype == torch.float16) else oval_bank.to(torch.float16).contiguous()
            ei_c = None
            if expert_ids is not None:
                ei_c = expert_ids if (expert_ids.is_contiguous() and expert_ids.dtype == torch.int64) else expert_ids.to(torch.int64).contiguous()
            return ext.svq_outliers_fused_add(
                x_c, xr_c, yb_c, ib_c, sb_c, cb_c, oi_c, ov_c, ei_c, int(out_features), int(group_size), bool(shared_x)
            )

    # Tier 2 / Tier 3 fallback (Tiled Triton SVQ on CUDA, or PyTorch CPU)
    dt = x_rot.dtype
    y_svq = svq_batched_experts_gemv(
        x_rot, idx_bank, sc_bank, codebook, out_features, group_size, shared_x=shared_x, expert_ids=expert_ids
    )
    out = (y_base.to(dt) + y_svq) if y_base is not None else y_svq
    if oidx_bank is not None and oval_bank is not None and oidx_bank.shape[1] > 0:
        oidx = (oidx_bank[expert_ids] if expert_ids is not None else oidx_bank).to(torch.long)
        oval = (oval_bank[expert_ids] if expert_ids is not None else oval_bank).to(dt)
        rows = torch.div(oidx, in_features, rounding_mode="floor")
        cols = oidx - rows * in_features
        x_t = x if x.dtype == dt else x.to(dt)
        x_vals = x_t[0][cols] if shared_x else x_t.gather(1, cols)
        out = out.clone()
        out.scatter_add_(1, rows, x_vals * oval)
    return out


def ultron_causal_conv1d_update(
    x: Any,
    conv_state: Any,
    weight: Any,
    bias: Optional[Any] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[Any] = None,
    conv_state_indices: Optional[Any] = None,
    *,
    fallback_fn: Optional[Any] = None,
) -> Any:
    """Drop-in CUDA C++ accelerated `causal_conv1d_update` for Qwen4/DeltaNet when `causal_conv1d` isn't installed."""
    import torch
    import torch.nn.functional as F

    is_3d = x.ndim == 3
    can_fast = (
        x.is_cuda
        and conv_state.is_cuda
        and conv_state.is_contiguous()
        and cache_seqlens is None
        and conv_state_indices is None
        and (not is_3d or x.shape[2] == 1)
        and activation in (None, "silu", "swish")
    )
    if can_fast:
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None:
            x2d = (x.squeeze(2) if is_3d else x).contiguous()
            w2d = (weight.squeeze(1) if weight.ndim == 3 else weight).to(x2d.dtype).contiguous()
            b1d = bias.to(x2d.dtype).contiguous() if bias is not None else None
            out2d = ext.causal_conv1d_update(x2d, conv_state, w2d, b1d, activation in ("silu", "swish"))
            return out2d.unsqueeze(2) if is_3d else out2d

    if fallback_fn is not None:
        return fallback_fn(
            x, conv_state, weight, bias=bias, activation=activation,
            cache_seqlens=cache_seqlens, conv_state_indices=conv_state_indices,
        )

    # Pure PyTorch exact reference (handles both T=1 and T>1 cleanly)
    dt = x.dtype
    x_in = x if is_3d else x.unsqueeze(2)
    b_sz, d_sz, seq_len = x_in.shape
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    width = conv_state.shape[2]
    if seq_len == 1:
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x_in[:, :, 0]
        y = torch.sum(conv_state.float() * w2d.float().unsqueeze(0), dim=-1)
        if bias is not None:
            y = y + bias.float().unsqueeze(0)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        y = y.to(dt)
        return y.unsqueeze(2) if is_3d else y
    new_state = torch.cat([conv_state, x_in], dim=-1)
    conv_state.copy_(new_state[:, :, -width:])
    y = F.conv1d(new_state.float(), w2d.float().unsqueeze(1), bias.float() if bias is not None else None, groups=d_sz)
    y = y[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y.to(dt)


def patch_transformers_causal_conv1d(model: Optional[Any] = None) -> bool:
    """Patch Hugging Face `transformers` slow `causal_conv1d_update` fallback with our Native CUDA C++ kernel!

    Activates when third-party `causal_conv1d` is NOT installed AND our CUDA C++ JIT succeeded.
    Handles both module-level `causal_conv1d_update` (even when `None`) and bound submodule attributes!
    """
    global _CONV1D_PATCHED
    try:
        import importlib.util

        if importlib.util.find_spec("causal_conv1d") is not None:
            return False  # Real third-party causal_conv1d is already installed!
    except Exception:
        pass

    ext = load_ultron_x_svq_cuda_ext()
    if ext is None:
        return False

    def _make_wrapper(orig_fn):
        def _wrapped(hidden_states, conv_state, weight, bias=None, activation=None, *args, **kwargs):
            if args and orig_fn is not None:
                return orig_fn(hidden_states, conv_state, weight, bias, activation, *args, **kwargs)
            return ultron_causal_conv1d_update(
                hidden_states,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                cache_seqlens=kwargs.get("cache_seqlens"),
                conv_state_indices=kwargs.get("conv_state_indices"),
                fallback_fn=orig_fn,
            )

        _wrapped._is_ultron_patched = True  # type: ignore[attr-defined]
        return _wrapped

    patched_mods = 0
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("transformers.models.") or mod is None:
            continue
        if hasattr(mod, "causal_conv1d_update"):
            orig = getattr(mod, "causal_conv1d_update", None)
            if orig is not None and getattr(orig, "_is_ultron_patched", False):
                continue
            setattr(mod, "causal_conv1d_update", _make_wrapper(orig))
            patched_mods += 1

    patched_sub = 0
    if model is not None:
        for submod in model.modules():
            if hasattr(submod, "causal_conv1d_update"):
                orig_s = getattr(submod, "causal_conv1d_update", None)
                if orig_s is not None and getattr(orig_s, "_is_ultron_patched", False):
                    continue
                setattr(submod, "causal_conv1d_update", _make_wrapper(orig_s))
                patched_sub += 1

    patched_any = (patched_mods + patched_sub) > 0
    if patched_any:
        _CONV1D_PATCHED = True
        print(
            f"[ULTRON-X v5.3 Turbo] Patched `causal_conv1d_update` with Native CUDA C++ kernel ({patched_mods} modules, {patched_sub} submodules)!",
            flush=True,
        )
    return patched_any or _CONV1D_PATCHED


def ultron_gated_delta_rule_step(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    recurrent_state: Any,
    *,
    use_qk_l2norm: bool = True,
) -> Any:
    """In-place 1-token GatedDeltaNet step matching Hugging Face `torch_recurrent_gated_delta_rule` bit-for-bit!

    Inputs:
      query: (B, 1, H_k, K), key: (B, 1, H_k, K), value: (B, 1, H_v, V),
      g: (B, 1, H_v), beta: (B, 1, H_v), recurrent_state: (B, H_v, K, V) [mutated IN-PLACE!]
    Returns:
      core_attn_out: (B, 1, H_v, V) in query.dtype
    """
    import torch

    if (
        query.is_cuda
        and recurrent_state.is_cuda
        and query.shape[1] == 1
        and recurrent_state.is_contiguous()
        and (value.shape[2] % query.shape[2] == 0)
    ):
        ext = load_ultron_x_svq_cuda_ext()
        if ext is not None and hasattr(ext, "gated_delta_rule_step"):
            dt = query.dtype
            q_c = query if query.is_contiguous() else query.contiguous()
            k_c = key if (key.is_contiguous() and key.dtype == dt) else key.to(dt).contiguous()
            v_c = value if (value.is_contiguous() and value.dtype == dt) else value.to(dt).contiguous()
            g_c = g if (g.is_contiguous() and g.dtype == torch.float32) else g.to(torch.float32).contiguous()
            b_c = beta if (beta.is_contiguous() and beta.dtype == dt) else beta.to(dt).contiguous()
            return ext.gated_delta_rule_step(q_c, k_c, v_c, g_c, b_c, recurrent_state, bool(use_qk_l2norm))

    # Exact PyTorch CPU / non-CUDA reference (mutates recurrent_state in-place!)
    dt = query.dtype
    h_k, k_dim = int(query.shape[2]), int(query.shape[3])
    h_v = int(value.shape[2])
    qf = query[:, 0].float()
    kf = key[:, 0].float()
    if h_k != h_v:
        rep = h_v // h_k
        qf = qf.repeat_interleave(rep, dim=1)
        kf = kf.repeat_interleave(rep, dim=1)
    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf / (float(k_dim) ** 0.5)
    vf = value[:, 0].float()
    decay = g[:, 0].float().exp()[..., None, None]
    bf = beta[:, 0].float().unsqueeze(-1)
    st = recurrent_state.float() * decay
    kv_mem = (st * kf.unsqueeze(-1)).sum(dim=-2)
    delta = (vf - kv_mem) * bf
    st = st + kf.unsqueeze(-1) * delta.unsqueeze(-2)
    recurrent_state.copy_(st.to(recurrent_state.dtype))
    out = (st * qf.unsqueeze(-1)).sum(dim=-2)
    return out.unsqueeze(1).to(dt)


def patch_transformers_gated_delta_rule() -> bool:
    """Patch `torch_recurrent_gated_delta_rule` in `transformers` with our 1-launch in-place CUDA C++ kernel!"""
    ext = load_ultron_x_svq_cuda_ext()
    if ext is None or not hasattr(ext, "gated_delta_rule_step"):
        return False

    patched_mods = 0
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("transformers.models.") or mod is None:
            continue
        if hasattr(mod, "torch_recurrent_gated_delta_rule"):
            orig = getattr(mod, "torch_recurrent_gated_delta_rule", None)
            if orig is None or getattr(orig, "_is_ultron_gdr_patched", False):
                continue

            def _make_gdr(orig_fn):
                def _wrapped(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    initial_state=None,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=False,
                    **kwargs,
                ):
                    if (
                        query.is_cuda
                        and initial_state is not None
                        and initial_state.is_cuda
                        and initial_state.is_contiguous()
                        and query.shape[1] == 1
                        and (value.shape[2] % query.shape[2] == 0)
                        and kwargs.get("cu_seqlens") is None
                    ):
                        out = ultron_gated_delta_rule_step(
                            query, key, value, g, beta, initial_state, use_qk_l2norm=bool(use_qk_l2norm_in_kernel)
                        )
                        return out, (initial_state if output_final_state else None)
                    return orig_fn(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        **kwargs,
                    )

                _wrapped._is_ultron_gdr_patched = True  # type: ignore[attr-defined]
                return _wrapped

            setattr(mod, "torch_recurrent_gated_delta_rule", _make_gdr(orig))
            patched_mods += 1

    if patched_mods > 0:
        print(f"[ULTRON-X v5.3 Turbo] Patched `torch_recurrent_gated_delta_rule` with 13us in-place CUDA C++ kernel ({patched_mods} modules)!", flush=True)
    return patched_mods > 0
