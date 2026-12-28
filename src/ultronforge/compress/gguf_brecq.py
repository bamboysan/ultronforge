"""HYPERION-GGUF Fase 2 — Coupled BRECQ Block Reconstruction & Automatic Post-Quantize In-Place GGUF v3 Refiner.

Elevates native `llama.cpp` / Ollama `.gguf` quantization beyond independent layer-by-layer heuristics by:
  1. **Coupled Attention Reconstruction (`Q/K/V -> O`)**: Quantizes `q/k/v_proj` via Cholesky OBC + Exact DCD +
     Scale Self-Distillation, computes the *actual quantized* attention context `A_hat`, solves the ridge-compensated
     target `W_o*` absorbing upstream `Q/K/V` error, and quantizes `o_proj` directly against clean teacher output `Y_attn`!
  2. **Coupled SwiGLU Reconstruction (`Gate + Up -> Down`)**: Quantizes `gate/up_proj`, computes actual quantized
     hidden activation `H_mid_hat = SiLU(X W_gate_hat^T) * (X W_up_hat^T)`, solves ridge-compensated `W_down*`, and
     quantizes `down_proj` directly against clean teacher output `Y_mlp`!
  3. **Automatic Post-Quantize In-Place GGUF v3 Refiner (`refine_gguf_inplace_from_checkpoint`)**:
     Streams layer-by-layer (`O(1 layer)` peak RAM!) through any `.gguf` produced by `llama-quantize`, refines
     all `Q2_K`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q6_K`, and `Q8_0` blocks via Coupled BRECQ + OBC + DCD + Scale Self-Distillation,
     strictly checks that every patch lowers calibration MSE vs existing `.gguf` bytes, and patches winning binary
     blocks **directly in-place** with **0 extra bytes & 0% runtime overhead in unmodified Ollama**!
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path
from typing import Any, Optional

from ultronforge.compress.gguf_knapsack import hf_key_to_gguf_name
from ultronforge.compress.gguf_obc import (
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    inspect_gguf_tensors,
    pack_ggml_tensor,
    patch_gguf_tensors_inplace,
    quantize_obc_ggml,
    unpack_ggml_tensor,
)
from ultronforge.core.storage import verify_gguf_file

SUPPORTED_REFINER_ID_TO_NAME: dict[int, str] = {
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_Q2_K: "Q2_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_IQ4_NL: "IQ4_NL",
    GGML_TYPE_IQ4_XS: "IQ4_XS",
}

_BLOCK_SIZE_BY_NAME: dict[str, int] = {
    "Q8_0": 32,
    "Q6_K": 256,
    "Q2_K": 256,
    "Q4_K": 256,
    "IQ4_NL": 32,
    "IQ4_XS": 256,
}


def _ridge_compensate_target(
    x_hat: Any,
    y_clean: Any,
    w_orig: Any,
    *,
    damp_ratio: float = 0.02,
) -> Any:
    """Solve `W* = argmin_W ||X_hat W^T - Y_clean||_F^2 + lambda ||W - W_orig||_F^2` via Cholesky solve.

    Absorbs upstream quantization error from `X_hat` cleanly into downstream weight `W*`, collapsing
    identically to `W_orig` when `X_hat == X_clean` and falling back safely to `W_orig` if ill-conditioned.
    """
    import torch

    n = int(x_hat.shape[-1])
    x2 = x_hat.detach().float().reshape(-1, n)
    y2 = y_clean.detach().float().reshape(-1, int(w_orig.shape[0]))
    wo = w_orig.detach().float()

    xtx = x2.T @ x2  # (n, n)
    diag_mean = float(torch.diag(xtx).mean().item())
    lam = max(damp_ratio * diag_mean, 1e-4)
    a_mat = xtx + lam * torch.eye(n, device=x2.device, dtype=torch.float32)
    rhs = (x2.T @ y2) + lam * wo.T  # (n, m)
    try:
        chol = torch.linalg.cholesky(a_mat)
        w_star = torch.cholesky_solve(rhs, chol).T  # (m, n)
        if torch.isfinite(w_star).all():
            return w_star.contiguous()
    except Exception:
        pass
    return wo


def quantize_coupled_swiglu_ggml(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    calib_x: Any,
    *,
    qt_gate: str = "Q2_K",
    qt_up: str = "Q2_K",
    qt_down: str = "Q2_K",
    b_gate: Optional[Any] = None,
    b_up: Optional[Any] = None,
    dcd_sweeps: int = 2,
    distill_steps: int = 40,
    device: Optional[str] = None,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, float]]:
    """Coupled BRECQ SwiGLU quantization (`Gate + Up -> Down`) directly into native `ggml` binary blocks!"""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wg = w_gate.detach().to(device=dev, dtype=torch.float32)
    wu = w_up.detach().to(device=dev, dtype=torch.float32)
    wd = w_down.detach().to(device=dev, dtype=torch.float32)
    bg = b_gate.detach().to(device=dev, dtype=torch.float32) if b_gate is not None else None
    bu = b_up.detach().to(device=dev, dtype=torch.float32) if b_up is not None else None
    x = calib_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, wg.shape[1])

    def _swiglu(g_w: torch.Tensor, u_w: torch.Tensor, d_w: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, g_w, bg)) * F.linear(x, u_w, bu), d_w)

    y_clean = _swiglu(wg, wu, wd)
    sig_p = float((y_clean**2).mean().item())

    # Greedy stock baseline for honest comparison & rollback guard
    raw_g_st = pack_ggml_tensor(wg, qt_gate)
    raw_u_st = pack_ggml_tensor(wu, qt_up)
    raw_d_st = pack_ggml_tensor(wd, qt_down)
    wg_st = unpack_ggml_tensor(raw_g_st, tuple(wg.shape), qt_gate, device=str(dev))
    wu_st = unpack_ggml_tensor(raw_u_st, tuple(wu.shape), qt_up, device=str(dev))
    wd_st = unpack_ggml_tensor(raw_d_st, tuple(wd.shape), qt_down, device=str(dev))
    mse_stock = float(((y_clean - _swiglu(wg_st, wu_st, wd_st)) ** 2).mean().item())

    # Step 1: Quantize gate & up via OBC + Exact DCD + Zero-Overhead Scale Self-Distillation
    raw_g, qg, mg = quantize_obc_ggml(wg, qt_gate, calib_x=x, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
    raw_u, qu, mu = quantize_obc_ggml(wu, qt_up, calib_x=x, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))

    # Step 2: Coupled activation input for down_proj from ACTUAL quantized gate & up!
    h_mid_hat = F.silu(F.linear(x, qg, bg)) * F.linear(x, qu, bu)

    # Candidate A: Coupled ridge-compensated W_down* quantized directly against clean teacher Y_mlp
    wd_star = _ridge_compensate_target(h_mid_hat, y_clean, wd)
    raw_d_c, qd_c, md_c = quantize_obc_ggml(
        wd_star,
        qt_down,
        calib_x=h_mid_hat,
        y_target=y_clean,
        dcd_sweeps=dcd_sweeps,
        distill_steps=max(distill_steps, 45),
        device=str(dev),
    )
    mse_c = float(((y_clean - F.linear(h_mid_hat, qd_c)) ** 2).mean().item())

    # Candidate B: Uncompensated W_down quantized against h_mid_hat -> Y_mlp (safety comparison)
    raw_d_u, qd_u, md_u = quantize_obc_ggml(
        wd,
        qt_down,
        calib_x=h_mid_hat,
        y_target=y_clean,
        dcd_sweeps=dcd_sweeps,
        distill_steps=max(distill_steps, 45),
        device=str(dev),
    )
    mse_u = float(((y_clean - F.linear(h_mid_hat, qd_u)) ** 2).mean().item())

    if mse_c <= mse_u:
        raw_d, qd, mse_opt, md_win = raw_d_c, qd_c, mse_c, md_c
    else:
        raw_d, qd, mse_opt, md_win = raw_d_u, qd_u, mse_u, md_u

    # Block-level safety rollback: never return worse than greedy stock!
    if mse_opt > mse_stock * 1.001:
        raw_g, raw_u, raw_d = raw_g_st, raw_u_st, raw_d_st
        qg, qu, qd = wg_st, wu_st, wd_st
        mse_opt = mse_stock

    sqnr_st = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_stock, 1e-12))
    sqnr_opt = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_opt, 1e-12))
    total_flips = int(mg.get("dcd_flips", 0)) + int(mu.get("dcd_flips", 0)) + int(md_win.get("dcd_flips", 0))

    return (
        {"gate": raw_g, "up": raw_u, "down": raw_d},
        {"gate": qg, "up": qu, "down": qd},
        {
            "mse_stock": round(mse_stock, 8),
            "mse_coupled_brecq": round(mse_opt, 8),
            "mse_reduction_ratio": round(mse_stock / max(mse_opt, 1e-12), 3),
            "sqnr_stock_db": round(sqnr_st, 2),
            "sqnr_coupled_brecq_db": round(sqnr_opt, 2),
            "sqnr_gain_db": round(sqnr_opt - sqnr_st, 2),
            "dcd_flips": total_flips,
        },
    )


def quantize_coupled_attention_ggml(
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_o: Any,
    calib_x: Any,
    *,
    num_heads: int,
    num_kv_heads: Optional[int] = None,
    qt_q: str = "Q4_K",
    qt_k: str = "Q4_K",
    qt_v: str = "Q4_K",
    qt_o: str = "Q4_K",
    causal: bool = True,
    dcd_sweeps: int = 2,
    distill_steps: int = 40,
    device: Optional[str] = None,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, float]]:
    """Coupled BRECQ GQA/MHA Attention quantization (`Q/K/V -> O`) directly into native `ggml` binary blocks!"""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wq = w_q.detach().to(device=dev, dtype=torch.float32)
    wk = w_k.detach().to(device=dev, dtype=torch.float32)
    wv = w_v.detach().to(device=dev, dtype=torch.float32)
    wo = w_o.detach().to(device=dev, dtype=torch.float32)
    x3 = calib_x.detach().to(device=dev, dtype=torch.float32)
    if x3.ndim == 2:
        x3 = x3.unsqueeze(0)
    bsz, seqlen, d_in = x3.shape
    x2 = x3.reshape(-1, d_in)

    n_kv = int(num_kv_heads or num_heads)
    head_dim = int(wq.shape[0]) // int(num_heads)
    rep = max(1, int(num_heads) // max(n_kv, 1))
    mask = (
        torch.triu(torch.full((seqlen, seqlen), float("-inf"), device=dev), diagonal=1)
        if causal and seqlen > 1
        else None
    )

    def _attn_ctx(qw: torch.Tensor, kw: torch.Tensor, vw: torch.Tensor) -> torch.Tensor:
        q = F.linear(x3, qw).view(bsz, seqlen, num_heads, head_dim).transpose(1, 2)
        k = F.linear(x3, kw).view(bsz, seqlen, n_kv, head_dim).transpose(1, 2)
        v = F.linear(x3, vw).view(bsz, seqlen, n_kv, head_dim).transpose(1, 2)
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(float(head_dim))
        if mask is not None:
            sc = sc + mask
        a = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(-1, num_heads * head_dim)
        return a

    a_clean = _attn_ctx(wq, wk, wv)
    y_clean = F.linear(a_clean, wo)
    sig_p = float((y_clean**2).mean().item())

    # Greedy stock baseline
    raw_q_st = pack_ggml_tensor(wq, qt_q)
    raw_k_st = pack_ggml_tensor(wk, qt_k)
    raw_v_st = pack_ggml_tensor(wv, qt_v)
    raw_o_st = pack_ggml_tensor(wo, qt_o)
    wq_st = unpack_ggml_tensor(raw_q_st, tuple(wq.shape), qt_q, device=str(dev))
    wk_st = unpack_ggml_tensor(raw_k_st, tuple(wk.shape), qt_k, device=str(dev))
    wv_st = unpack_ggml_tensor(raw_v_st, tuple(wv.shape), qt_v, device=str(dev))
    wo_st = unpack_ggml_tensor(raw_o_st, tuple(wo.shape), qt_o, device=str(dev))
    mse_stock = float(((y_clean - F.linear(_attn_ctx(wq_st, wk_st, wv_st), wo_st)) ** 2).mean().item())

    # Step 1: Quantize Q, K, V via OBC + DCD + Scale-Distill
    raw_q, qq, mq = quantize_obc_ggml(wq, qt_q, calib_x=x2, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
    raw_k, qk, mk = quantize_obc_ggml(wk, qt_k, calib_x=x2, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
    raw_v, qv, mv = quantize_obc_ggml(wv, qt_v, calib_x=x2, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))

    # Step 2: Coupled attention context A_hat -> ridge-compensated W_o* directly against Y_attn!
    a_hat = _attn_ctx(qq, qk, qv)
    wo_star = _ridge_compensate_target(a_hat, y_clean, wo)
    raw_o_c, qo_c, mo_c = quantize_obc_ggml(
        wo_star, qt_o, calib_x=a_hat, y_target=y_clean, dcd_sweeps=dcd_sweeps, distill_steps=max(distill_steps, 45), device=str(dev)
    )
    mse_c = float(((y_clean - F.linear(a_hat, qo_c)) ** 2).mean().item())

    raw_o_u, qo_u, mo_u = quantize_obc_ggml(
        wo, qt_o, calib_x=a_hat, y_target=y_clean, dcd_sweeps=dcd_sweeps, distill_steps=max(distill_steps, 45), device=str(dev)
    )
    mse_u = float(((y_clean - F.linear(a_hat, qo_u)) ** 2).mean().item())

    if mse_c <= mse_u:
        raw_o, qo, mse_opt, mo_win = raw_o_c, qo_c, mse_c, mo_c
    else:
        raw_o, qo, mse_opt, mo_win = raw_o_u, qo_u, mse_u, mo_u

    if mse_opt > mse_stock * 1.001:
        raw_q, raw_k, raw_v, raw_o = raw_q_st, raw_k_st, raw_v_st, raw_o_st
        qq, qk, qv, qo = wq_st, wk_st, wv_st, wo_st
        mse_opt = mse_stock

    sqnr_st = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_stock, 1e-12))
    sqnr_opt = 10.0 * math.log10(max(sig_p, 1e-12) / max(mse_opt, 1e-12))
    total_flips = (
        int(mq.get("dcd_flips", 0))
        + int(mk.get("dcd_flips", 0))
        + int(mv.get("dcd_flips", 0))
        + int(mo_win.get("dcd_flips", 0))
    )
    return (
        {"q": raw_q, "k": raw_k, "v": raw_v, "o": raw_o},
        {"q": qq, "k": qk, "v": qv, "o": qo},
        {
            "mse_stock": round(mse_stock, 8),
            "mse_coupled_brecq": round(mse_opt, 8),
            "mse_reduction_ratio": round(mse_stock / max(mse_opt, 1e-12), 3),
            "sqnr_stock_db": round(sqnr_st, 2),
            "sqnr_coupled_brecq_db": round(sqnr_opt, 2),
            "sqnr_gain_db": round(sqnr_opt - sqnr_st, 2),
            "dcd_flips": total_flips,
        },
    )


def refine_gguf_inplace_from_checkpoint(
    gguf_path: str | Path,
    source_dir: str | Path,
    *,
    calib_tokens: Optional[Any] = None,
    max_layers: Optional[int] = None,
    num_calib_seqs: int = 4,
    seq_len: int = 32,
    dcd_sweeps: int = 2,
    distill_steps: int = 35,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Automatic Post-Quantize In-Place GGUF v3 Refiner (O(1 layer) peak RAM, 0 extra bytes, 0% Ollama overhead!).

    Reads the existing quantized binary blocks directly from `gguf_path`, streams layer-by-layer through the
    matching safetensors `source_dir` propagating real calibration activations, runs Coupled BRECQ + Sub-Block
    Cholesky OBC + Exact DCD + Zero-Overhead Scale Self-Distillation on every supported `Q2_K`/`IQ4_XS`/`Q4_K`/`Q8_0`
    tensor, and patches ONLY strictly-improving binary blocks directly in-place inside `gguf_path`!
    """
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    gp = Path(gguf_path)
    src = Path(source_dir)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, entries = inspect_gguf_tensors(gp)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    text_cfg = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    num_layers = int(text_cfg.get("num_hidden_layers", 0) or 0)
    nh_q = int(text_cfg.get("num_attention_heads", 0) or 0)
    nh_kv = int(text_cfg.get("num_key_value_heads", nh_q) or nh_q)

    # Index safetensors weight map
    idx_p = src / "model.safetensors.index.json"
    if idx_p.exists():
        wmap: dict[str, str] = dict(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"])
    else:
        wmap = {}
        for sf in sorted(src.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf.name

    # Exclude multimodal vision/audio towers and MTP speculative heads so they never shadow decoder `blk.0..N.*`!
    gguf_to_hf: dict[str, str] = {}
    for hk in wmap:
        low_hk = hk.lower()
        if low_hk.startswith(("mtp.", "visual.", "vision_model.", "vision_tower.", "audio_tower.", "mm_projector.")) or any(
            m_tok in low_hk for m_tok in (".mtp.", ".visual.", ".vision_model.", ".vision_tower.", ".audio_tower.")
        ):
            continue
        gn = hf_key_to_gguf_name(hk)
        if gn not in gguf_to_hf:
            gguf_to_hf[gn] = hk

    # Check how many refinable tensors exist in the GGUF file before doing any work
    def _is_refinable(gname: str) -> Optional[str]:
        ent = entries.get(gname)
        if ent is None or ent.ggml_type not in SUPPORTED_REFINER_ID_TO_NAME:
            return None
        if len(ent.dims) != 2:
            return None
        qt = SUPPORTED_REFINER_ID_TO_NAME[ent.ggml_type]
        if ent.dims[0] % _BLOCK_SIZE_BY_NAME[qt] != 0:
            return None
        if gname not in gguf_to_hf:
            return None
        return qt

    # Helper to load a single tensor from safetensors on demand
    def _load_hf(hk: str) -> torch.Tensor:
        with safe_open(str(src / wmap[hk]), framework="pt", device="cpu") as f:
            return f.get_tensor(hk).to(device=dev, dtype=torch.float32)

    # Read existing tensor bytes directly from GGUF file so we compare strictly against `llama-quantize`!
    ordered = sorted(entries.values(), key=lambda e: e.abs_offset)
    file_size = gp.stat().st_size
    spans = {
        ordered[i].name: (ordered[i + 1].abs_offset if i + 1 < len(ordered) else file_size) - ordered[i].abs_offset
        for i in range(len(ordered))
    }

    def _read_existing_gguf_tensor(gname: str, qt: str, shape_2d: tuple[int, int]) -> torch.Tensor:
        ent = entries[gname]
        blk_sz = _BLOCK_SIZE_BY_NAME[qt]
        bpb = {"Q8_0": 34, "Q6_K": 210, "Q2_K": 84, "IQ4_NL": 18, "IQ4_XS": 136, "Q4_K": 144}[qt]
        n_bytes = (shape_2d[0] * shape_2d[1] // blk_sz) * bpb
        if n_bytes > spans[gname]:
            raise ValueError(f"Span mismatch for {gname}")
        with gp.open("rb") as f:
            f.seek(ent.abs_offset)
            raw = f.read(n_bytes)
        return unpack_ggml_tensor(raw, shape_2d, qt, device=str(dev))

    def _rmsnorm(x_t: torch.Tensor, g_t: Optional[torch.Tensor]) -> torch.Tensor:
        xn = x_t * torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return xn * g_t if g_t is not None else xn

    # Build initial calibration hidden state from embed_tokens.weight (O(1) memory, works even offline!)
    emb_hk = gguf_to_hf.get("token_embd.weight")
    if emb_hk is None:
        return {"patched_tensors": 0, "reason": "No token_embd.weight found for activation propagation."}

    emb_w = _load_hf(emb_hk)
    vocab_sz, hidden_sz = int(emb_w.shape[0]), int(emb_w.shape[1])
    if calib_tokens is not None:
        toks = calib_tokens.to(device=dev, dtype=torch.long)
    else:
        gen = torch.Generator().manual_seed(42)
        ranks = torch.arange(1, vocab_sz + 1, dtype=torch.float32)
        probs = (ranks.pow(-1.05) / ranks.pow(-1.05).sum())
        toks = torch.multinomial(probs, num_calib_seqs * seq_len, replacement=True, generator=gen).reshape(num_calib_seqs, seq_len).to(dev)
    h_cur = F.embedding(toks, emb_w)  # (B, T, d)
    del emb_w

    # Determine number of layers present in GGUF if config lacked it
    if num_layers <= 0:
        for gn in entries:
            if gn.startswith("blk."):
                try:
                    num_layers = max(num_layers, int(gn.split(".")[1]) + 1)
                except ValueError:
                    pass
    if max_layers is not None:
        num_layers = min(num_layers, int(max_layers))

    bsz, slen, _ = h_cur.shape
    mask = torch.triu(torch.full((slen, slen), float("-inf"), device=dev), diagonal=1) if slen > 1 else None

    accepted_patches: dict[str, tuple[int, bytes]] = {}
    mse_ratios: list[float] = []
    sqnr_gains: list[float] = []
    total_dcd_flips = 0
    skipped = 0

    for li in range(num_layers):
        # --- 1. Attention Block (Coupled BRECQ when Q,K,V,O all refinable; else per-tensor OBC+DCD+Distill!) ---
        an_hk = gguf_to_hf.get(f"blk.{li}.attn_norm.weight")
        h_an = _rmsnorm(h_cur, _load_hf(an_hk) if an_hk else None)
        h_an_2d = h_an.reshape(-1, hidden_sz)

        gq, gk, gv, go = (
            f"blk.{li}.attn_q.weight",
            f"blk.{li}.attn_k.weight",
            f"blk.{li}.attn_v.weight",
            f"blk.{li}.attn_output.weight",
        )
        qt_q, qt_k, qt_v, qt_o = _is_refinable(gq), _is_refinable(gk), _is_refinable(gv), _is_refinable(go)
        has_all_attn_hf = all(g in gguf_to_hf for g in (gq, gk, gv, go))

        if has_all_attn_hf and nh_q > 0:
            wq, wk, wv, wo = _load_hf(gguf_to_hf[gq]), _load_hf(gguf_to_hf[gk]), _load_hf(gguf_to_hf[gv]), _load_hf(gguf_to_hf[go])
            head_dim = int(wq.shape[0]) // nh_q
            is_standard_gqa = (
                head_dim > 0
                and int(wq.shape[0]) == nh_q * head_dim
                and int(wk.shape[0]) == nh_kv * head_dim
                and int(wv.shape[0]) == nh_kv * head_dim
                and int(wo.shape[1]) == nh_q * head_dim
            )
            if not is_standard_gqa:
                # Hybrid / gated-Q attention (e.g. Qwen4 q_proj = 2*nh_q*hd):
                # Refine Q/K/V per-tensor via OBC+DCD using exact input `h_an_2d`, and DO NOT skip the MLP/Shared-Expert block!
                for gn, wt, qt_s in ((gq, wq, qt_q), (gk, wk, qt_k), (gv, wv, qt_v)):
                    if not qt_s or int(wt.shape[1]) != int(h_an_2d.shape[1]):
                        continue
                    w_ex = _read_existing_gguf_tensor(gn, qt_s, tuple(wt.shape))
                    y_t = h_an_2d @ wt.T
                    mse_ex = float(((y_t - h_an_2d @ w_ex.T) ** 2).mean().item())
                    raw_n, w_n, m_n = quantize_obc_ggml(wt, qt_s, calib_x=h_an_2d, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
                    mse_n = float(((y_t - h_an_2d @ w_n.T) ** 2).mean().item())
                    if mse_n < mse_ex:
                        accepted_patches[gn] = (entries[gn].ggml_type, raw_n)
                        mse_ratios.append(mse_ex / max(mse_n, 1e-12))
                        sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_n, 1e-12)))
                        total_dcd_flips += int(m_n.get("dcd_flips", 0))
                    else:
                        skipped += 1
                del wq, wk, wv, wo
            else:
                rep = max(1, nh_q // max(nh_kv, 1))

                def _attn_eval(qw: torch.Tensor, kw: torch.Tensor, vw: torch.Tensor, ow: torch.Tensor) -> torch.Tensor:
                    q = F.linear(h_an, qw).view(bsz, slen, nh_q, head_dim).transpose(1, 2)
                    k = F.linear(h_an, kw).view(bsz, slen, nh_kv, head_dim).transpose(1, 2)
                    v = F.linear(h_an, vw).view(bsz, slen, nh_kv, head_dim).transpose(1, 2)
                    if rep > 1:
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    sc = (q @ k.transpose(-2, -1)) / math.sqrt(float(head_dim))
                    if mask is not None:
                        sc = sc + mask
                    a = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(bsz, slen, nh_q * head_dim)
                    return F.linear(a, ow)

                y_attn_clean = _attn_eval(wq, wk, wv, wo)

                if qt_q and qt_k and qt_v and qt_o:
                    raw_a, rec_a, a_rep = quantize_coupled_attention_ggml(
                        wq, wk, wv, wo, h_an,
                        num_heads=nh_q, num_kv_heads=nh_kv,
                        qt_q=qt_q, qt_k=qt_k, qt_v=qt_v, qt_o=qt_o,
                        dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev),
                    )
                    # Compare strictly against EXISTING bytes already inside `gguf_path`!
                    wq_ex = _read_existing_gguf_tensor(gq, qt_q, tuple(wq.shape))
                    wk_ex = _read_existing_gguf_tensor(gk, qt_k, tuple(wk.shape))
                    wv_ex = _read_existing_gguf_tensor(gv, qt_v, tuple(wv.shape))
                    wo_ex = _read_existing_gguf_tensor(go, qt_o, tuple(wo.shape))
                    mse_ex = float(((y_attn_clean - _attn_eval(wq_ex, wk_ex, wv_ex, wo_ex)) ** 2).mean().item())
                    mse_new = float(((y_attn_clean - _attn_eval(rec_a["q"], rec_a["k"], rec_a["v"], rec_a["o"])) ** 2).mean().item())
                    if mse_new < mse_ex:
                        for gn, key_s, qt_s in ((gq, "q", qt_q), (gk, "k", qt_k), (gv, "v", qt_v), (go, "o", qt_o)):
                            accepted_patches[gn] = (entries[gn].ggml_type, raw_a[key_s])
                        mse_ratios.append(mse_ex / max(mse_new, 1e-12))
                        sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_new, 1e-12)))
                        total_dcd_flips += int(a_rep.get("dcd_flips", 0))
                    else:
                        skipped += 4
                else:
                    # Per-tensor refinement for whichever projections are in supported direct-GGML formats
                    for gn, wt, qt_s in ((gq, wq, qt_q), (gk, wk, qt_k), (gv, wv, qt_v)):
                        if not qt_s:
                            continue
                        w_ex = _read_existing_gguf_tensor(gn, qt_s, tuple(wt.shape))
                        y_t = h_an_2d @ wt.T
                        mse_ex = float(((y_t - h_an_2d @ w_ex.T) ** 2).mean().item())
                        raw_n, w_n, m_n = quantize_obc_ggml(wt, qt_s, calib_x=h_an_2d, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
                        mse_n = float(((y_t - h_an_2d @ w_n.T) ** 2).mean().item())
                        if mse_n < mse_ex:
                            accepted_patches[gn] = (entries[gn].ggml_type, raw_n)
                            mse_ratios.append(mse_ex / max(mse_n, 1e-12))
                            sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_n, 1e-12)))
                            total_dcd_flips += int(m_n.get("dcd_flips", 0))
                        else:
                            skipped += 1
                    if qt_o:
                        # Use clean/existing context for o_proj
                        a_in = _attn_eval(wq, wk, wv, torch.eye(wo.shape[1], device=dev)).reshape(-1, wo.shape[1])
                        w_ex = _read_existing_gguf_tensor(go, qt_o, tuple(wo.shape))
                        y_t = a_in @ wo.T
                        mse_ex = float(((y_t - a_in @ w_ex.T) ** 2).mean().item())
                        raw_n, w_n, m_n = quantize_obc_ggml(wo, qt_o, calib_x=a_in, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
                        mse_n = float(((y_t - a_in @ w_n.T) ** 2).mean().item())
                        if mse_n < mse_ex:
                            accepted_patches[go] = (entries[go].ggml_type, raw_n)
                            mse_ratios.append(mse_ex / max(mse_n, 1e-12))
                            sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_n, 1e-12)))
                            total_dcd_flips += int(m_n.get("dcd_flips", 0))
                        else:
                            skipped += 1

                h_cur = h_cur + y_attn_clean
                del wq, wk, wv, wo, y_attn_clean

        # --- 2. SwiGLU MLP & MoE Shared-Expert Blocks (Coupled BRECQ Gate + Up -> Down!) ---
        fn_hk = gguf_to_hf.get(f"blk.{li}.ffn_norm.weight")
        h_fn = _rmsnorm(h_cur, _load_hf(fn_hk) if fn_hk else None)
        h_fn_2d = h_fn.reshape(-1, hidden_sz)

        swiglu_triples = (
            (f"blk.{li}.ffn_gate.weight", f"blk.{li}.ffn_up.weight", f"blk.{li}.ffn_down.weight", True),
            (f"blk.{li}.ffn_gate_shexp.weight", f"blk.{li}.ffn_up_shexp.weight", f"blk.{li}.ffn_down_shexp.weight", True),
        )
        for gg, gu, gd, update_residual in swiglu_triples:
            qt_g, qt_u, qt_d = _is_refinable(gg), _is_refinable(gu), _is_refinable(gd)
            if not all(g in gguf_to_hf for g in (gg, gu, gd)):
                continue
            wg, wu, wd = _load_hf(gguf_to_hf[gg]), _load_hf(gguf_to_hf[gu]), _load_hf(gguf_to_hf[gd])
            if int(wg.shape[1]) != hidden_sz or int(wu.shape[1]) != hidden_sz or int(wd.shape[1]) != int(wg.shape[0]):
                del wg, wu, wd
                continue
            h_mid_clean = F.silu(F.linear(h_fn_2d, wg)) * F.linear(h_fn_2d, wu)
            y_mlp_clean = F.linear(h_mid_clean, wd)

            if qt_g and qt_u and qt_d:
                raw_m, rec_m, m_rep = quantize_coupled_swiglu_ggml(
                    wg, wu, wd, h_fn_2d,
                    qt_gate=qt_g, qt_up=qt_u, qt_down=qt_d,
                    dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev),
                )
                wg_ex = _read_existing_gguf_tensor(gg, qt_g, tuple(wg.shape))
                wu_ex = _read_existing_gguf_tensor(gu, qt_u, tuple(wu.shape))
                wd_ex = _read_existing_gguf_tensor(gd, qt_d, tuple(wd.shape))
                y_ex = F.linear(F.silu(F.linear(h_fn_2d, wg_ex)) * F.linear(h_fn_2d, wu_ex), wd_ex)
                y_new = F.linear(F.silu(F.linear(h_fn_2d, rec_m["gate"])) * F.linear(h_fn_2d, rec_m["up"]), rec_m["down"])
                mse_ex = float(((y_mlp_clean - y_ex) ** 2).mean().item())
                mse_new = float(((y_mlp_clean - y_new) ** 2).mean().item())
                if mse_new < mse_ex:
                    for gn, key_s in ((gg, "gate"), (gu, "up"), (gd, "down")):
                        accepted_patches[gn] = (entries[gn].ggml_type, raw_m[key_s])
                    mse_ratios.append(mse_ex / max(mse_new, 1e-12))
                    sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_new, 1e-12)))
                    total_dcd_flips += int(m_rep.get("dcd_flips", 0))
                else:
                    skipped += 3
            else:
                for gn, wt, qt_s, x_in_t in ((gg, wg, qt_g, h_fn_2d), (gu, wu, qt_u, h_fn_2d), (gd, wd, qt_d, h_mid_clean)):
                    if not qt_s:
                        continue
                    w_ex = _read_existing_gguf_tensor(gn, qt_s, tuple(wt.shape))
                    y_t = x_in_t @ wt.T
                    mse_ex = float(((y_t - x_in_t @ w_ex.T) ** 2).mean().item())
                    raw_n, w_n, m_n = quantize_obc_ggml(wt, qt_s, calib_x=x_in_t, dcd_sweeps=dcd_sweeps, distill_steps=distill_steps, device=str(dev))
                    mse_n = float(((y_t - x_in_t @ w_n.T) ** 2).mean().item())
                    if mse_n < mse_ex:
                        accepted_patches[gn] = (entries[gn].ggml_type, raw_n)
                        mse_ratios.append(mse_ex / max(mse_n, 1e-12))
                        sqnr_gains.append(10.0 * math.log10(max(mse_ex, 1e-12) / max(mse_n, 1e-12)))
                        total_dcd_flips += int(m_n.get("dcd_flips", 0))
                    else:
                        skipped += 1

            if update_residual:
                h_cur = h_cur + y_mlp_clean.view(bsz, slen, hidden_sz)
            del wg, wu, wd, h_mid_clean, y_mlp_clean

    patch_res = {"patched_tensors": 0, "bytes_written": 0, "gguf_path": str(gp)}
    if accepted_patches:
        patch_res = patch_gguf_tensors_inplace(gp, accepted_patches)
        if not verify_gguf_file(gp, min_bytes=128):
            raise IOError(f"In-place refined GGUF failed structural verification: {gp}")

    return {
        "patched_tensors": int(patch_res["patched_tensors"]),
        "skipped_tensors": int(skipped),
        "bytes_patched": int(patch_res["bytes_written"]),
        "total_dcd_flips": int(total_dcd_flips),
        "mean_mse_reduction_ratio": round(sum(mse_ratios) / max(len(mse_ratios), 1), 3) if mse_ratios else 1.0,
        "mean_sqnr_gain_db": round(sum(sqnr_gains) / max(len(sqnr_gains), 1), 2) if sqnr_gains else 0.0,
        "gguf_path": str(gp),
    }
