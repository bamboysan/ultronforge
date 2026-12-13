"""Zero-Materialization Factored MoE GEMV Engine for ULTRON-X v3.0 / v4.0.

Algebraic Breakthrough:
Instead of reconstructing full `(M, N)` expert matrices in GPU HBM for every active expert:
    W_e = W_mean + U @ C_e @ V + S_e + T_e @ H
We compute the exact equivalent linear projection directly in factored space:
    x @ W_e^T = (x @ W_mean^T) + ((x @ V^T) @ C_e^T) @ U^T + (x @ S_e^T) + (x @ H) @ T_e^T

Crucially, `x @ W_mean^T`, `x @ V^T`, and `x @ H` are SHARED across all 256-896 experts and
therefore computed ONCE per layer rather than K=8-16 times, while each expert only executes
tiny `(r_u x r_v)` core GEMVs + 1% sparse outlier scatter-add + Fused Base-3 Triton GEMV!
"""

from __future__ import annotations

from typing import Any, Optional

from ultronforge.kernels.cuda_ext import fused_sparse_and_base3_gemv
from ultronforge.kernels.triton_base3 import base3_packed_gemv


def _sparse_outlier_gemv(x_e: Any, oidx: Any, oval: Any, out_features: int, in_features: int) -> Any:
    """Compute `x_e @ S_e^T` directly from flat COO outlier indices without materializing `(M, N)`!"""
    import torch

    t_e = int(x_e.shape[0])
    out = torch.zeros((t_e, out_features), dtype=x_e.dtype, device=x_e.device)
    if oidx.numel() == 0:
        return out
    idx_l = oidx.to(torch.long)
    rows = torch.div(idx_l, in_features, rounding_mode="floor")
    cols = idx_l - rows * in_features
    # Gather ONLY the 1% active input columns -> multiply by FP16 outlier values -> scatter-add!
    x_sel = x_e.index_select(1, cols)  # (t_e, k_out)
    prod = x_sel * oval.to(x_e.dtype).unsqueeze(0)
    out.index_add_(1, rows, prod)
    return out


def factored_single_proj(
    x_e: Any,
    *,
    y_mean_e: Any,
    xv_e: Any,
    shared_u: Any,
    core_q: Any,
    core_sc: Any,
    oidx: Any,
    oval: Any,
    out_features: int,
    in_features: int,
    x_rot_e: Optional[Any] = None,
    planes_packed: Optional[list[Any]] = None,
    planes_scale: Optional[list[Any]] = None,
    group_size: int = 128,
    lut: Optional[Any] = None,
) -> Any:
    """Compute exact `x_e @ W_e^T` for one active expert with ZERO `(M, N)` matrix materialization!"""
    import torch.nn.functional as F

    dt = x_e.dtype
    # 1. Shared Mean contribution (already precomputed once for all experts!) + Tiny Factored Core GEMV
    c_e = core_q.to(dt) * core_sc.to(dt).unsqueeze(1)  # (r_u, r_v) ~36 KB
    xvc = F.linear(xv_e, c_e)  # (t_e, r_u)
    y = y_mean_e + F.linear(xvc, shared_u.to(dt))  # (t_e, M)

    # 2 & 3. 3-Tier Fused Sparse FP16 Outliers + Base-3 Hadamard Ternary Residual (CUDA C++ -> Triton -> PyTorch)
    return fused_sparse_and_base3_gemv(
        y,
        x_e,
        oidx=oidx,
        oval=oval,
        out_features=out_features,
        in_features=in_features,
        x_rot=x_rot_e,
        planes_packed=planes_packed,
        planes_scale=planes_scale,
        group_size=group_size,
        lut=lut,
    )


def factored_moe_experts_forward(
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
    *,
    num_experts: int,
    act_fn: Any,
    gu_mean: Any,
    gu_u: Any,
    gu_v: Any,
    gu_cores_q: Any,
    gu_cores_sc: Any,
    gu_oidx: Any,
    gu_oval: Any,
    gu_planes_p: list[Any],
    gu_planes_s: list[Any],
    gu_meta: dict[str, Any],
    dn_mean: Any,
    dn_u: Any,
    dn_v: Any,
    dn_cores_q: Any,
    dn_cores_sc: Any,
    dn_oidx: Any,
    dn_oval: Any,
    dn_planes_p: list[Any],
    dn_planes_s: list[Any],
    dn_meta: dict[str, Any],
    hadamard_fn: Any,
    lut: Optional[Any] = None,
) -> Any:
    """Full Zero-Materialization Factored Forward Pass for 3D Fused MoE (`gate_up_proj` + SwiGLU + `down_proj`).

    Computes `hidden_states @ gu_mean^T`, `hidden_states @ gu_v^T`, and `hadamard(hidden_states)`
    ONCE across all tokens before dispatching to active experts — eliminating 10x-15x redundant FLOPs & HBM traffic!
    """
    import torch
    import torch.nn.functional as F

    dt = hidden_states.dtype
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
        hit_ids = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().reshape(-1)
        hit_ids = hit_ids[hit_ids < num_experts]

    if hit_ids.numel() == 0:
        return final_hidden_states

    gu_m, gu_n = int(gu_meta["shape"][1]), int(gu_meta["shape"][2])
    dn_m, dn_n = int(dn_meta["shape"][1]), int(dn_meta["shape"][2])
    gu_has_p = len(gu_planes_p) > 0
    dn_has_p = len(dn_planes_p) > 0

    # Precompute SHARED gate_up projections ONCE for ALL tokens and ALL active experts!
    gu_mean_t = gu_mean.to(dt)
    gu_u_t = gu_u.to(dt)
    gu_v_t = gu_v.to(dt)
    y_gu_mean_all = F.linear(hidden_states, gu_mean_t)  # (T, gu_m)
    xv_gu_all = F.linear(hidden_states, gu_v_t)         # (T, r_v)
    x_gu_rot_all = hadamard_fn(hidden_states.float(), max_block=int(gu_meta["hadamard_block"])).to(dt) if gu_has_p else None

    dn_mean_t = dn_mean.to(dt)
    dn_u_t = dn_u.to(dt)
    dn_v_t = dn_v.to(dt)

    for ei_t in hit_ids:
        ei = int(ei_t.item())
        top_k_pos, token_idx = torch.where(expert_mask[ei])
        x_e = hidden_states[token_idx]

        # 1. Factored gate_up_proj (ZERO matrix materialization!)
        gu_out = factored_single_proj(
            x_e,
            y_mean_e=y_gu_mean_all[token_idx],
            xv_e=xv_gu_all[token_idx],
            shared_u=gu_u_t,
            core_q=gu_cores_q[ei],
            core_sc=gu_cores_sc[ei],
            oidx=gu_oidx[ei],
            oval=gu_oval[ei],
            out_features=gu_m,
            in_features=gu_n,
            x_rot_e=x_gu_rot_all[token_idx] if x_gu_rot_all is not None else None,
            planes_packed=[p[ei] for p in gu_planes_p] if gu_has_p else None,
            planes_scale=[s[ei] for s in gu_planes_s] if gu_has_p else None,
            group_size=int(gu_meta["group_size"]),
            lut=lut,
        )
        gate, up = gu_out.chunk(2, dim=-1)
        cur_h = act_fn(gate) * up  # (t_e, intermediate_dim)

        # 2. Factored down_proj (ZERO matrix materialization!)
        y_dn_mean_e = F.linear(cur_h, dn_mean_t)
        xv_dn_e = F.linear(cur_h, dn_v_t)
        x_dn_rot_e = hadamard_fn(cur_h.float(), max_block=int(dn_meta["hadamard_block"])).to(dt) if dn_has_p else None
        dn_out = factored_single_proj(
            cur_h,
            y_mean_e=y_dn_mean_e,
            xv_e=xv_dn_e,
            shared_u=dn_u_t,
            core_q=dn_cores_q[ei],
            core_sc=dn_cores_sc[ei],
            oidx=dn_oidx[ei],
            oval=dn_oval[ei],
            out_features=dn_m,
            in_features=dn_n,
            x_rot_e=x_dn_rot_e,
            planes_packed=[p[ei] for p in dn_planes_p] if dn_has_p else None,
            planes_scale=[s[ei] for s in dn_planes_s] if dn_has_p else None,
            group_size=int(dn_meta["group_size"]),
            lut=lut,
        )

        dn_out = dn_out * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, dn_out.to(final_hidden_states.dtype))

    return final_hidden_states
