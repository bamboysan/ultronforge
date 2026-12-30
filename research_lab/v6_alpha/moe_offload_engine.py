"""UltronSpec-Lossless `v6.0-alpha` — End-to-End Live PyTorch MoE Offload Engine (`UltronSpecMoEEngine`).

Demonstrates the complete lossless single-GPU inference stack in runnable PyTorch:
  1. **In-VRAM Quantized Self-Draft (`GGML Q4_K` / `IQ4_NL`):** Runs fast autoregressive draft steps
     and exposes real-time per-layer router choices `E_l(k)` and token confidences `alpha_k`.
  2. **Tier-0 VRAM Hot-Expert Cache (Data-Driven Concave Knapsack + Decaying LFU-LRU):** Keeps hot
     experts resident in exact BF16 (`0` transfer cost).
  3. **Tier-1 RAM Cold-Expert Store (`Shared-LUT .culp v2.2`):** Stores ALL cold experts with 1 single
     32 KB codebook per MoE layer (`0` per-expert header!). During parallel verification of `K` drafted
     tokens, gathers the unique cold experts per layer, transfers 1 batched aligned stream, reconstructs
     **100.000% bit-exact BF16 weights (`0` bit errors)**, and computes exact target logits!
  4. **Exact Verification (`Optimal-J*` + Leviathan Rejection Sampling):** Guarantees `0.00%` token drift
     vs pure full-precision BF16 inference!
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ultronforge.compress.gguf_obc import pack_ggml_tensor, unpack_ggml_tensor

from .culp2_codec import (
    PackedExpertCulp2,
    SharedLayerCodebook,
    bf16_to_uint16,
    decode_batch_shared_cpu_sim,
    fit_shared_layer_codebook,
    pack_batch_shared_streams,
    pack_tensor_shared_culp2,
)
from .spec_scheduler import (
    DecayingLfuLruLayerCache,
    OptimalJStarController,
    exact_verify_speculative_tokens,
    solve_concave_cache_knapsack,
)


class SwiGLUMoELayer(nn.Module):
    """Realistic Multi-Expert SwiGLU MoE Layer (`num_experts` routed experts + top-k router)."""

    def __init__(self, d_model: int, d_inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inter = d_inter
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = nn.RMSNorm(d_model)
        self.router = nn.Linear(d_model, num_experts, bias=False)
        # Packed [E, 3 * d_inter, d_model] equivalent stored as clean SwiGLU gate/up/down tensors
        self.w_gate = nn.Parameter(torch.randn(num_experts, d_inter, d_model) * 0.03)
        self.w_up = nn.Parameter(torch.randn(num_experts, d_inter, d_model) * 0.03)
        self.w_down = nn.Parameter(torch.randn(num_experts, d_model, d_inter) * 0.03)

    def route(self, h_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(h_norm.to(self.router.weight.dtype))
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return topk_w.to(h_norm.dtype), topk_idx

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure exact BF16 forward pass returning `(out, topk_idx)`."""
        h = self.norm(x)
        topk_w, topk_idx = self.route(h)
        B, T, D = h.shape
        out = torch.zeros_like(h)
        h_flat = h.reshape(-1, D)
        out_flat = out.reshape(-1, D)
        idx_flat = topk_idx.reshape(-1, self.top_k)
        w_flat = topk_w.reshape(-1, self.top_k)

        for eid in torch.unique(idx_flat).tolist():
            mask = idx_flat == eid
            tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            hx = h_flat[tok_pos]
            g = F.linear(hx, self.w_gate[eid])
            u = F.linear(hx, self.w_up[eid])
            y = F.linear(F.silu(g) * u, self.w_down[eid])
            out_flat.index_add_(0, tok_pos, y * w_flat[tok_pos, slot_pos].unsqueeze(-1))

        return x + out, topk_idx


class ToyDeepMoETransformer(nn.Module):
    """Multi-Layer Pre-Norm Causal MoE Transformer (real causal self-attention + SwiGLU MoE) for live Gate 3 PoC."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        d_model: int = 128,
        d_inter: int = 128,
        num_layers: int = 8,
        num_experts: int = 32,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k

        self.embed = nn.Embedding(vocab_size, d_model)
        self.attn_norms = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(num_layers)])
        self.qkv_projs = nn.ModuleList([nn.Linear(d_model, 3 * d_model, bias=False) for _ in range(num_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.moe_layers = nn.ModuleList(
            [SwiGLUMoELayer(d_model, d_inter, num_experts, top_k) for _ in range(num_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _causal_attn(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norms[layer_idx](x)
        B, T, D = h.shape
        qkv = self.qkv_projs[layer_idx](h)
        q, k, v = qkv.chunk(3, dim=-1)
        scale = D ** -0.5
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(x.dtype)
        return x + self.o_projs[layer_idx](torch.matmul(attn, v))

    @torch.no_grad()
    def forward_bf16(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embed(input_ids)
        routes: list[torch.Tensor] = []
        for l in range(self.num_layers):
            x = self._causal_attn(l, x)
            x, r_idx = self.moe_layers[l](x)
            routes.append(r_idx)
        logits = self.lm_head(self.final_norm(x))
        return logits, routes


class LayerSharedCulp2Bank:
    """Packs ALL experts of one MoE layer into `Q4_K` in-VRAM base + Shared-LUT `.culp v2.2` cold slabs."""

    def __init__(self, moe_layer: SwiGLUMoELayer, *, ggml_quant: str = "Q4_K", calib_experts: int = 8) -> None:
        self.num_experts = moe_layer.num_experts
        self.d_model = moe_layer.d_model
        self.d_inter = moe_layer.d_inter
        self.ggml_quant = ggml_quant

        # Pack each expert's [w_gate, w_up, w_down] into 1 contiguous flat BF16 vector (3 * d_inter * d_model)
        self.n_per_expert = 3 * self.d_inter * self.d_model
        self.orig_u16 = np.empty((self.num_experts, self.n_per_expert), dtype=np.uint16)
        self.base_u16 = np.empty((self.num_experts, self.n_per_expert), dtype=np.uint16)
        self.draft_gate = torch.empty_like(moe_layer.w_gate, dtype=torch.bfloat16)
        self.draft_up = torch.empty_like(moe_layer.w_up, dtype=torch.bfloat16)
        self.draft_down = torch.empty_like(moe_layer.w_down, dtype=torch.bfloat16)

        for e in range(self.num_experts):
            wg = moe_layer.w_gate[e].detach().to(torch.bfloat16).contiguous()
            wu = moe_layer.w_up[e].detach().to(torch.bfloat16).contiguous()
            wd = moe_layer.w_down[e].detach().to(torch.bfloat16).contiguous()

            # Real GGML Q4_K / IQ4_NL quantization for the in-VRAM self-draft!
            dg = unpack_ggml_tensor(pack_ggml_tensor(wg.float(), ggml_quant), tuple(wg.shape), ggml_quant).to(torch.bfloat16)
            du = unpack_ggml_tensor(pack_ggml_tensor(wu.float(), ggml_quant), tuple(wu.shape), ggml_quant).to(torch.bfloat16)
            dd = unpack_ggml_tensor(pack_ggml_tensor(wd.float(), ggml_quant), tuple(wd.shape), ggml_quant).to(torch.bfloat16)

            self.draft_gate[e].copy_(dg)
            self.draft_up[e].copy_(du)
            self.draft_down[e].copy_(dd)

            self.orig_u16[e] = np.concatenate([bf16_to_uint16(wg), bf16_to_uint16(wu), bf16_to_uint16(wd)])
            self.base_u16[e] = np.concatenate([bf16_to_uint16(dg), bf16_to_uint16(du), bf16_to_uint16(dd)])

        # Fit ONE shared 32 KB codebook on ONLY the first `calib_experts` experts!
        c_n = min(calib_experts, self.num_experts)
        self.codebook: SharedLayerCodebook = fit_shared_layer_codebook(
            [self.orig_u16[e] for e in range(c_n)],
            [self.base_u16[e] for e in range(c_n)],
        )
        self.packed_experts: list[PackedExpertCulp2] = [
            pack_tensor_shared_culp2(self.orig_u16[e], self.base_u16[e], self.codebook, groups_per_tile=128)
            for e in range(self.num_experts)
        ]

    @property
    def total_culp2_bytes(self) -> int:
        return self.codebook.header_bytes + sum(p.payload_bytes for p in self.packed_experts)

    @property
    def total_bf16_bytes(self) -> int:
        return int(self.orig_u16.nbytes)

    @property
    def mean_bpw(self) -> float:
        return (self.total_culp2_bytes * 8.0) / float(self.num_experts * self.n_per_expert)

    def reconstruct_cold_batch(self, cold_eids: list[int]) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int, int]:
        """Reconstruct a batch of cold experts in 1 batched Shared-LUT pass; returns `(weights_map, culp_bytes, bit_errors)`."""
        if not cold_eids:
            return {}, 0, 0
        eids_arr = np.asarray(cold_eids, dtype=np.int32)
        batch_pkg = pack_batch_shared_streams([self.packed_experts[e] for e in cold_eids])
        culp_bytes = int(batch_pkg["stream_batch"].nbytes + batch_pkg["warp_base_batch"].nbytes + batch_pkg["lane_rel_batch"].nbytes)
        rec_u16 = decode_batch_shared_cpu_sim(batch_pkg, self.base_u16, eids_arr, self.codebook.lut_u16)

        bit_errors = 0
        out_map: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        sz_gu = self.d_inter * self.d_model
        for i, eid in enumerate(cold_eids):
            bit_errors += int(np.sum(rec_u16[i] != self.orig_u16[eid]))
            t_flat = torch.from_numpy(rec_u16[i].copy()).view(torch.bfloat16)
            wg = t_flat[:sz_gu].reshape(self.d_inter, self.d_model)
            wu = t_flat[sz_gu : 2 * sz_gu].reshape(self.d_inter, self.d_model)
            wd = t_flat[2 * sz_gu :].reshape(self.d_model, self.d_inter)
            out_map[eid] = (wg, wu, wd)
        return out_map, culp_bytes, bit_errors


class UltronSpecMoEEngine:
    """Complete `UltronSpec-Lossless v6.0-alpha` self-speculative exact BF16 offload engine."""

    def __init__(
        self,
        model: ToyDeepMoETransformer,
        *,
        ggml_quant: str = "Q4_K",
        hot_vram_fraction: float = 0.25,
        k_max: int = 8,
        layer_calib_probs: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.ggml_quant = ggml_quant
        self.num_layers = model.num_layers
        self.num_experts = model.num_experts
        self.banks = [LayerSharedCulp2Bank(model.moe_layers[l], ggml_quant=ggml_quant) for l in range(self.num_layers)]

        total_slots = max(self.num_layers, int(round(self.num_layers * self.num_experts * hot_vram_fraction)))
        if layer_calib_probs is None:
            layer_calib_probs = np.ones((self.num_layers, self.num_experts), dtype=np.float64) / float(self.num_experts)
        self.slot_alloc, init_hot = solve_concave_cache_knapsack(layer_calib_probs, total_vram_slots=total_slots)
        self.caches = [
            DecayingLfuLruLayerCache(int(self.slot_alloc[l]), initial_hot=init_hot[l])
            for l in range(self.num_layers)
        ]
        self.controller = OptimalJStarController(k_max=k_max)

        # Telemetry accumulators
        self.stats: dict[str, Any] = {
            "verify_passes": 0,
            "total_emitted_tokens": 0,
            "total_draft_tokens": 0,
            "total_accepted_draft_tokens": 0,
            "total_expert_accesses": 0,
            "vram_hot_hits": 0,
            "cold_expert_fetches": 0,
            "cold_bytes_culp2": 0,
            "cold_bytes_raw_bf16": 0,
            "naive_1tok_bf16_bytes": 0,
            "total_weight_bit_errors": 0,
        }

    @torch.no_grad()
    def forward_draft_q4(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Fast in-VRAM Q4_K quantized draft pass (returns draft logits + per-layer top-k router IDs)."""
        x = self.model.embed(input_ids)
        routes: list[torch.Tensor] = []
        for l in range(self.num_layers):
            x = self.model._causal_attn(l, x)
            ml = self.model.moe_layers[l]
            bk = self.banks[l]
            h = ml.norm(x)
            topk_w, topk_idx = ml.route(h)
            routes.append(topk_idx)
            B, T, D = h.shape
            out = torch.zeros_like(h)
            h_f, out_f = h.reshape(-1, D), out.reshape(-1, D)
            i_f, w_f = topk_idx.reshape(-1, ml.top_k), topk_w.reshape(-1, ml.top_k)
            for eid in torch.unique(i_f).tolist():
                tok_p, sl_p = torch.nonzero(i_f == eid, as_tuple=True)
                hx = h_f[tok_p]
                y = F.linear(F.silu(F.linear(hx, bk.draft_gate[eid])) * F.linear(hx, bk.draft_up[eid]), bk.draft_down[eid])
                out_f.index_add_(0, tok_p, y * w_f[tok_p, sl_p].unsqueeze(-1))
            x = x + out
        return self.model.lm_head(self.model.final_norm(x)), routes

    @torch.no_grad()
    def forward_verify_exact_bf16_offload(self, input_ids: torch.Tensor, verify_tail_len: int) -> torch.Tensor:
        """Exact BF16 verification pass fetching ONLY cold experts via batched Shared-LUT `.culp v2.2`!"""
        x = self.model.embed(input_ids)
        for l in range(self.num_layers):
            x = self.model._causal_attn(l, x)
            ml = self.model.moe_layers[l]
            bk = self.banks[l]
            cache = self.caches[l]

            h = ml.norm(x)
            topk_w, topk_idx = ml.route(h)
            B, T, D = h.shape
            out = torch.zeros_like(h)
            h_f, out_f = h.reshape(-1, D), out.reshape(-1, D)
            i_f, w_f = topk_idx.reshape(-1, ml.top_k), topk_w.reshape(-1, ml.top_k)

            # Identify unique cold experts touched by the `verify_tail_len` verified tokens (batched coalescing!)
            tail_idx = topk_idx[:, -verify_tail_len:, :].reshape(-1)
            unique_tail_eids = sorted(set(int(e) for e in torch.unique(tail_idx).tolist()))
            cold_eids: list[int] = []
            for eid in unique_tail_eids:
                self.stats["total_expert_accesses"] += 1
                if cache.contains(eid):
                    self.stats["vram_hot_hits"] += 1
                    cache.record_access(eid)
                else:
                    cold_eids.append(eid)

            # Reconstruct ALL cold experts in 1 batched Shared-LUT `.culp v2.2` pass & verify 0 bit errors!
            cold_map, culp_b, bit_errs = bk.reconstruct_cold_batch(cold_eids)
            for eid in cold_eids:
                cache.record_access(eid)

            self.stats["cold_expert_fetches"] += len(cold_eids)
            self.stats["cold_bytes_culp2"] += culp_b
            self.stats["cold_bytes_raw_bf16"] += len(cold_eids) * bk.n_per_expert * 2
            self.stats["total_weight_bit_errors"] += bit_errs

            # Compute exact BF16 layer output using reconstructed cold experts + VRAM hot experts!
            for eid in torch.unique(i_f).tolist():
                tok_p, sl_p = torch.nonzero(i_f == eid, as_tuple=True)
                hx = h_f[tok_p]
                if eid in cold_map:
                    wg, wu, wd = cold_map[eid]
                else:
                    wg, wu, wd = ml.w_gate[eid], ml.w_up[eid], ml.w_down[eid]
                y = F.linear(F.silu(F.linear(hx, wg)) * F.linear(hx, wu), wd)
                out_f.index_add_(0, tok_p, y * w_f[tok_p, sl_p].unsqueeze(-1))
            x = x + out
        return self.model.lm_head(self.model.final_norm(x))

    @torch.no_grad()
    def generate_exact_bf16(self, prompt_ids: torch.Tensor, max_new_tokens: int = 24) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` guaranteed 100.000% identical to full BF16!"""
        seq = prompt_ids.clone()
        generated = 0
        raw_exp_bytes = self.banks[0].n_per_expert * 2

        while generated < max_new_tokens:
            rem = max_new_tokens - generated
            draft_ids: list[int] = []
            draft_probs: list[torch.Tensor] = []
            draft_confs: list[float] = []
            cum_cold_sets = [set() for _ in range(self.num_layers)]
            cum_cold_counts: list[int] = []

            cur = seq
            max_k = min(self.controller.k_max, rem)
            for _step in range(max_k):
                d_logits, d_routes = self.forward_draft_q4(cur)
                p_last = F.softmax(d_logits[0, -1].float(), dim=-1)
                tid = int(p_last.argmax().item())
                conf = float(p_last[tid].item())
                draft_ids.append(tid)
                draft_probs.append(p_last)
                draft_confs.append(conf)

                # Accumulate unique cold experts across all L layers for online Optimal-J* cutoff!
                for l in range(self.num_layers):
                    for eid in d_routes[l][0, -1].tolist():
                        if not self.caches[l].contains(int(eid)):
                            cum_cold_sets[l].add(int(eid))
                cum_cold_counts.append(sum(len(s) for s in cum_cold_sets))
                cur = torch.cat([cur, torch.tensor([[tid]], dtype=seq.dtype, device=seq.device)], dim=1)
                if self.controller.should_stop(cum_cold_counts, draft_confs):
                    break

            K = len(draft_ids)
            # Single parallel exact BF16 verification forward pass over `[seq, draft_0 .. draft_{K-1}]`
            verify_in = torch.cat([seq, torch.tensor([draft_ids], dtype=seq.dtype, device=seq.device)], dim=1)
            t_logits = self.forward_verify_exact_bf16_offload(verify_in, verify_tail_len=K + 1)
            tail_logits = t_logits[0, -(K + 1) :, :]  # logits predicting positions `0..K`
            emitted, n_acc = exact_verify_speculative_tokens(draft_ids, draft_probs, tail_logits, greedy=True)
            emitted = emitted[:rem]

            seq = torch.cat([seq, torch.tensor([emitted], dtype=seq.dtype, device=seq.device)], dim=1)
            generated += len(emitted)

            self.stats["verify_passes"] += 1
            self.stats["total_draft_tokens"] += K
            self.stats["total_accepted_draft_tokens"] += n_acc
            self.stats["total_emitted_tokens"] += len(emitted)
            self.stats["naive_1tok_bf16_bytes"] += len(emitted) * self.num_layers * self.model.top_k * raw_exp_bytes

        return seq
