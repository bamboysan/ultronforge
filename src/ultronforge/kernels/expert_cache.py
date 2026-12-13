"""Zipfian Hot-Expert LRU Cache & Async CUDA Stream Lookahead Prefetcher for Giant MoE Models.

Enables 100B–600B+ Sparse MoE checkpoints (where even compressed expert cores exceed single-GPU VRAM)
to run smoothly on 1 GPU + host RAM by:
  1. Pinning Shared Mean + Shared Subspace (U, V) permanently in GPU VRAM (~1-2 GB total)
  2. Keeping the hot ~25-35% of experts (serving ~75-85% of tokens under Zipfian routing) in a VRAM LRU cache
  3. Predicting next-layer active experts from current hidden states (`LookaheadExpertPredictor`)
     and DMA-prefetching missing ~36 KB INT8 expert cores asynchronously on a secondary CUDA stream!
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class CacheStats:
    hits: int = 0
    prefetch_hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hits + self.prefetch_hits + self.misses

    @property
    def hit_rate_pct(self) -> float:
        tot = self.total_lookups
        return round(((self.hits + self.prefetch_hits) / max(tot, 1)) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "prefetch_hits": self.prefetch_hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate_pct": self.hit_rate_pct,
        }


class ZipfianExpertCache:
    """Bounded GPU/Device LRU Cache for per-expert ULTRON-X slices with async CUDA-stream prefetching."""

    def __init__(
        self,
        cpu_bank: dict[str, Any],
        *,
        num_experts: int,
        max_cached_experts: int,
        device: Any,
    ) -> None:
        import torch

        self.num_experts = int(num_experts)
        self.max_cached = max(1, min(int(max_cached_experts), self.num_experts))
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.stats = CacheStats()

        # Pin CPU tensors when targeting CUDA for true non-blocking async DMA transfers!
        self._cpu_bank: dict[str, Any] = {}
        for k, v in cpu_bank.items():
            if isinstance(v, list):
                self._cpu_bank[k] = [t.pin_memory() if (self.is_cuda and t.device.type == "cpu") else t for t in v]
            elif isinstance(v, torch.Tensor):
                self._cpu_bank[k] = v.pin_memory() if (self.is_cuda and v.device.type == "cpu") else v
            else:
                self._cpu_bank[k] = v

        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._inflight: dict[int, tuple[dict[str, Any], Any]] = {}
        self._stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None

    def _slice_to_device(self, ei: int, *, non_blocking: bool) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        for k, v in self._cpu_bank.items():
            if isinstance(v, list):
                entry[k] = [t[ei].to(self.device, non_blocking=non_blocking) for t in v]
            else:
                entry[k] = v[ei].to(self.device, non_blocking=non_blocking)
        return entry

    def _insert_lru(self, ei: int, payload: dict[str, Any]) -> None:
        if ei in self._cache:
            self._cache.move_to_end(ei)
            return
        while len(self._cache) >= self.max_cached:
            self._cache.popitem(last=False)
            self.stats.evictions += 1
        self._cache[ei] = payload

    def prefetch_async(self, expert_ids: list[int]) -> None:
        """Schedule non-blocking DMA transfers for predicted upcoming experts."""
        import torch

        for ei in expert_ids:
            ei = int(ei)
            if ei < 0 or ei >= self.num_experts or ei in self._cache or ei in self._inflight:
                continue
            if self._stream is not None:
                with torch.cuda.stream(self._stream):
                    payload = self._slice_to_device(ei, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                self._inflight[ei] = (payload, ev)
            else:
                payload = self._slice_to_device(ei, non_blocking=False)
                self._inflight[ei] = (payload, None)

    def get(self, ei: int) -> dict[str, Any]:
        """Retrieve an expert's compressed tensors on target device (O(1) LRU hit or prefetch join)."""
        ei = int(ei)
        if ei in self._cache:
            self._cache.move_to_end(ei)
            self.stats.hits += 1
            return self._cache[ei]

        if ei in self._inflight:
            payload, ev = self._inflight.pop(ei)
            if ev is not None:
                ev.synchronize()
            self._insert_lru(ei, payload)
            self.stats.prefetch_hits += 1
            return payload

        payload = self._slice_to_device(ei, non_blocking=False)
        self._insert_lru(ei, payload)
        self.stats.misses += 1
        return payload


class LookaheadExpertPredictor:
    """Predicts next-layer active top-k experts from current hidden states for zero-stall async prefetching."""

    @staticmethod
    def predict_next_experts(
        hidden_states: Any,
        next_router_weight: Any,
        *,
        top_k: int = 8,
        oversample: int = 2,
    ) -> list[int]:
        """Project current layer hidden states through Layer L+1's lightweight router to prefetch hot experts."""
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            h = hidden_states.reshape(-1, next_router_weight.shape[-1]).to(
                device=next_router_weight.device, dtype=next_router_weight.dtype
            )
            logits = F.linear(h, next_router_weight)
            k_eff = min(int(next_router_weight.shape[0]), int(top_k) + int(oversample))
            _, indices = torch.topk(logits, k=k_eff, dim=-1)
            return [int(x) for x in torch.unique(indices).tolist()]
