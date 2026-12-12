"""Evolutionary Layer-Space Optimizer (inspired by Sakana AI Evolutionary Model Merging).

Jointly optimizes per-layer merge coefficients and layer retention masks to maximize
intelligence score while minimizing model size (Pareto-optimal architecture search).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class LayerGenome:
    """Candidate merge + depth-pruning genome across all transformer layers."""

    layer_weights: np.ndarray  # shape: (num_layers, num_donors), rows normalized
    layer_keep_mask: np.ndarray  # shape: (num_layers,), bool
    lambda_scale: float = 1.0

    def active_layer_ratio(self) -> float:
        return float(np.mean(self.layer_keep_mask))

    def to_per_layer_weight_dict(self) -> dict[int, list[float]]:
        return {i: [float(x) for x in self.layer_weights[i]] for i in range(self.layer_weights.shape[0])}

    def dropped_layer_indices(self) -> list[int]:
        return [int(i) for i, keep in enumerate(self.layer_keep_mask) if not keep]


@dataclass
class EvolutionGenerationStat:
    generation: int
    best_fitness: float
    best_intelligence: float
    best_size_ratio: float
    mean_fitness: float
    active_layers: int


@dataclass
class EvolutionResult:
    best_genome: LayerGenome
    best_fitness: float
    best_intelligence: float
    best_size_ratio: float
    history: list[EvolutionGenerationStat] = field(default_factory=list)
    pareto_front: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "best_fitness": round(self.best_fitness, 4),
            "best_intelligence": round(self.best_intelligence, 4),
            "best_size_ratio": round(self.best_size_ratio, 4),
            "dropped_layers": self.best_genome.dropped_layer_indices(),
            "lambda_scale": round(self.best_genome.lambda_scale, 3),
            "per_layer_weights": self.best_genome.to_per_layer_weight_dict(),
            "history": [
                {
                    "generation": h.generation,
                    "best_fitness": round(h.best_fitness, 4),
                    "best_intelligence": round(h.best_intelligence, 4),
                    "best_size_ratio": round(h.best_size_ratio, 4),
                    "mean_fitness": round(h.mean_fitness, 4),
                    "active_layers": h.active_layers,
                }
                for h in self.history
            ],
            "pareto_front": self.pareto_front,
        }


class EvolutionaryMergeOptimizer:
    """Adaptive (mu + lambda) Evolutionary Strategy for joint per-layer merging & depth compression."""

    def __init__(
        self,
        num_layers: int,
        num_donors: int,
        *,
        population_size: int = 8,
        generations: int = 12,
        size_penalty: float = 0.15,
        allow_layer_drop: bool = True,
        protect_first_n: int = 1,
        protect_last_n: int = 1,
        seed: int = 42,
    ) -> None:
        self.num_layers = num_layers
        self.num_donors = max(1, num_donors)
        self.population_size = max(4, population_size)
        self.generations = max(2, generations)
        self.size_penalty = size_penalty
        self.allow_layer_drop = allow_layer_drop
        self.protect_first_n = protect_first_n
        self.protect_last_n = protect_last_n
        self.rng = np.random.default_rng(seed)

    def _normalize_weights(self, raw: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw, 0.02, 5.0)
        row_sums = np.sum(clipped, axis=1, keepdims=True)
        return (clipped / np.maximum(row_sums, 1e-8)).astype(np.float32)

    def _random_genome(self) -> LayerGenome:
        raw = self.rng.uniform(0.2, 1.0, size=(self.num_layers, self.num_donors))
        mask = np.ones(self.num_layers, dtype=bool)
        if self.allow_layer_drop and self.num_layers > (self.protect_first_n + self.protect_last_n + 1):
            for i in range(self.protect_first_n, self.num_layers - self.protect_last_n):
                if self.rng.random() < 0.12:
                    mask[i] = False
        return LayerGenome(
            layer_weights=self._normalize_weights(raw),
            layer_keep_mask=mask,
            lambda_scale=float(self.rng.uniform(0.85, 1.25)),
        )

    def _mutate(self, parent: LayerGenome, sigma: float) -> LayerGenome:
        noise = self.rng.normal(0.0, sigma, size=parent.layer_weights.shape)
        w = self._normalize_weights(parent.layer_weights + noise)
        mask = parent.layer_keep_mask.copy()
        if self.allow_layer_drop and self.num_layers > (self.protect_first_n + self.protect_last_n + 1):
            if self.rng.random() < 0.35:
                idx = int(self.rng.integers(self.protect_first_n, self.num_layers - self.protect_last_n))
                mask[idx] = not mask[idx]
                # Ensure at least 50% of layers remain active
                if np.mean(mask) < 0.5:
                    mask[idx] = True
        lam = float(np.clip(parent.lambda_scale + self.rng.normal(0.0, sigma * 0.4), 0.5, 1.8))
        return LayerGenome(layer_weights=w, layer_keep_mask=mask, lambda_scale=lam)

    def _crossover(self, a: LayerGenome, b: LayerGenome) -> LayerGenome:
        cut = int(self.rng.integers(1, max(2, self.num_layers)))
        w = np.vstack([a.layer_weights[:cut], b.layer_weights[cut:]])
        mask = np.concatenate([a.layer_keep_mask[:cut], b.layer_keep_mask[cut:]])
        lam = 0.5 * (a.lambda_scale + b.lambda_scale)
        return LayerGenome(layer_weights=self._normalize_weights(w), layer_keep_mask=mask, lambda_scale=lam)

    def optimize(
        self,
        evaluator: Callable[[LayerGenome], float],
    ) -> EvolutionResult:
        """Run evolutionary search. `evaluator(genome)` must return intelligence score in [0, 100]."""
        # Seed population with uniform baseline + random explorers
        uniform = LayerGenome(
            layer_weights=np.full((self.num_layers, self.num_donors), 1.0 / self.num_donors, dtype=np.float32),
            layer_keep_mask=np.ones(self.num_layers, dtype=bool),
            lambda_scale=1.0,
        )
        population = [uniform] + [self._random_genome() for _ in range(self.population_size - 1)]

        history: list[EvolutionGenerationStat] = []
        archive: list[tuple[float, float]] = []  # (size_ratio, intelligence)
        best_overall: tuple[float, float, float, LayerGenome] | None = None
        sigma = 0.22

        for gen in range(1, self.generations + 1):
            scored: list[tuple[float, float, float, LayerGenome]] = []
            for genome in population:
                intel = float(evaluator(genome))
                size_ratio = genome.active_layer_ratio()
                # Multi-objective fitness: maximize intelligence, reward smaller size_ratio
                fitness = intel - (self.size_penalty * 100.0 * size_ratio)
                scored.append((fitness, intel, size_ratio, genome))
                archive.append((size_ratio, intel))

            scored.sort(key=lambda x: x[0], reverse=True)
            top_fit, top_intel, top_size, top_genome = scored[0]

            if best_overall is None or top_fit > best_overall[0]:
                best_overall = scored[0]
                sigma = max(0.06, sigma * 0.92)
            else:
                sigma = min(0.35, sigma * 1.08)

            history.append(
                EvolutionGenerationStat(
                    generation=gen,
                    best_fitness=top_fit,
                    best_intelligence=top_intel,
                    best_size_ratio=top_size,
                    mean_fitness=float(np.mean([s[0] for s in scored])),
                    active_layers=int(np.sum(top_genome.layer_keep_mask)),
                )
            )

            # Produce next generation via elitism + crossover + mutation
            elites = [s[3] for s in scored[: max(2, self.population_size // 3)]]
            next_pop: list[LayerGenome] = list(elites)
            while len(next_pop) < self.population_size:
                p1 = elites[int(self.rng.integers(0, len(elites)))]
                p2 = elites[int(self.rng.integers(0, len(elites)))]
                child = self._crossover(p1, p2) if self.num_layers > 1 else p1
                next_pop.append(self._mutate(child, sigma))
            population = next_pop

        assert best_overall is not None
        # Compute non-dominated Pareto front (lower size_ratio & higher intelligence)
        pareto: list[dict[str, float]] = []
        for s_r, intel in sorted(archive, key=lambda x: (x[0], -x[1])):
            if not pareto or intel > pareto[-1]["intelligence"]:
                pareto.append({"size_ratio": round(s_r, 4), "intelligence": round(intel, 4)})

        return EvolutionResult(
            best_genome=best_overall[3],
            best_fitness=best_overall[0],
            best_intelligence=best_overall[1],
            best_size_ratio=best_overall[2],
            history=history,
            pareto_front=pareto,
        )
