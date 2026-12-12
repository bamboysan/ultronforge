"""Out-of-core streaming safetensors reader, sharded writer, and synthetic checkpoint factory."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


@dataclass
class CheckpointStats:
    """Summary metadata of a safetensors checkpoint."""

    path: str
    num_tensors: int
    total_params: int
    total_bytes: int
    num_shards: int
    num_layers: int

    @property
    def total_mb(self) -> float:
        return round(self.total_bytes / (1024**2), 3)

    @property
    def total_gb(self) -> float:
        return round(self.total_bytes / (1024**3), 4)


def dequantize_fp8_blockwise(
    weight: np.ndarray,
    scale_inv: np.ndarray,
    block_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """On-the-fly block-wise FP8 dequantization (`W_fp32 = W_fp8 * scale_inv[i//bh, j//bw]`).

    Handles modern frontier checkpoints (e.g. DeepSeek-V3/R1, Kimi, FP8-native releases) cleanly
    even when matrix dimensions are not exact multiples of block_size.
    """
    w = weight.astype(np.float32)
    s = scale_inv.astype(np.float32)
    if s.ndim == 0 or s.size == 1:
        return (w * float(s.reshape(-1)[0])).astype(np.float32)

    rows, cols = w.shape
    sr, sc = s.shape
    bh = max(1, int(np.ceil(rows / sr))) if sr > 0 else block_size[0]
    bw = max(1, int(np.ceil(cols / sc))) if sc > 0 else block_size[1]
    expanded = np.repeat(np.repeat(s, bh, axis=0), bw, axis=1)[:rows, :cols]
    return (w * expanded).astype(np.float32)


class SafetensorsCheckpoint:
    """Memory-mapped, tensor-by-tensor reader supporting single & sharded safetensors models."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.dir = Path(checkpoint_dir)
        if not self.dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.dir}")

        self.weight_map: dict[str, Path] = {}
        self.shard_files: list[Path] = []
        self._discover_shards()

    def _discover_shards(self) -> None:
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            wmap: dict[str, str] = index_data.get("weight_map", {})
            seen: set[Path] = set()
            for key, shard_name in wmap.items():
                shard_path = self.dir / shard_name
                self.weight_map[key] = shard_path
                if shard_path not in seen:
                    seen.add(shard_path)
                    self.shard_files.append(shard_path)
            return

        single_file = self.dir / "model.safetensors"
        candidates = [single_file] if single_file.exists() else sorted(self.dir.glob("*.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"No .safetensors files found in {self.dir}")

        self.shard_files = candidates
        for shard in candidates:
            with safe_open(str(shard), framework="numpy") as f:
                for key in f.keys():
                    self.weight_map[key] = shard

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str) -> np.ndarray:
        """Load a single tensor on demand, automatically dequantizing FP8 block-wise weights if present."""
        shard = self.weight_map[key]
        with safe_open(str(shard), framework="numpy") as f:
            arr = f.get_tensor(key)

        scale_key = f"{key}_scale_inv"
        if scale_key in self.weight_map and arr.ndim == 2:
            with safe_open(str(self.weight_map[scale_key]), framework="numpy") as sf:
                scale_inv = sf.get_tensor(scale_key)
            return dequantize_fp8_blockwise(arr, scale_inv)
        return arr

    def iter_tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        """Stream all tensors shard-by-shard to minimize file handle churn & peak RAM."""
        by_shard: dict[Path, list[str]] = {}
        for key, shard in self.weight_map.items():
            by_shard.setdefault(shard, []).append(key)

        for shard, keys in by_shard.items():
            with safe_open(str(shard), framework="numpy") as f:
                for key in keys:
                    yield key, f.get_tensor(key)

    def load_config(self) -> dict[str, Any]:
        cfg_path = self.dir / "config.json"
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        return {}

    def infer_num_layers(self) -> int:
        cfg = self.load_config()
        if "num_hidden_layers" in cfg:
            return int(cfg["num_hidden_layers"])
        max_layer = -1
        for key in self.weight_map:
            parts = key.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    max_layer = max(max_layer, int(parts[i + 1]))
        return max_layer + 1 if max_layer >= 0 else 0

    def stats(self) -> CheckpointStats:
        total_params = 0
        total_bytes = 0
        for shard in self.shard_files:
            with safe_open(str(shard), framework="numpy") as f:
                for key in f.keys():
                    sl = f.get_slice(key)
                    shape = sl.get_shape()
                    n = int(np.prod(shape)) if shape else 1
                    total_params += n
            total_bytes += shard.stat().st_size
        return CheckpointStats(
            path=str(self.dir),
            num_tensors=len(self.weight_map),
            total_params=total_params,
            total_bytes=total_bytes,
            num_shards=len(self.shard_files),
            num_layers=self.infer_num_layers(),
        )


@dataclass
class ShardedSafetensorsWriter:
    """Streams output tensors into size-bounded safetensors shards + HF index manifest."""

    output_dir: Path
    max_shard_size_bytes: int = int(4.0 * 1024**3)
    metadata: dict[str, str] = field(default_factory=lambda: {"format": "pt", "forged_by": "UltronForge"})

    _buffer: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    _buffer_bytes: int = field(default=0, init=False)
    _temp_shards: list[tuple[Path, list[str]]] = field(default_factory=list, init=False)
    _total_bytes: int = field(default=0, init=False)
    _total_params: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def add_tensor(self, name: str, tensor: np.ndarray) -> None:
        arr = np.ascontiguousarray(tensor)
        nbytes = int(arr.nbytes)
        if self._buffer and (self._buffer_bytes + nbytes > self.max_shard_size_bytes):
            self._flush_shard()
        self._buffer[name] = arr
        self._buffer_bytes += nbytes
        self._total_bytes += nbytes
        self._total_params += int(arr.size)

    def _flush_shard(self) -> None:
        if not self._buffer:
            return
        idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".shard_tmp_{idx:05d}.safetensors"
        save_file(self._buffer, str(tmp_path), metadata=self.metadata)
        self._temp_shards.append((tmp_path, list(self._buffer.keys())))
        self._buffer.clear()
        self._buffer_bytes = 0

    def finalize(
        self,
        config: Optional[dict[str, Any]] = None,
        copy_auxiliary_from: Optional[Path] = None,
        manifest: Optional[dict[str, Any]] = None,
    ) -> CheckpointStats:
        self._flush_shard()
        num_shards = len(self._temp_shards)
        weight_map: dict[str, str] = {}

        if num_shards == 1:
            tmp_path, keys = self._temp_shards[0]
            final_path = self.output_dir / "model.safetensors"
            if final_path.exists():
                final_path.unlink()
            tmp_path.rename(final_path)
            for k in keys:
                weight_map[k] = "model.safetensors"
        else:
            for i, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
                final_name = f"model-{i:05d}-of-{num_shards:05d}.safetensors"
                final_path = self.output_dir / final_name
                if final_path.exists():
                    final_path.unlink()
                tmp_path.rename(final_path)
                for k in keys:
                    weight_map[k] = final_name

            index_obj = {
                "metadata": {"total_size": self._total_bytes, "forged_by": "UltronForge"},
                "weight_map": weight_map,
            }
            (self.output_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_obj, indent=2), encoding="utf-8"
            )

        if copy_auxiliary_from is not None:
            aux_dir = Path(copy_auxiliary_from)
            for fname in [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
                "tokenizer.model",
                "generation_config.json",
            ]:
                src = aux_dir / fname
                if src.exists():
                    shutil.copy2(src, self.output_dir / fname)

        if config is not None:
            (self.output_dir / "config.json").write_text(
                json.dumps(config, indent=2), encoding="utf-8"
            )

        if manifest is not None:
            (self.output_dir / "ultron_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

        return SafetensorsCheckpoint(self.output_dir).stats()


def create_synthetic_checkpoint(
    output_dir: str | Path,
    *,
    num_layers: int = 6,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    vocab_size: int = 256,
    seed: int = 42,
    specialist_bias: Optional[dict[str, float]] = None,
    base_checkpoint: Optional[str | Path] = None,
    delta_scale: float = 0.08,
    dtype: str = "float32",
) -> CheckpointStats:
    """Create a realistic Llama/Qwen-style mini-transformer safetensors checkpoint for local tests/demos."""
    rng = np.random.default_rng(seed)
    np_dtype = np.float16 if dtype == "float16" else np.float32
    base_ckpt = SafetensorsCheckpoint(base_checkpoint) if base_checkpoint is not None else None
    bias_map = specialist_bias or {}

    def make_weight(key: str, shape: tuple[int, ...], std: float = 0.04) -> np.ndarray:
        if base_ckpt is not None and base_ckpt.has_key(key):
            base_w = base_ckpt.get_tensor(key).astype(np.float32)
            # Structured low-rank + sparse task delta simulating domain fine-tuning
            delta = rng.normal(0.0, std * delta_scale, size=shape).astype(np.float32)
            for tag, boost in bias_map.items():
                if tag in key:
                    delta *= boost
            return (base_w + delta).astype(np_dtype)
        arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        if len(shape) == 2 and shape[0] >= 16 and shape[1] >= 16:
            # Give matrices realistic low-rank spectral decay so SVD/pruning behave like real LLMs!
            u, s, vt = np.linalg.svd(arr, full_matrices=False)
            decay = np.exp(-np.linspace(0.0, 2.8, len(s))).astype(np.float32)
            arr = (u * (s * decay)) @ vt
        return arr.astype(np_dtype)

    writer = ShardedSafetensorsWriter(Path(output_dir))
    writer.add_tensor("model.embed_tokens.weight", make_weight("model.embed_tokens.weight", (vocab_size, hidden_size)))

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        # Make middle layers slightly more redundant (mirrors real transformer Block Influence curves!)
        redundancy = 0.35 if (num_layers >= 4 and layer_idx == num_layers // 2) else 1.0
        for proj, shape in [
            ("self_attn.q_proj.weight", (hidden_size, hidden_size)),
            ("self_attn.k_proj.weight", (hidden_size, hidden_size)),
            ("self_attn.v_proj.weight", (hidden_size, hidden_size)),
            ("self_attn.o_proj.weight", (hidden_size, hidden_size)),
            ("mlp.gate_proj.weight", (intermediate_size, hidden_size)),
            ("mlp.up_proj.weight", (intermediate_size, hidden_size)),
            ("mlp.down_proj.weight", (hidden_size, intermediate_size)),
        ]:
            w = make_weight(f"{prefix}.{proj}", shape, std=0.05 * redundancy)
            writer.add_tensor(f"{prefix}.{proj}", w)

        writer.add_tensor(f"{prefix}.input_layernorm.weight", np.ones((hidden_size,), dtype=np_dtype))
        writer.add_tensor(f"{prefix}.post_attention_layernorm.weight", np.ones((hidden_size,), dtype=np_dtype))

    writer.add_tensor("model.norm.weight", np.ones((hidden_size,), dtype=np_dtype))
    writer.add_tensor("lm_head.weight", make_weight("lm_head.weight", (vocab_size, hidden_size)))

    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab_size,
        "torch_dtype": dtype,
    }
    return writer.finalize(config=config)
