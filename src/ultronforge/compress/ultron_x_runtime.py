"""Runtime helpers & standalone loader publisher for ULTRON-X HSR-Codec v4.0.

Instead of embedding the standalone loader as an un-linted giant string literal, the full
zero-dependency PyTorch runtime lives as a real, tested Python module at
`ultron_x_loader_standalone.py` and is copied directly into every ULTRON-X checkpoint folder.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

STANDALONE_LOADER_PATH = Path(__file__).with_name("ultron_x_loader_standalone.py")
CUDA_SVQ_KERNEL_PATH = Path(__file__).resolve().parents[1] / "kernels" / "csrc" / "ultron_x_svq_fused.cu"
ULTRON_X_LOADER_SOURCE = STANDALONE_LOADER_PATH.read_text(encoding="utf-8")


def _build_base3_lut_runtime(device: Any) -> Any:
    import torch

    rows = []
    for b in range(256):
        if b < 243:
            v = b
            row = []
            for _ in range(5):
                row.append((v % 3) - 1)
                v //= 3
            rows.append(row)
        else:
            rows.append([0, 0, 0, 0, 0])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def _hadamard_matrix_runtime(n: int, device: Any) -> Any:
    import torch

    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _block_hadamard_runtime(x: Any, max_block: int = 128) -> Any:
    dim = x.shape[-1]
    blk = 1
    while blk * 2 <= max_block and dim % (blk * 2) == 0:
        blk *= 2
    if blk <= 1:
        pow2 = 1 << (dim.bit_length() - 1)
        bsz = min(pow2, max_block)
        h = _hadamard_matrix_runtime(bsz, x.device)
        usable = (dim // bsz) * bsz
        out = x.clone()
        out[..., :usable] = (
            x[..., :usable].reshape(*x.shape[:-1], usable // bsz, bsz) @ h
        ).reshape(*x.shape[:-1], usable)
        return out
    h = _hadamard_matrix_runtime(blk, x.device)
    return (x.reshape(*x.shape[:-1], dim // blk, blk) @ h).reshape_as(x)


def _unpack_ternary_planes_runtime(
    packed_planes: list[Any],
    scale_planes: list[Any],
    shape: tuple[int, int],
    group_size: int,
    lut: Any,
) -> Any:
    import torch

    orig_len = shape[0] * shape[1]
    g = min(group_size, max(1, orig_len))
    pad = (-orig_len) % g
    acc = torch.zeros((orig_len + pad) // g, g, dtype=torch.float32, device=lut.device)
    for packed, scales in zip(packed_planes, scale_planes):
        t = lut[packed.to(torch.long)].reshape(-1)[:orig_len]
        if pad:
            t = torch.nn.functional.pad(t, (0, pad))
        acc = acc + t.reshape(-1, g) * scales.float().unsqueeze(1)
    return acc.reshape(-1)[:orig_len].reshape(shape)


def _unpack_ngram_rows_runtime(
    packed_planes: list[Any],
    scale_planes: list[Any],
    row_ids: Any,
    width: int,
    group_size: int,
    hadamard_block: int,
    lut: Any,
) -> Any:
    """Bit-exact O(1) per-row unpacker for Base-3 packed 2D lookup tables (zero full-table decompression!)."""
    import torch

    k = int(row_ids.numel())
    if k == 0:
        return torch.empty((0, width), dtype=torch.float32, device=lut.device)
    ids = row_ids.to(device=lut.device, dtype=torch.long).reshape(-1)
    g = math.gcd(width, min(group_size, max(1, width))) or 1
    groups_per_row = width // g
    start_el = ids * width
    start_byte = torch.div(start_el, 5, rounding_mode="floor")
    bit_offset = start_el - start_byte * 5
    max_bytes = (width + 8) // 5
    byte_range = torch.arange(max_bytes, device=lut.device, dtype=torch.long).unsqueeze(0)
    col_range = torch.arange(width, device=lut.device, dtype=torch.long).unsqueeze(0)
    col_idx = bit_offset.unsqueeze(1) + col_range
    grp_range = torch.arange(groups_per_row, device=lut.device, dtype=torch.long).unsqueeze(0)
    scale_idx = ids.unsqueeze(1) * groups_per_row + grp_range

    acc = torch.zeros((k, width), dtype=torch.float32, device=lut.device)
    for packed, scales in zip(packed_planes, scale_planes):
        p_dev = packed if packed.device == lut.device else packed.to(lut.device)
        s_dev = scales if scales.device == lut.device else scales.to(lut.device)
        b_idx = (start_byte.unsqueeze(1) + byte_range).clamp(max=p_dev.shape[0] - 1)
        trits = lut[p_dev[b_idx].to(torch.long)].reshape(k, max_bytes * 5)
        row_trits = trits.gather(1, col_idx)
        row_sc = s_dev[scale_idx].float()
        acc = acc + (row_trits.reshape(k, groups_per_row, g) * row_sc.unsqueeze(2)).reshape(k, width)

    return _block_hadamard_runtime(acc, max_block=hadamard_block)


def write_ultron_x_hf_loader(output_dir: str | Path) -> Path:
    """Copy `ultron_x_loader_standalone.py` (+ native CUDA C++ SVQ source) into an ULTRON-X checkpoint folder."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "ultron_x_loader.py"
    shutil.copy2(STANDALONE_LOADER_PATH, out)
    if CUDA_SVQ_KERNEL_PATH.exists():
        shutil.copy2(CUDA_SVQ_KERNEL_PATH, out_dir / "ultron_x_svq_fused.cu")
    return out
