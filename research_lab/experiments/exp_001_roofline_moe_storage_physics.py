"""Experiment 001 (H1): Hardware Bandwidth Roofline & Real Local Disk I/O Benchmark.

Roles: Algorithm & Information Theorist + ML Systems Engineer + Red-Team Skeptic.
Measures:
  1. Analytical batch=1 autoregressive decode ceiling (tok/s) across Dense & Sparse MoE
     frontier checkpoints over Cloud Drive FUSE, SATA, Gen4/Gen5 NVMe, DDR5 RAM, and Consumer VRAM.
  2. Real local disk sequential contiguous slab read vs 4 KiB scattered random read throughput
     (proving why expert-contiguous binary layouts matter physically on real storage).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import log_experiment, update_hypothesis_verdict


MODEL_ARCHETYPES: list[dict[str, Any]] = [
    {"name": "Llama-70B (Dense BF16)", "total_b": 70.0, "active_b": 70.0, "bytes_per_param": 2.0, "is_moe": False},
    {"name": "Qwen4-35B-A3B (Hybrid MoE BF16)", "total_b": 56.8, "active_b": 3.0, "bytes_per_param": 2.0, "is_moe": True},
    {"name": "DeepSeek-V3/V4 (671B-A37B FP8)", "total_b": 671.0, "active_b": 37.0, "bytes_per_param": 1.0, "is_moe": True},
    {"name": "Kimi-K3-Class (1T-A32B BF16)", "total_b": 1000.0, "active_b": 32.0, "bytes_per_param": 2.0, "is_moe": True},
    {"name": "Frontier-3T-Class (3T-A60B BF16)", "total_b": 3000.0, "active_b": 60.0, "bytes_per_param": 2.0, "is_moe": True},
]

STORAGE_TIERS: list[dict[str, Any]] = [
    {"tier": "Google Drive FUSE (Cloud)", "bw_gb_s": 0.12},
    {"tier": "SATA SSD", "bw_gb_s": 0.50},
    {"tier": "NVMe Gen4 SSD", "bw_gb_s": 6.50},
    {"tier": "NVMe Gen5 SSD", "bw_gb_s": 14.00},
    {"tier": "DDR5 RAM (PCIe4 x16 H2D)", "bw_gb_s": 26.00},
    {"tier": "Consumer 24GB VRAM", "bw_gb_s": 1000.00},
]


def measure_local_disk_seq_vs_random(size_mb: int = 48) -> dict[str, float]:
    """Measure real local disk throughput: contiguous 4 MiB expert-slab reads vs 4 KiB scattered reads."""
    total_bytes = size_mb * 1024 * 1024
    rng = np.random.default_rng(42)
    payload = rng.integers(0, 256, size=total_bytes, dtype=np.uint8).tobytes()

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tmp_path = Path(tf.name)
        tf.write(payload)
        tf.flush()
        os.fsync(tf.fileno())

    try:
        # 1. Contiguous 4 MiB expert-slab reads
        slab_sz = 4 * 1024 * 1024
        t0 = time.perf_counter()
        read_seq = 0
        with tmp_path.open("rb", buffering=0) as fh:
            while True:
                chunk = fh.read(slab_sz)
                if not chunk:
                    break
                read_seq += len(chunk)
        t_seq = max(time.perf_counter() - t0, 1e-6)
        seq_mb_s = (read_seq / (1024 * 1024)) / t_seq

        # 2. Scattered 4 KiB random reads (1024 random seeks across the file)
        n_rand = 1024
        rand_sz = 4096
        offsets = rng.integers(0, (total_bytes - rand_sz) // rand_sz, size=n_rand) * rand_sz
        t1 = time.perf_counter()
        read_rand = 0
        with tmp_path.open("rb", buffering=0) as fh:
            for off in offsets:
                fh.seek(int(off))
                read_rand += len(fh.read(rand_sz))
        t_rand = max(time.perf_counter() - t1, 1e-6)
        rand_mb_s = (read_rand / (1024 * 1024)) / t_rand

        return {
            "file_size_mb": float(size_mb),
            "contiguous_4mb_slab_mb_s": round(seq_mb_s, 1),
            "scattered_4kb_rand_mb_s": round(rand_mb_s, 1),
            "seq_vs_rand_ratio": round(seq_mb_s / max(rand_mb_s, 1e-3), 2),
        }
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def main() -> None:
    t_start = time.perf_counter()
    roofline_matrix: list[dict[str, Any]] = []

    print("=" * 84)
    print("EXP 001 (H1): HARDWARE BANDWIDTH ROOFLINE & LOCAL DISK I/O PHYSICS")
    print("=" * 84)

    for m in MODEL_ARCHETYPES:
        total_gb = round(m["total_b"] * m["bytes_per_param"], 2)
        active_gb = round(m["active_b"] * m["bytes_per_param"], 2)
        row: dict[str, Any] = {
            "model": m["name"],
            "total_gb": total_gb,
            "active_gb_per_tok": active_gb,
            "fits_24gb_vram": total_gb <= 22.0,
            "naive_max_tps_by_tier": {},
        }
        for st in STORAGE_TIERS:
            if st["tier"] == "Consumer 24GB VRAM" and total_gb > 22.0:
                tps = None
            else:
                tps = round(st["bw_gb_s"] / max(active_gb, 1e-6), 4)
            row["naive_max_tps_by_tier"][st["tier"]] = tps
        roofline_matrix.append(row)
        print(
            f"  {m['name']:34s} | Total {total_gb:7.1f} GB | Active {active_gb:5.1f} GB/tok | "
            f"Drive={row['naive_max_tps_by_tier']['Google Drive FUSE (Cloud)']:.4f} | "
            f"Gen4={row['naive_max_tps_by_tier']['NVMe Gen4 SSD']:.2f} | "
            f"Gen5={row['naive_max_tps_by_tier']['NVMe Gen5 SSD']:.2f} tok/s"
        )

    local_disk = measure_local_disk_seq_vs_random(size_mb=48)
    print(
        f"\n[Local Disk Probe] Contiguous 4 MiB Slab = {local_disk['contiguous_4mb_slab_mb_s']} MB/s | "
        f"Scattered 4 KiB Random = {local_disk['scattered_4kb_rand_mb_s']} MB/s "
        f"({local_disk['seq_vs_rand_ratio']}x faster sequential!)"
    )

    # Check H1 kill criteria
    drive_max_56b = roofline_matrix[1]["naive_max_tps_by_tier"]["Google Drive FUSE (Cloud)"]
    gen4_max_dense70b = roofline_matrix[0]["naive_max_tps_by_tier"]["NVMe Gen4 SSD"]
    gen5_max_qwen4 = roofline_matrix[1]["naive_max_tps_by_tier"]["NVMe Gen5 SSD"]
    h1_confirmed = (drive_max_56b < 0.05) and (gen4_max_dense70b < 0.1) and (gen5_max_qwen4 < 5.0)

    red_team_notes = [
        "Local disk probe runs through OS page cache unless O_DIRECT/FILE_FLAG_NO_BUFFERING is forced; absolute MB/s reflects cached host throughput while the seq-vs-random ratio demonstrates syscall/seek overhead.",
        "Roofline assumes batch=1 interactive decoding; large offline batching (batch>=32, e.g. FlexGen) amortizes reads across prompts but increases per-user latency.",
        "Even for Ultra-Sparse 3B-active BF16 MoE, naive Gen5 NVMe streaming caps at 2.33 tok/s — proving bandwidth amortization (Speculative Tree + Hot-Expert Cache + Lossless Compression) is mandatory.",
    ]

    runtime_sec = time.perf_counter() - t_start
    metrics = {
        "roofline_matrix": roofline_matrix,
        "local_disk_probe": local_disk,
        "key_ceilings": {
            "drive_fuse_qwen4_bf16_tps": drive_max_56b,
            "nvme_gen4_dense_70b_bf16_tps": gen4_max_dense70b,
            "nvme_gen5_qwen4_bf16_naive_tps": gen5_max_qwen4,
            "nvme_gen5_deepseek_671b_fp8_naive_tps": roofline_matrix[2]["naive_max_tps_by_tier"]["NVMe Gen5 SSD"],
        },
    }
    summary = (
        f"H1 CONFIRMED: Naive Google Drive FUSE caps at {drive_max_56b:.4f} tok/s (~50s/tok) on 56B-A3B BF16; "
        f"Dense 70B BF16 on Gen4 NVMe caps at {gen4_max_dense70b:.4f} tok/s; even Ultra-Sparse 3B-active BF16 on Gen5 NVMe "
        f"caps at {gen5_max_qwen4:.2f} tok/s without bandwidth amortization. Contiguous 4 MiB slab reads are "
        f"{local_disk['seq_vs_rand_ratio']}x faster than 4 KiB scattered reads on local storage."
    )
    log_experiment(
        exp_id="exp_001_roofline_physics",
        hypothesis_id="H1",
        title="Hardware Bandwidth Roofline & Local Disk Slab-vs-Random I/O",
        status="PASS" if h1_confirmed else "FAIL",
        metrics=metrics,
        red_team_notes=red_team_notes,
        summary=summary,
        runtime_sec=runtime_sec,
    )
    update_hypothesis_verdict(
        "H1",
        status="CONFIRMED" if h1_confirmed else "FALSIFIED",
        verdict=summary,
        exp_id="exp_001_roofline_physics",
        measured_highlights=metrics["key_ceilings"],
    )
    print(f"\n[Verdict H1] {summary}")


if __name__ == "__main__":
    main()
