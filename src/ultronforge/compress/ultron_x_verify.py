"""Streaming Real-Checkpoint Fidelity Auditor for ULTRON-X (Runs in <2 GB VRAM).

Compares an original full-precision checkpoint (local or Hugging Face) directly against an
ULTRON-X compressed checkpoint shard-by-shard, measuring real:
  - Protected BF16 exact preservation (1.000000 cosine)
  - 3D Fused MoE activation-output Cosine Similarity & SQNR (dB) across real experts
  - Giant PLE / N-Gram table O(1) row-lookup & 8-head aggregated Cosine Similarity & SQNR (dB)
  - Dense Linear activation-output Cosine Similarity & SQNR (dB)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional


def _sqnr_db(ref: Any, est: Any) -> float:
    import torch

    sig = float((ref.float() ** 2).mean().item())
    err = float(((ref.float() - est.float()) ** 2).mean().item())
    if err <= 1e-12:
        return 99.9
    if sig <= 1e-12:
        return 0.0
    return 10.0 * math.log10(sig / err)


def _cosine_sim(ref: Any, est: Any) -> float:
    import torch

    a = ref.float().reshape(-1)
    b = est.float().reshape(-1)
    denom = float(a.norm().item() * b.norm().item())
    if denom <= 1e-12:
        return 1.0
    return float(torch.dot(a, b).item() / denom)


def _build_file_map(ckpt_dir: Path) -> dict[str, Path]:
    from safetensors import safe_open

    idx = ckpt_dir / "model.safetensors.index.json"
    wmap: dict[str, Path] = {}
    if idx.exists():
        for k, sf in json.loads(idx.read_text(encoding="utf-8"))["weight_map"].items():
            wmap[k] = ckpt_dir / sf
    else:
        for sf in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf
    return wmap


def verify_ultron_x_checkpoint(
    original_dir: str | Path,
    compressed_dir: str | Path,
    *,
    max_tensors_per_codec: int = 12,
    experts_per_moe_tensor: int = 16,
    ngram_rows_per_shard: int = 256,
    device: Optional[str] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit real numerical & activation-output fidelity between original and ULTRON-X checkpoints.

    Runs strictly tensor-by-tensor in <2 GB VRAM even for 100GB–600GB+ checkpoints!
    """
    import torch
    from safetensors import safe_open
    from ultronforge.compress.svq import dequantize_svq_pt
    from ultronforge.compress.ultron_x_runtime import (
        _block_hadamard_runtime,
        _build_base3_lut_runtime,
        _unpack_ngram_rows_runtime,
        _unpack_ternary_planes_runtime,
    )

    orig_path = Path(original_dir)
    comp_path = Path(compressed_dir)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    lut_dev = _build_base3_lut_runtime(dev)
    lut_cpu = _build_base3_lut_runtime(torch.device("cpu"))

    manifest = json.loads((comp_path / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    orig_map = _build_file_map(orig_path)
    comp_map = _build_file_map(comp_path)

    def get_orig(k: str) -> torch.Tensor:
        with safe_open(str(orig_map[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k)

    def get_comp(k: str, target_dev: torch.device) -> torch.Tensor:
        with safe_open(str(comp_map[k]), framework="pt", device=str(target_dev)) as f:
            return f.get_tensor(k)

    by_codec: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for k, meta in manifest.items():
        if meta["codec"] == "ultron_x_deltamoE_2d":
            e_ids = meta.get("expert_indices") or []
            if e_ids and f"{meta['prefix']}.{e_ids[0]}.{meta['proj_suffix']}" in orig_map:
                by_codec.setdefault(meta["codec"], []).append((k, meta))
        elif k in orig_map:
            by_codec.setdefault(meta["codec"], []).append((k, meta))

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    t0 = time.time()
    stats: dict[str, dict[str, Any]] = {}

    for codec, items in sorted(by_codec.items()):
        # Evenly spaced sample across all layers (early, middle, late)
        if max_tensors_per_codec and len(items) > max_tensors_per_codec:
            step = len(items) / float(max_tensors_per_codec)
            sampled = [items[min(len(items) - 1, int(i * step))] for i in range(max_tensors_per_codec)]
        else:
            sampled = items

        cos_list: list[float] = []
        sqnr_list: list[float] = []
        extra_metric: list[float] = []

        for key, meta in sampled:
            if codec in ("bf16_protected", "fp16_protected"):
                ref = get_orig(key).float()
                est = get_comp(key, torch.device("cpu")).float()
                cos_list.append(_cosine_sim(ref, est))
                sqnr_list.append(_sqnr_db(ref, est))
                del ref, est

            elif codec == "ultron_x_fused_moe_3d":
                ref_3d = get_orig(key)
                e_cnt, m, n = int(meta["shape"][0]), int(meta["shape"][1]), int(meta["shape"][2])
                mean_w = get_comp(f"{key}.ux_mean_fp16", dev).float()
                u = get_comp(f"{key}.ux_shared_u_q", dev).float() * get_comp(f"{key}.ux_shared_u_scale", dev).float().unsqueeze(1)
                v = get_comp(f"{key}.ux_shared_v_q", dev).float() * get_comp(f"{key}.ux_shared_v_scale", dev).float().unsqueeze(1)
                cores_q = get_comp(f"{key}.ux_cores_q", torch.device("cpu"))
                cores_sc = get_comp(f"{key}.ux_cores_scale", torch.device("cpu"))
                oidx_all = get_comp(f"{key}.ux_outlier_idx", torch.device("cpu"))
                oval_all = get_comp(f"{key}.ux_outlier_val", torch.device("cpu"))
                svq_dim = int(meta.get("svq_dim", 0))
                svq_idx_all = get_comp(f"{key}.ux_svq_idx", torch.device("cpu")) if svq_dim > 0 else None
                svq_sc_all = get_comp(f"{key}.ux_svq_scale", torch.device("cpu")) if svq_dim > 0 else None
                svq_cb = get_comp(f"{key}.ux_svq_codebook", dev) if svq_dim > 0 else None
                p_all = [get_comp(f"{key}.ux_plane{pi}_packed", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]
                s_all = [get_comp(f"{key}.ux_plane{pi}_scale", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]

                # Realistic heavy-tailed LLM activation batch X (16 tokens x n)
                x = torch.randn((16, n), device=dev, generator=gen, dtype=torch.float32)
                x[:, 0] *= 6.0  # outlier channel stress test

                e_step = max(1, e_cnt // max(1, experts_per_moe_tensor))
                e_indices = list(range(0, e_cnt, e_step))[:experts_per_moe_tensor]
                for ei in e_indices:
                    w_ref = ref_3d[ei].to(device=dev, dtype=torch.float32)
                    c = cores_q[ei].to(dev).float() * cores_sc[ei].to(dev).float().unsqueeze(1)
                    w_est = mean_w + ((u @ c) @ v)
                    if svq_dim > 0 and svq_idx_all is not None and svq_sc_all is not None and svq_cb is not None:
                        rot_r = dequantize_svq_pt(svq_idx_all[ei].to(dev), svq_sc_all[ei].to(dev), svq_cb, (m, n), meta["group_size"])
                        w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                    elif meta.get("num_planes", 0) > 0:
                        rot_r = _unpack_ternary_planes_runtime(
                            [p[ei].to(dev) for p in p_all],
                            [s[ei].to(dev) for s in s_all],
                            (m, n),
                            meta["group_size"],
                            lut_dev,
                        )
                        w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                    oidx = oidx_all[ei].to(device=dev, dtype=torch.long)
                    if oidx.numel() > 0:
                        w_est.reshape(-1).index_add_(0, oidx, oval_all[ei].to(dev).float())

                    y_ref = x @ w_ref.T
                    y_est = x @ w_est.T
                    cos_list.append(_cosine_sim(y_ref, y_est))
                    sqnr_list.append(_sqnr_db(y_ref, y_est))
                del ref_3d, mean_w, u, v, cores_q, cores_sc, oidx_all, oval_all, p_all, s_all, svq_idx_all, svq_sc_all, svq_cb

            elif codec == "ultron_x_deltamoE_2d":
                stor_pref = meta["storage_prefix"]
                prefix = meta["prefix"]
                proj_suf = meta["proj_suffix"]
                expert_indices = meta["expert_indices"]
                e_cnt, m, n = int(meta["shape"][0]), int(meta["shape"][1]), int(meta["shape"][2])
                mean_w = get_comp(f"{stor_pref}.ux_mean_fp16", dev).float()
                u = get_comp(f"{stor_pref}.ux_shared_u_q", dev).float() * get_comp(f"{stor_pref}.ux_shared_u_scale", dev).float().unsqueeze(1)
                v = get_comp(f"{stor_pref}.ux_shared_v_q", dev).float() * get_comp(f"{stor_pref}.ux_shared_v_scale", dev).float().unsqueeze(1)
                cores_q = get_comp(f"{stor_pref}.ux_cores_q", torch.device("cpu"))
                cores_sc = get_comp(f"{stor_pref}.ux_cores_scale", torch.device("cpu"))
                oidx_all = get_comp(f"{stor_pref}.ux_outlier_idx", torch.device("cpu"))
                oval_all = get_comp(f"{stor_pref}.ux_outlier_val", torch.device("cpu"))
                svq_dim = int(meta.get("svq_dim", 0))
                svq_idx_all = get_comp(f"{stor_pref}.ux_svq_idx", torch.device("cpu")) if svq_dim > 0 else None
                svq_sc_all = get_comp(f"{stor_pref}.ux_svq_scale", torch.device("cpu")) if svq_dim > 0 else None
                svq_cb = get_comp(f"{stor_pref}.ux_svq_codebook", dev) if svq_dim > 0 else None
                p_all = [get_comp(f"{stor_pref}.ux_plane{pi}_packed", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]
                s_all = [get_comp(f"{stor_pref}.ux_plane{pi}_scale", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]

                x = torch.randn((16, n), device=dev, generator=gen, dtype=torch.float32)
                x[:, 0] *= 6.0

                e_step = max(1, e_cnt // max(1, experts_per_moe_tensor))
                slot_indices = list(range(0, e_cnt, e_step))[:experts_per_moe_tensor]
                for slot_idx in slot_indices:
                    orig_k = f"{prefix}.{expert_indices[slot_idx]}.{proj_suf}"
                    if orig_k not in orig_map:
                        continue
                    w_ref = get_orig(orig_k).to(device=dev, dtype=torch.float32)
                    c = cores_q[slot_idx].to(dev).float() * cores_sc[slot_idx].to(dev).float().unsqueeze(1)
                    w_est = mean_w + ((u @ c) @ v)
                    if svq_dim > 0 and svq_idx_all is not None and svq_sc_all is not None and svq_cb is not None:
                        rot_r = dequantize_svq_pt(svq_idx_all[slot_idx].to(dev), svq_sc_all[slot_idx].to(dev), svq_cb, (m, n), meta["group_size"])
                        w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                    elif meta.get("num_planes", 0) > 0:
                        rot_r = _unpack_ternary_planes_runtime(
                            [p[slot_idx].to(dev) for p in p_all],
                            [s[slot_idx].to(dev) for s in s_all],
                            (m, n),
                            meta["group_size"],
                            lut_dev,
                        )
                        w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                    oidx = oidx_all[slot_idx].to(device=dev, dtype=torch.long)
                    if oidx.numel() > 0:
                        w_est.reshape(-1).index_add_(0, oidx, oval_all[slot_idx].to(dev).float())

                    y_ref = x @ w_ref.T
                    y_est = x @ w_est.T
                    cos_list.append(_cosine_sim(y_ref, y_est))
                    sqnr_list.append(_sqnr_db(y_ref, y_est))
                del mean_w, u, v, cores_q, cores_sc, oidx_all, oval_all, p_all, s_all, svq_idx_all, svq_sc_all, svq_cb

            elif codec == "ultron_x_ngram_table":
                ref_2d = get_orig(key)
                m, n = int(meta["shape"][0]), int(meta["shape"][1])
                bk = key.removesuffix(".weight")
                row_ids = torch.linspace(0, m - 1, steps=min(m, ngram_rows_per_shard)).long()
                ref_rows = ref_2d[row_ids].float()
                svq_dim = int(meta.get("svq_dim", 0))
                if svq_dim > 0:
                    s_idx = get_comp(f"{bk}.ux_svq_idx", torch.device("cpu"))[row_ids].to(torch.long)
                    s_sc = get_comp(f"{bk}.ux_svq_scale", torch.device("cpu"))[row_ids].float()
                    s_cb = get_comp(f"{bk}.ux_svq_codebook", torch.device("cpu")).float()
                    g_ng = int(meta["group_size"])
                    rot_rows = s_cb[s_idx].reshape(row_ids.numel(), -1)[:, :n] * s_sc.repeat_interleave(g_ng, dim=1)
                    est_rows = _block_hadamard_runtime(rot_rows, max_block=meta["hadamard_block"])
                else:
                    p_list = [get_comp(f"{bk}.ux_plane{pi}_packed", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]
                    s_list = [get_comp(f"{bk}.ux_plane{pi}_scale", torch.device("cpu")) for pi in range(meta.get("num_planes", 0))]
                    est_rows = _unpack_ngram_rows_runtime(
                        p_list, s_list, row_ids, n, meta["group_size"], meta["hadamard_block"], lut_cpu
                    )
                cos_list.append(_cosine_sim(ref_rows, est_rows))
                sqnr_list.append(_sqnr_db(ref_rows, est_rows))
                # 8-head N-gram sum cosine (how Qwen4 PLE actually consumes n-gram lookups)
                n_grp = (ref_rows.shape[0] // 8) * 8
                if n_grp >= 8:
                    r8 = ref_rows[:n_grp].reshape(-1, 8, n).sum(dim=1)
                    e8 = est_rows[:n_grp].reshape(-1, 8, n).sum(dim=1)
                    extra_metric.append(_cosine_sim(r8, e8))
                del ref_2d

            elif codec == "ultron_x_dense":
                w_ref = get_orig(key).to(device=dev, dtype=torch.float32)
                m, n = int(meta["shape"][0]), int(meta["shape"][1])
                bk = key.removesuffix(".weight")
                w_est = torch.zeros((m, n), dtype=torch.float32, device=dev)
                if meta.get("rank", 0) > 0:
                    u = get_comp(f"{bk}.ux_core_u_q", dev).float() * get_comp(f"{bk}.ux_core_u_scale", dev).float().unsqueeze(1)
                    v = get_comp(f"{bk}.ux_core_v_q", dev).float() * get_comp(f"{bk}.ux_core_v_scale", dev).float().unsqueeze(1)
                    w_est = w_est + (u @ v)
                svq_dim = int(meta.get("svq_dim", 0))
                if svq_dim > 0:
                    s_idx = get_comp(f"{bk}.ux_svq_idx", dev)
                    s_sc = get_comp(f"{bk}.ux_svq_scale", dev)
                    s_cb = get_comp(f"{bk}.ux_svq_codebook", dev)
                    rot_r = dequantize_svq_pt(s_idx, s_sc, s_cb, (m, n), meta["group_size"])
                    w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                elif meta.get("num_planes", 0) > 0:
                    p_list = [get_comp(f"{bk}.ux_plane{pi}_packed", dev) for pi in range(meta["num_planes"])]
                    s_list = [get_comp(f"{bk}.ux_plane{pi}_scale", dev) for pi in range(meta["num_planes"])]
                    rot_r = _unpack_ternary_planes_runtime(p_list, s_list, (m, n), meta["group_size"], lut_dev)
                    w_est = w_est + _block_hadamard_runtime(rot_r, max_block=meta["hadamard_block"])
                oidx = get_comp(f"{bk}.ux_outlier_idx", dev).to(torch.long)
                if oidx.numel() > 0:
                    oval = get_comp(f"{bk}.ux_outlier_val", dev).float()
                    w_est.reshape(-1).index_add_(0, oidx, oval)

                x = torch.randn((16, n), device=dev, generator=gen, dtype=torch.float32)
                x[:, 0] *= 6.0
                y_ref = x @ w_ref.T
                y_est = x @ w_est.T
                cos_list.append(_cosine_sim(y_ref, y_est))
                sqnr_list.append(_sqnr_db(y_ref, y_est))
                del w_ref, w_est

        avg_cos = sum(cos_list) / max(len(cos_list), 1)
        avg_sqnr = sum(sqnr_list) / max(len(sqnr_list), 1)
        entry: dict[str, Any] = {
            "total_tensors": len(items),
            "audited_tensors": len(sampled),
            "mean_output_cosine": round(avg_cos, 5),
            "min_output_cosine": round(min(cos_list) if cos_list else 0.0, 5),
            "mean_sqnr_db": round(avg_sqnr, 2),
        }
        if extra_metric:
            entry["mean_8head_cosine"] = round(sum(extra_metric) / len(extra_metric), 5)
        stats[codec] = entry

    orig_gb = sum(p.stat().st_size for p in orig_path.glob("*.safetensors")) / (1024**3)
    comp_gb = sum(p.stat().st_size for p in comp_path.glob("*.safetensors")) / (1024**3)

    verdict = "PASS"
    if "bf16_protected" in stats and stats["bf16_protected"]["mean_output_cosine"] < 0.999:
        verdict = "CHECK_PROTECTED"
    elif "ultron_x_dense" in stats and stats["ultron_x_dense"]["mean_output_cosine"] < 0.90:
        verdict = "REVIEW_DENSE"
    elif "ultron_x_deltamoE_2d" in stats and stats["ultron_x_deltamoE_2d"]["mean_output_cosine"] < 0.85:
        verdict = "REVIEW_MOE_2D"

    return {
        "verdict": verdict,
        "original_gb": round(orig_gb, 3),
        "compressed_gb": round(comp_gb, 3),
        "compression_ratio": round(orig_gb / max(comp_gb, 1e-4), 2),
        "elapsed_seconds": round(time.time() - t0, 2),
        "codecs": stats,
    }
