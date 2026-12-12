"""Standalone PyTorch / Hugging Face Runtime Loader bundled into every ULTRON-X compressed repository.

Enables anyone to load and run ULTRON-X HSR-Codec compressed checkpoints directly from Hugging Face
without needing custom CUDA extensions (pure vectorized PyTorch on CUDA, MPS, or CPU!).
"""

from __future__ import annotations

from pathlib import Path

ULTRON_X_LOADER_SOURCE = '''"""ULTRON-X HSR-Codec Standalone PyTorch Loader (Auto-bundled by UltronForge).

Reconstructs ULTRON-X packed Base-3 1.58-bit/3.16-bit + Shared-Basis DeltaMoE + FP16 Salient Outlier
checkpoints cleanly into live PyTorch/Transformers models on GPU or CPU.

Example:
    from ultron_x_loader import load_ultron_x_model
    model, tokenizer = load_ultron_x_model("./ultron_x_checkpoint")
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import torch
from safetensors import safe_open


def _build_base3_lut(device: torch.device) -> torch.Tensor:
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


def _hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _block_hadamard(x: torch.Tensor, max_block: int = 128) -> torch.Tensor:
    dim = x.shape[-1]
    blk = 1
    while blk * 2 <= max_block and dim % (blk * 2) == 0:
        blk *= 2
    if blk <= 1:
        pow2 = 1 << (dim.bit_length() - 1)
        bsz = min(pow2, max_block)
        h = _hadamard_matrix(bsz, x.device)
        usable = (dim // bsz) * bsz
        out = x.clone()
        out[..., :usable] = (x[..., :usable].reshape(*x.shape[:-1], usable // bsz, bsz) @ h).reshape(*x.shape[:-1], usable)
        return out
    h = _hadamard_matrix(blk, x.device)
    return (x.reshape(*x.shape[:-1], dim // blk, blk) @ h).reshape_as(x)


def _unpack_ternary_planes(
    packed_planes: list[torch.Tensor],
    scale_planes: list[torch.Tensor],
    shape: tuple[int, int],
    group_size: int,
    lut: torch.Tensor,
) -> torch.Tensor:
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


def unpack_ultron_x_state_dict(
    checkpoint_dir: str | Path,
    *,
    device: str = "cpu",
    target_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Stream-reconstruct an ULTRON-X packed checkpoint into a standard PyTorch state_dict."""
    ckpt_dir = Path(checkpoint_dir)
    manifest = json.loads((ckpt_dir / "ultron_x_manifest.json").read_text(encoding="utf-8"))
    idx_path = ckpt_dir / "model.safetensors.index.json"
    wmap: dict[str, Path] = {}
    if idx_path.exists():
        for k, sf in json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"].items():
            wmap[k] = ckpt_dir / sf
    else:
        for sf in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    wmap[k] = sf

    dev = torch.device(device)
    lut = _build_base3_lut(dev)

    def get_t(k: str) -> torch.Tensor:
        with safe_open(str(wmap[k]), framework="pt", device=str(dev)) as f:
            return f.get_tensor(k)

    state: dict[str, torch.Tensor] = {}
    for key, meta in manifest.items():
        codec = meta["codec"]
        if codec in ("fp16_protected", "bf16_protected"):
            state[key] = get_t(key).to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_fused_moe_3d":
            e_cnt, m, n = int(meta["shape"][0]), int(meta["shape"][1]), int(meta["shape"][2])
            mean_w = get_t(f"{key}.ux_mean_fp16").float()
            u = get_t(f"{key}.ux_shared_u_q").float() * get_t(f"{key}.ux_shared_u_scale").float().unsqueeze(1)
            v = get_t(f"{key}.ux_shared_v_q").float() * get_t(f"{key}.ux_shared_v_scale").float().unsqueeze(1)
            cores_q = get_t(f"{key}.ux_cores_q")
            cores_sc = get_t(f"{key}.ux_cores_scale")
            oidx_all = get_t(f"{key}.ux_outlier_idx")
            oval_all = get_t(f"{key}.ux_outlier_val")
            p_all = [get_t(f"{key}.ux_plane{pi}_packed") for pi in range(meta["num_planes"])]
            s_all = [get_t(f"{key}.ux_plane{pi}_scale") for pi in range(meta["num_planes"])]
            recon = torch.empty((e_cnt, m, n), dtype=target_dtype, device="cpu")
            for ei in range(e_cnt):
                c = cores_q[ei].to(dev).float() * cores_sc[ei].to(dev).float().unsqueeze(1)
                w_e = mean_w + ((u @ c) @ v)
                if meta["num_planes"] > 0:
                    rot_r = _unpack_ternary_planes([p[ei].to(dev) for p in p_all], [s[ei].to(dev) for s in s_all], (m, n), meta["group_size"], lut)
                    w_e = w_e + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                oidx = oidx_all[ei].to(device=dev, dtype=torch.long)
                if oidx.numel() > 0:
                    w_e.reshape(-1).index_add_(0, oidx, oval_all[ei].to(dev).float())
                recon[ei] = w_e.to(dtype=target_dtype, device="cpu")
            state[key] = recon
        elif codec == "ultron_x_ngram_table":
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            bk = key.removesuffix(".weight")
            p_list = [get_t(f"{bk}.ux_plane{pi}_packed") for pi in range(meta["num_planes"])]
            s_list = [get_t(f"{bk}.ux_plane{pi}_scale") for pi in range(meta["num_planes"])]
            rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
            out = _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            state[key] = out.to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_dense":
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            bk = key.removesuffix(".weight")
            out = torch.zeros((m, n), dtype=torch.float32, device=dev)
            if meta.get("rank", 0) > 0:
                u = get_t(f"{bk}.ux_core_u_q").float() * get_t(f"{bk}.ux_core_u_scale").float().unsqueeze(1)
                v = get_t(f"{bk}.ux_core_v_q").float() * get_t(f"{bk}.ux_core_v_scale").float().unsqueeze(1)
                out = out + (u @ v)
            if meta["num_planes"] > 0:
                p_list = [get_t(f"{bk}.ux_plane{pi}_packed") for pi in range(meta["num_planes"])]
                s_list = [get_t(f"{bk}.ux_plane{pi}_scale") for pi in range(meta["num_planes"])]
                rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
                out = out + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
            oidx = get_t(f"{bk}.ux_outlier_idx").to(torch.long)
            if oidx.numel() > 0:
                oval = get_t(f"{bk}.ux_outlier_val").float()
                out.reshape(-1).index_add_(0, oidx, oval)
            state[key] = out.to(dtype=target_dtype, device="cpu")
        elif codec == "ultron_x_deltamoE":
            pref, suf = key.split("*", 1)
            m, n = int(meta["shape"][0]), int(meta["shape"][1])
            gk = f"{pref}ux_shared{suf.removesuffix('.weight')}"
            mean_w = get_t(f"{gk}.mean_fp16").float()
            u = get_t(f"{gk}.shared_u_q").float() * get_t(f"{gk}.shared_u_scale").float().unsqueeze(1)
            v = get_t(f"{gk}.shared_v_q").float() * get_t(f"{gk}.shared_v_scale").float().unsqueeze(1)
            for ei in range(int(meta["num_stored_experts"])):
                ek = f"{pref}{ei}{suf.removesuffix('.weight')}"
                out = mean_w.clone()
                if u.shape[1] > 0 and v.shape[0] > 0:
                    c = get_t(f"{ek}.ux_core_q").float() * get_t(f"{ek}.ux_core_scale").float().unsqueeze(1)
                    out = out + ((u @ c) @ v)
                if meta["num_planes"] > 0:
                    p_list = [get_t(f"{ek}.ux_plane{pi}_packed") for pi in range(meta["num_planes"])]
                    s_list = [get_t(f"{ek}.ux_plane{pi}_scale") for pi in range(meta["num_planes"])]
                    rot_r = _unpack_ternary_planes(p_list, s_list, (m, n), meta["group_size"], lut)
                    out = out + _block_hadamard(rot_r, max_block=meta["hadamard_block"])
                oidx = get_t(f"{ek}.ux_outlier_idx").to(torch.long)
                if oidx.numel() > 0:
                    oval = get_t(f"{ek}.ux_outlier_val").float()
                    out.reshape(-1).index_add_(0, oidx, oval)
                state[f"{pref}{ei}{suf}"] = out.to(dtype=target_dtype, device="cpu")
    return state


def load_ultron_x_model(
    checkpoint_dir: str | Path,
    *,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load an ULTRON-X compressed checkpoint directly into Hugging Face AutoModelForCausalLM."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ckpt_dir = Path(checkpoint_dir)
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=trust_remote_code)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state = unpack_ultron_x_state_dict(ckpt_dir, device=dev, target_dtype=torch_dtype)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code)
    model.load_state_dict(state, strict=False)
    if device_map == "auto" and torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model, tok
'''


def write_ultron_x_hf_loader(output_dir: str | Path) -> Path:
    """Write the standalone `ultron_x_loader.py` runtime into an ULTRON-X checkpoint folder."""
    out = Path(output_dir) / "ultron_x_loader.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ULTRON_X_LOADER_SOURCE, encoding="utf-8")
    return out
