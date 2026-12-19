"""3-Tier Storage & Disk Overflow Manager + Crash-Proof Atomic Resumable Pipeline State."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional


@dataclass
class StoragePlan:
    selected_mode: str  # "local_workspace" | "external_mount_spillover" | "streaming_shard_by_shard"
    working_dir: str
    cache_dir: str
    output_dir: str
    free_local_gb: float
    free_external_gb: Optional[float]
    estimated_peak_gb: float
    cleanup_intermediates: bool
    resumable: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_mode": self.selected_mode,
            "working_dir": self.working_dir,
            "cache_dir": self.cache_dir,
            "output_dir": self.output_dir,
            "free_local_gb": round(self.free_local_gb, 2),
            "free_external_gb": round(self.free_external_gb, 2) if self.free_external_gb is not None else None,
            "estimated_peak_gb": round(self.estimated_peak_gb, 2),
            "cleanup_intermediates": self.cleanup_intermediates,
            "resumable": self.resumable,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Crash-Proof Atomic Write & Structural Integrity Verification Primitives
# ---------------------------------------------------------------------------

def atomic_write_text(path: str | Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Write text atomically via sibling `.ultron.tmp` + fsync + `os.replace` so disconnects never leave half-written files."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.ultron.tmp"
    try:
        with tmp.open("w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(str(tmp), str(dest))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dest


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON with fsync + replace."""
    return atomic_write_text(path, json.dumps(payload, indent=indent, ensure_ascii=False))


def verify_safetensors_file(
    path: str | Path,
    *,
    expected_size: Optional[int] = None,
    expected_keys: Optional[Iterable[str]] = None,
    check_safe_open: bool = True,
) -> tuple[bool, list[str], str]:
    """Verify `.safetensors` binary structural completeness in ~1 ms with 0 RAM.

    Checks:
      1. File exists and size >= 10 bytes (and matches `expected_size` when provided).
      2. 8-byte uint64 header length is valid and within file bounds.
      3. UTF-8 JSON header parses cleanly and every tensor's `data_offsets[1]` fits within `file_size - 8 - header_len`
         (immediately detects even a 1-byte truncated download or interrupted Google Drive write-back!).
      4. Tensor key set matches `expected_keys` when provided.
      5. `safetensors.safe_open` validates metadata/dtypes cleanly when available.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        return False, [], "file missing"

    try:
        file_size = p.stat().st_size
    except OSError as exc:
        return False, [], f"stat failed: {exc}"

    if file_size < 10:
        return False, [], f"file too small ({file_size} bytes)"
    if expected_size is not None and file_size != int(expected_size):
        return False, [], f"size mismatch (actual={file_size} != expected={expected_size})"

    try:
        with p.open("rb") as fh:
            hdr_len_bytes = fh.read(8)
            if len(hdr_len_bytes) != 8:
                return False, [], "truncated 8-byte header prefix"
            header_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if header_len == 0 or header_len > min(file_size - 8, 256 * 1024 * 1024):
                return False, [], f"invalid header_len ({header_len} for {file_size}-byte file)"
            hdr_raw = fh.read(header_len)
            if len(hdr_raw) != header_len:
                return False, [], "truncated JSON header"
        hdr = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, [], "header is not a JSON object"
    except Exception as exc:
        return False, [], f"corrupt header ({exc})"

    payload_bytes = file_size - 8 - header_len
    tensor_keys: list[str] = []
    max_end = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            return False, [], f"malformed tensor entry '{k}'"
        offs = meta["data_offsets"]
        if not isinstance(offs, list) or len(offs) != 2:
            return False, [], f"invalid data_offsets for '{k}'"
        start, end = int(offs[0]), int(offs[1])
        if start < 0 or end < start or end > payload_bytes:
            return False, [], f"truncated tensor payload for '{k}' (end={end} > payload={payload_bytes})"
        if end > max_end:
            max_end = end
        tensor_keys.append(k)

    if max_end > payload_bytes:
        return False, [], f"payload truncated ({payload_bytes} < {max_end})"

    if expected_keys is not None:
        exp_set = set(expected_keys)
        act_set = set(tensor_keys)
        if act_set != exp_set:
            missing = len(exp_set - act_set)
            extra = len(act_set - exp_set)
            return False, tensor_keys, f"key mismatch (missing={missing}, extra={extra})"

    if check_safe_open:
        try:
            from safetensors import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as sf:
                _ = list(sf.keys())
        except ImportError:
            pass
        except Exception as exc:
            return False, tensor_keys, f"safe_open failed: {exc}"

    return True, tensor_keys, "ok"


def atomic_save_safetensors(
    tensors: dict[str, Any],
    dest_path: str | Path,
    *,
    metadata: Optional[dict[str, str]] = None,
) -> Path:
    """Save a `.safetensors` shard atomically: write `.ultron.tmp` -> verify structural integrity -> `os.replace`."""
    from safetensors.torch import save_file

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.ultron.tmp"
    try:
        save_file(tensors, str(tmp), metadata=metadata or {"format": "pt"})
        # Flush OS buffers before verifying and renaming (important on FUSE/Drive mounts)
        try:
            with tmp.open("rb") as fh:
                os.fsync(fh.fileno())
        except OSError:
            pass
        ok, _, reason = verify_safetensors_file(tmp, expected_keys=list(tensors.keys()), check_safe_open=True)
        if not ok:
            raise IOError(f"Saved safetensors failed post-write integrity verification: {reason}")
        os.replace(str(tmp), str(dest))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dest


def verify_gguf_file(path: str | Path, *, expected_size: Optional[int] = None, min_bytes: int = 1024) -> bool:
    """Check whether a `.gguf` file exists, starts with magic `GGUF`, and meets size constraints."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return False
    try:
        sz = p.stat().st_size
        if sz < min_bytes:
            return False
        if expected_size is not None and sz != int(expected_size):
            return False
        with p.open("rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def extract_model_slug(raw_input: str) -> str:
    """Derive a clean, collision-free folder slug from any HF URL (including `/tree/main`, `/blob/...`), Repo ID, Ollama ref, or local path."""
    s = str(raw_input or "").strip()
    if s.lower().startswith("ollama run "):
        s = s[11:].strip()
    # Strip query strings / fragments & trailing slashes
    s = re.split(r"[?#]", s, maxsplit=1)[0].rstrip("/\\")
    m_hf = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/]+)", s, flags=re.IGNORECASE)
    if m_hf:
        s = m_hf.group(1)
    else:
        # Strip trailing HF branch/file segments if present on bare paths (e.g. org/repo/tree/main)
        s = re.sub(r"/(?:tree|blob|resolve)/[^/]+(?:/.*)?$", "", s, flags=re.IGNORECASE)
    tail = s.split("/")[-1].split("\\")[-1].split(":")[0]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", tail).strip("._-")
    return slug or "ultron_model"


def _gguf_file_contains_bytes(p: Path, needle_b: bytes, max_scan_bytes: int) -> bool:
    if not p.exists() or not p.is_file():
        return False
    try:
        with p.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return False
            scanned = 4
            overlap = b""
            chunk_sz = 4 * 1024 * 1024
            while scanned < max_scan_bytes:
                buf = fh.read(min(chunk_sz, max_scan_bytes - scanned))
                if not buf:
                    break
                if needle_b in (overlap + buf):
                    return True
                overlap = buf[-len(needle_b) :]
                scanned += len(buf)
        return False
    except OSError:
        return False


def gguf_has_tensor_name(path: str | Path, needle: str, *, max_scan_bytes: int = 32 * 1024 * 1024) -> bool:
    """Fast O(1) GGUF header scan (<5 ms) across single or split GGUF shards to detect special tensors (e.g. `per_layer_token_embd`)."""
    p = Path(path)
    if not p.exists() or not p.is_file() or not needle:
        return False
    needle_b = needle.encode("utf-8")
    if _gguf_file_contains_bytes(p, needle_b, max_scan_bytes):
        return True
    # Split GGUF files (`*-00001-of-0000N.gguf`) often place `per_layer_token_embd` in shard 00002+
    low_name = p.name.lower()
    m_split = re.search(r"-\d{5}-of-\d{5}\.gguf$", low_name)
    if m_split:
        prefix = low_name[: m_split.start()]
        for sib in sorted(p.parent.glob("*.gguf")):
            if sib != p and sib.name.lower().startswith(prefix):
                if _gguf_file_contains_bytes(sib, needle_b, max_scan_bytes):
                    return True
    return False


def cleanup_stale_tmp_files(directory: str | Path) -> int:
    """Remove abandoned `*.ultron.tmp` partial files left behind by sudden VM disconnects or crashes."""
    d = Path(directory)
    if not d.exists():
        return 0
    removed = 0
    for tmp in d.glob("*.ultron.tmp"):
        try:
            tmp.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def resumable_download_hf_file(
    *,
    download_fn: Callable[..., Any],
    repo_id: str,
    filename: str,
    revision: str,
    token: Optional[str],
    local_dir: Path,
    cache_dir: Optional[Path] = None,
    purge_blob_fn: Optional[Callable[[Path], None]] = None,
    max_retries: int = 10,
) -> Path:
    """Crash-proof, byte-range resumable single-file Hugging Face downloader with post-download integrity verification.

    Guarantees:
      - If `local_dir / filename` already exists AND passes full structural integrity check (e.g., disconnect happened
        *after* shard download finished during compression), reuses it with 0 bytes re-downloaded!
      - If a previous download was interrupted mid-transfer, `hf_hub_download` keeps its `.incomplete` blob inside
        `local_dir/.cache/huggingface/download/` and automatically resumes via HTTP `Range: bytes=<offset>-`!
      - If a landed `.safetensors` file is truncated/corrupt, deletes ONLY that broken file/blob and retries until
        100% structurally verified — NEVER skips a broken shard!
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    candidate = local_dir / filename
    is_st = filename.lower().endswith(".safetensors")

    # 1. Reuse already-downloaded intact shard (e.g. crash happened during GPU compression, not download!)
    if candidate.exists() and candidate.is_file():
        if is_st:
            ok, _, reason = verify_safetensors_file(candidate, check_safe_open=True)
            if ok:
                print(f"  [Download Resume] Reusing already-verified local shard {filename} (0 GB re-download!)", flush=True)
                return candidate
            print(f"  [Download Repair] Existing {filename} incomplete/corrupt ({reason}) -> repairing & resuming download...", flush=True)
            if purge_blob_fn is not None:
                purge_blob_fn(candidate)
            else:
                try:
                    candidate.unlink()
                except OSError:
                    pass
        elif candidate.stat().st_size > 0:
            return candidate

    # Check if an `.incomplete` partial download exists (HTTP Range Resume indicator)
    inc_dir = local_dir / ".cache" / "huggingface" / "download"
    if inc_dir.exists():
        inc_files = [p for p in inc_dir.glob("*.incomplete") if p.is_file()]
        if inc_files:
            part_mb = sum(p.stat().st_size for p in inc_files) / (1024**2)
            print(f"  [Download Resume] Found partial transfer ({part_mb:.1f} MB) for {filename} -> resuming via HTTP Range!", flush=True)

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            dl_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "token": token,
                "local_dir": str(local_dir),
            }
            if cache_dir is not None:
                dl_kwargs["cache_dir"] = str(cache_dir)
            if attempt > 1 and candidate.exists() and is_st:
                ok_pre, _, _ = verify_safetensors_file(candidate, check_safe_open=False)
                if not ok_pre:
                    dl_kwargs["force_download"] = True

            raw_p = Path(download_fn(**dl_kwargs))
            if is_st:
                ok, _, reason = verify_safetensors_file(raw_p, check_safe_open=True)
                if not ok:
                    if purge_blob_fn is not None:
                        purge_blob_fn(raw_p)
                    else:
                        try:
                            raw_p.unlink()
                        except OSError:
                            pass
                    raise IOError(f"Downloaded shard '{filename}' failed integrity check ({reason})")
            elif not raw_p.exists() or raw_p.stat().st_size == 0:
                raise IOError(f"Downloaded file '{filename}' is empty or missing")
            return raw_p
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
            wait_s = min(60, 3 * attempt)
            print(
                f"  [Retry {attempt}/{max_retries}] Download of {filename} interrupted ({exc}); "
                f"keeping partial bytes & resuming in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def probe_free_disk_gb(path: str | Path) -> float:
    """Safely measure free disk space (in GB) at the nearest existing ancestor directory."""
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(str(p))
    return usage.free / (1024**3)


def plan_storage_strategy(
    requested_mode: str,
    workspace_dir: str | Path,
    estimated_peak_gb: float,
    *,
    external_mount_path: Optional[str | Path] = None,
    cleanup_intermediates: bool = True,
    resumable: bool = True,
    free_local_override_gb: Optional[float] = None,
    free_external_override_gb: Optional[float] = None,
) -> StoragePlan:
    """Dynamically select optimal storage & overflow strategy without assuming fixed disk ceilings."""
    wdir = Path(workspace_dir)
    free_local = free_local_override_gb if free_local_override_gb is not None else probe_free_disk_gb(wdir)

    free_ext: Optional[float] = free_external_override_gb
    ext_path = Path(external_mount_path) if external_mount_path else None
    if free_ext is None and ext_path is not None and ext_path.parent.exists():
        try:
            free_ext = probe_free_disk_gb(ext_path)
        except Exception:
            free_ext = None

    notes: list[str] = []
    safety_margin = 1.15
    required = estimated_peak_gb * safety_margin

    if requested_mode == "streaming_shard_by_shard":
        mode = "streaming_shard_by_shard"
        notes.append(
            "Shard-by-shard streaming enabled: downloads 1 shard at a time, processes/writes compressed output, and deletes raw source shards immediately."
        )
        return StoragePlan(
            selected_mode=mode,
            working_dir=str(wdir),
            cache_dir=str(wdir / "hf_cache_ephemeral"),
            output_dir=str(wdir / "artifacts"),
            free_local_gb=free_local,
            free_external_gb=free_ext,
            estimated_peak_gb=estimated_peak_gb,
            cleanup_intermediates=True,
            resumable=resumable,
            notes=notes,
        )

    if requested_mode == "external_mount_spillover":
        if ext_path is not None and (free_ext is None or free_ext >= required * 0.6):
            notes.append(
                f"External mount spillover active ({ext_path}): cache & artifact staging routed to external volume."
            )
            return StoragePlan(
                selected_mode="external_mount_spillover",
                working_dir=str(ext_path / "work"),
                cache_dir=str(ext_path / "hf_cache"),
                output_dir=str(ext_path / "artifacts"),
                free_local_gb=free_local,
                free_external_gb=free_ext,
                estimated_peak_gb=estimated_peak_gb,
                cleanup_intermediates=cleanup_intermediates,
                resumable=resumable,
                notes=notes,
            )
        notes.append(
            "Requested external spillover mount has insufficient free capacity; automatically falling back to shard-by-shard streaming."
        )
        return plan_storage_strategy(
            "streaming_shard_by_shard",
            wdir,
            estimated_peak_gb,
            external_mount_path=external_mount_path,
            cleanup_intermediates=True,
            resumable=resumable,
            free_local_override_gb=free_local,
            free_external_override_gb=free_ext,
        )

    if requested_mode == "local_workspace":
        notes.append("Using primary local workspace with automatic intermediate cleanup.")
        return StoragePlan(
            selected_mode="local_workspace",
            working_dir=str(wdir),
            cache_dir=str(wdir / "hf_cache"),
            output_dir=str(wdir / "artifacts"),
            free_local_gb=free_local,
            free_external_gb=free_ext,
            estimated_peak_gb=estimated_peak_gb,
            cleanup_intermediates=cleanup_intermediates,
            resumable=resumable,
            notes=notes,
        )

    # `auto` mode: pick fastest feasible strategy dynamically based on actual available storage
    if free_local >= required:
        notes.append("Primary workspace has ample capacity for high-speed execution.")
        return StoragePlan(
            selected_mode="local_workspace",
            working_dir=str(wdir),
            cache_dir=str(wdir / "hf_cache"),
            output_dir=str(wdir / "artifacts"),
            free_local_gb=free_local,
            free_external_gb=free_ext,
            estimated_peak_gb=estimated_peak_gb,
            cleanup_intermediates=cleanup_intermediates,
            resumable=resumable,
            notes=notes,
        )

    if ext_path is not None and free_ext is not None and free_ext >= required:
        notes.append(
            f"Primary workspace free space ({free_local:.1f} GB) < required ({required:.1f} GB); spilling over to mounted volume ({ext_path})."
        )
        return StoragePlan(
            selected_mode="external_mount_spillover",
            working_dir=str(ext_path / "work"),
            cache_dir=str(ext_path / "hf_cache"),
            output_dir=str(ext_path / "artifacts"),
            free_local_gb=free_local,
            free_external_gb=free_ext,
            estimated_peak_gb=estimated_peak_gb,
            cleanup_intermediates=cleanup_intermediates,
            resumable=resumable,
            notes=notes,
        )

    notes.append(
        "Estimated total payload exceeds single-volume local headroom; selecting zero-full-copy shard-by-shard streaming."
    )
    return StoragePlan(
        selected_mode="streaming_shard_by_shard",
        working_dir=str(wdir),
        cache_dir=str(wdir / "hf_cache_ephemeral"),
        output_dir=str(wdir / "artifacts"),
        free_local_gb=free_local,
        free_external_gb=free_ext,
        estimated_peak_gb=estimated_peak_gb,
        cleanup_intermediates=True,
        resumable=resumable,
        notes=notes,
    )


def _safe_receipt_filename(tag: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", tag).strip("_")[:120]
    digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:10]
    return f"{clean}_{digest}.json"


class ResumeCheckpointState:
    """Crash-proof atomic state store (`resume_state.json` + `.bak` + per-shard receipts).

    Survives sudden Colab VM disconnects, FUSE Drive write-back delays, and mid-write power loss without ever
    corrupting JSON state or silently skipping incomplete shards.
    """

    def __init__(self, state_file: str | Path) -> None:
        self.path = Path(state_file)
        self.backup_path = self.path.parent / f"{self.path.name}.bak"
        self.receipts_dir = self.path.parent / "shard_receipts"
        self.data: dict[str, Any] = {
            "completed_stages": [],
            "completed_shards": [],
            "artifacts": {},
            "stage_meta": {},
            "shard_meta": {},
            "updated_at": None,
        }
        loaded = False
        for cand in (self.path, self.backup_path):
            if cand.exists():
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self.data.update(raw)
                        loaded = True
                        break
                except Exception:
                    continue
        self.data.setdefault("completed_stages", [])
        self.data.setdefault("completed_shards", [])
        self.data.setdefault("artifacts", {})
        self.data.setdefault("stage_meta", {})
        self.data.setdefault("shard_meta", {})

        # Recover any committed per-shard receipts that landed before a sudden crash cut off resume_state.json
        if self.receipts_dir.exists():
            recovered = 0
            for rf in sorted(self.receipts_dir.glob("*.json")):
                try:
                    rec = json.loads(rf.read_text(encoding="utf-8"))
                    tag = rec.get("shard_tag")
                    if tag and isinstance(rec.get("meta"), dict):
                        if tag not in self.data["completed_shards"]:
                            self.data["completed_shards"].append(tag)
                            recovered += 1
                        if tag not in self.data["shard_meta"]:
                            self.data["shard_meta"][tag] = rec["meta"]
                except Exception:
                    continue
            if recovered > 0 or not loaded:
                try:
                    self._save()
                except Exception:
                    pass

    def is_stage_done(self, stage: str) -> bool:
        return stage in self.data.get("completed_stages", [])

    def get_stage_meta(self, stage: str) -> dict[str, Any]:
        return dict(self.data.get("stage_meta", {}).get(stage, {}))

    def mark_stage_done(
        self,
        stage: str,
        artifact_path: Optional[str] = None,
        *,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        if stage not in self.data["completed_stages"]:
            self.data["completed_stages"].append(stage)
        if artifact_path is not None:
            self.data["artifacts"][stage] = artifact_path
        if meta is not None:
            self.data.setdefault("stage_meta", {})[stage] = meta
        self._save()

    def unmark_stage_done(self, stage: str) -> None:
        if stage in self.data.get("completed_stages", []):
            self.data["completed_stages"].remove(stage)
        self.data.get("stage_meta", {}).pop(stage, None)
        self._save()

    def is_shard_done(self, shard_name: str) -> bool:
        if shard_name in self.data.get("completed_shards", []):
            return True
        rf = self.receipts_dir / _safe_receipt_filename(shard_name)
        return rf.exists()

    def get_shard_meta(self, shard_name: str) -> dict[str, Any]:
        rf = self.receipts_dir / _safe_receipt_filename(shard_name)
        if rf.exists():
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                if isinstance(rec.get("meta"), dict):
                    return dict(rec["meta"])
            except Exception:
                pass
        return dict(self.data.get("shard_meta", {}).get(shard_name, {}))

    def mark_shard_done(self, shard_name: str, *, meta: Optional[dict[str, Any]] = None) -> None:
        if shard_name not in self.data["completed_shards"]:
            self.data["completed_shards"].append(shard_name)
        if meta is not None:
            self.data.setdefault("shard_meta", {})[shard_name] = {
                k: v for k, v in meta.items() if k != "manifest_entries"
            }
            # Persist full receipt (including per-shard manifest_entries) atomically outside staging_dir
            self.receipts_dir.mkdir(parents=True, exist_ok=True)
            rf = self.receipts_dir / _safe_receipt_filename(shard_name)
            atomic_write_json(
                rf,
                {
                    "shard_tag": shard_name,
                    "committed_at": datetime.now(timezone.utc).isoformat(),
                    "meta": meta,
                },
            )
        self._save()

    def unmark_shard_done(self, shard_name: str) -> None:
        if shard_name in self.data.get("completed_shards", []):
            self.data["completed_shards"].remove(shard_name)
        self.data.get("shard_meta", {}).pop(shard_name, None)
        rf = self.receipts_dir / _safe_receipt_filename(shard_name)
        if rf.exists():
            try:
                rf.unlink()
            except OSError:
                pass
        self._save()

    def _save(self) -> None:
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep rolling `.bak` copy of the last known-good state before atomic overwrite
        if self.path.exists():
            try:
                shutil.copy2(self.path, self.backup_path)
            except OSError:
                pass
        atomic_write_json(self.path, self.data)


_CHECKPOINT_WEIGHT_EXTS: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".msgpack", ".h5", ".ot"}
)
_CHECKPOINT_SKIP_DIRS: frozenset[str] = frozenset({"__pycache__", "original", "ultron_work"})
_MAX_AUX_METADATA_BYTES: int = 256 * 1024 * 1024  # 256 MiB safety cap against stray weight blobs


def copy_checkpoint_metadata(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> int:
    """Copy non-weight checkpoint metadata files AND auxiliary subdirectories (e.g. `tokenizer-compat/`).

    Preserves tokenizer compatibility assets, chat templates, custom modeling/tokenization `.py` files,
    `tiktoken.model`, `generation_config.json`, etc. while skipping weight shards (`.safetensors`,
    `.bin`, `.pt`, `.pth`, `.gguf`), `model.safetensors.index.json`, hidden/cache dirs, and `original/`.
    When `overwrite=False`, existing files in `output_dir` (such as updated `config.json`) are kept intact.
    """
    src = Path(source_dir)
    dst = Path(output_dir)
    if not src.exists() or src.resolve() == dst.resolve():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0

    def _copy_tree(cur_src: Path, cur_dst: Path, *, is_root: bool) -> None:
        nonlocal copied
        for entry in sorted(cur_src.iterdir(), key=lambda p: p.name):
            name = entry.name
            if name.startswith(".") or name in _CHECKPOINT_SKIP_DIRS:
                continue
            if entry.is_dir():
                sub_dst = cur_dst / name
                before = copied
                _copy_tree(entry, sub_dst, is_root=False)
                if copied == before and sub_dst.exists():
                    try:
                        if not any(sub_dst.iterdir()):
                            sub_dst.rmdir()
                    except OSError:
                        pass
                continue
            if not entry.is_file():
                continue
            if entry.suffix.lower() in _CHECKPOINT_WEIGHT_EXTS:
                continue
            if is_root and name == "model.safetensors.index.json":
                continue
            try:
                if entry.stat().st_size > _MAX_AUX_METADATA_BYTES:
                    continue
            except OSError:
                continue
            target = cur_dst / name
            if target.exists() and not overwrite:
                continue
            cur_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry, target)
            copied += 1

    _copy_tree(src, dst, is_root=True)
    return copied
