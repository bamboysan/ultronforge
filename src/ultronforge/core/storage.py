"""3-Tier Storage & Disk Overflow Manager + Resumable Pipeline State."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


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


class ResumeCheckpointState:
    """Persists completed pipeline stages & shards to `resume_state.json` for interruption-safe runs."""

    def __init__(self, state_file: str | Path) -> None:
        self.path = Path(state_file)
        self.data: dict[str, Any] = {
            "completed_stages": [],
            "completed_shards": [],
            "artifacts": {},
            "updated_at": None,
        }
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass

    def is_stage_done(self, stage: str) -> bool:
        return stage in self.data.get("completed_stages", [])

    def mark_stage_done(self, stage: str, artifact_path: Optional[str] = None) -> None:
        if stage not in self.data["completed_stages"]:
            self.data["completed_stages"].append(stage)
        if artifact_path is not None:
            self.data["artifacts"][stage] = artifact_path
        self._save()

    def is_shard_done(self, shard_name: str) -> bool:
        return shard_name in self.data.get("completed_shards", [])

    def mark_shard_done(self, shard_name: str) -> None:
        if shard_name not in self.data["completed_shards"]:
            self.data["completed_shards"].append(shard_name)
        self._save()

    def _save(self) -> None:
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
