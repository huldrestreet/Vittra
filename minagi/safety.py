"""NaN-guard & rolling hardlink checkpoint snapshots for Vittra (2026-12-18)."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import torch


def assert_model_finite(model: torch.nn.Module, val=None) -> None:
    """Fail-closed check before overwriting weights/ on disk."""
    if val is not None:
        vf = float(val)
        if not math.isfinite(vf):
            raise RuntimeError(f"[NAN-GUARD] Refused to checkpoint: val={vf} is non-finite")
    for name, p in model.named_parameters():
        if p is not None and p.is_floating_point():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"[NAN-GUARD] Refused to checkpoint: parameter {name!r} has non-finite values")
    for name, b in model.named_buffers():
        if b is not None and b.is_floating_point():
            if not torch.isfinite(b).all():
                raise RuntimeError(f"[NAN-GUARD] Refused to checkpoint: buffer {name!r} has non-finite values")


def snapshot_weights_dir(
    wdir: str | os.PathLike,
    step: int,
    keep_recent: int = 6,
    keep_daily_days: int = 7,
) -> Path | None:
    """Atomically create a hardlink snapshot (cp -al) of a verified-good weights dir and prune old ones."""
    src = Path(wdir).resolve()
    if not src.exists():
        return None
    snap_root = src.parent / f"{src.name}_snapshots"
    snap_root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    name = f"step_{int(step):08d}_{ts}"
    tmp = snap_root / f".{name}.tmp"
    dst = snap_root / name
    if tmp.exists():
        shutil.rmtree(tmp)
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(["cp", "-al", str(src), str(tmp)], check=True)
    os.rename(tmp, dst)

    snaps = sorted(
        [p for p in snap_root.iterdir() if p.is_dir() and p.name.startswith("step_")],
        key=lambda p: p.name,
    )
    keep: set[Path] = set(snaps[-keep_recent:])
    by_day: dict[str, Path] = {}
    for p in snaps:
        parts = p.name.split("_")
        if len(parts) >= 3 and len(parts[2]) >= 8:
            day = parts[2][:8]
            by_day[day] = p
    for day in sorted(by_day.keys())[-keep_daily_days:]:
        keep.add(by_day[day])
    for p in snaps:
        if p not in keep:
            shutil.rmtree(p, ignore_errors=True)
    return dst
