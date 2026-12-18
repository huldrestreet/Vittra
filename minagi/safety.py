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
    """Fail-closed check on validation score, parameters and buffers before overwriting weights/."""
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


def assert_optimizer_finite(opt) -> None:
    """Fail-closed check on optimizer state tensors (AdamW / Muon moments) before checkpointing."""
    if opt is None or not hasattr(opt, "state"):
        return
    for idx, state in enumerate(opt.state.values()):
        if not isinstance(state, dict):
            continue
        for k, v in state.items():
            if torch.is_tensor(v) and v.is_floating_point():
                if not torch.isfinite(v).all():
                    raise RuntimeError(
                        f"[NAN-GUARD] Refused to checkpoint: optimizer state[{idx}][{k!r}] has non-finite values"
                    )


def snapshot_weights_dir(
    wdir: str | os.PathLike,
    step: int,
    keep_recent: int = 6,
    keep_daily_days: int = 7,
    ts_override: str | None = None,
) -> Path | None:
    """Atomically create a hardlink snapshot (cp -al) of a verified-good weights dir and prune old ones.

    Snapshot directories are named `<YYYYMMDD-HHMMSS>_step_<step:08d>` so lexicographic sorting
    always follows wall-clock creation order even after a rollback to a lower step number.
    Safe against future saves because minagi/store.py writes to .tmp + os.replace() (new inode).
    """
    src = Path(wdir).resolve()
    if not src.exists():
        return None
    snap_root = src.parent / f"{src.name}_snapshots"
    snap_root.mkdir(parents=True, exist_ok=True)
    ts = ts_override or time.strftime("%Y%m%d-%H%M%S", time.localtime())
    base_name = f"{ts}_step_{int(step):08d}"
    name = base_name
    suffix = 1
    while (snap_root / name).exists():
        name = f"{base_name}_{suffix:02d}"
        suffix += 1
    tmp = snap_root / f".{name}.tmp"
    dst = snap_root / name
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run(["cp", "-al", str(src), str(tmp)], check=True)
    os.rename(tmp, dst)

    def _sort_key(p: Path) -> str:
        n = p.name
        if n.startswith("step_"):
            parts = n.split("_")
            if len(parts) >= 3:
                return f"{parts[2]}_{parts[1]}"
        return n

    snaps = sorted(
        [
            p for p in snap_root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and ("_step_" in p.name or p.name.startswith("step_"))
        ],
        key=_sort_key,
    )
    keep: set[Path] = set(snaps[-keep_recent:])
    by_day: dict[str, Path] = {}
    for p in snaps:
        k = _sort_key(p)
        if len(k) >= 8 and k[:8].isdigit():
            by_day[k[:8]] = p
    for day in sorted(by_day.keys())[-keep_daily_days:]:
        keep.add(by_day[day])
    for p in snaps:
        if p not in keep:
            shutil.rmtree(p, ignore_errors=True)
    return dst
