#!/usr/bin/env python3
"""Cross-Round / Train-Val Leakage Audit Gate for Vittra corpora.

Builds 256-byte non-overlapping blake2b fingerprints of every held-out validation
document in `--val-dir` and scans one or more `--train-dir` trees for exact
block matches. Fast (~30s for 3 GB on CPU) and zero third-party dependencies.

Usage:
  python3 tools/check_cross_round_leakage.py \
      --val-dir /path/to/runda5_cl_val \
      --train-dir /path/to/runda5_train \
      [--out /path/to/report.json] [--max-overlap-pct 1.0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

BLOCK = 256


def fp(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=8).digest()


def index_val(val_dir: Path) -> tuple[dict[bytes, set[str]], dict[str, int]]:
    fp_to_lanes: dict[bytes, set[str]] = {}
    lane_blocks: dict[str, int] = {}
    for ldir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
        lane = ldir.name
        n_blk = 0
        for f in sorted(ldir.glob("*.txt")):
            data = f.read_bytes()
            for off in range(0, len(data) - BLOCK + 1, BLOCK):
                chunk = data[off : off + BLOCK]
                # skip whitespace/EOT-heavy padding blocks
                if len(chunk.strip()) < 160:
                    continue
                h = fp(chunk)
                fp_to_lanes.setdefault(h, set()).add(lane)
                n_blk += 1
        lane_blocks[lane] = n_blk
    return fp_to_lanes, lane_blocks


def scan_train(train_dir: Path, fp_to_lanes: dict[bytes, set[str]]) -> dict[str, set[bytes]]:
    hits: dict[str, set[bytes]] = {}
    for ldir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        for f in sorted(ldir.glob("*.txt")):
            data = f.read_bytes()
            # Scan at 256-byte stride (fast) + 128-byte offset for alignment safety
            for stride_off in (0, 128):
                for off in range(stride_off, len(data) - BLOCK + 1, BLOCK):
                    h = fp(data[off : off + BLOCK])
                    lanes = fp_to_lanes.get(h)
                    if lanes:
                        for ln in lanes:
                            hits.setdefault(ln, set()).add(h)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Vittra Cross-Round Leakage Audit Gate")
    ap.add_argument("--val-dir", required=True, type=Path)
    ap.add_argument("--train-dir", required=True, action="append", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-overlap-pct", type=float, default=1.0,
                    help="Fail (exit 1) if any val lane exceeds this %% block overlap")
    args = ap.parse_args()

    t0 = time.time()
    fp_to_lanes, lane_blocks = index_val(args.val_dir)
    print(f"Indexed {len(lane_blocks)} val lanes ({sum(lane_blocks.values()):,} 256B blocks) in {time.time()-t0:.1f}s", flush=True)

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "val_dir": args.val_dir.name,
        "block_bytes": BLOCK,
        "max_overlap_pct": args.max_overlap_pct,
        "scans": {},
    }
    any_fail = False
    for tdir in args.train_dir:
        t1 = time.time()
        hits = scan_train(tdir, fp_to_lanes)
        per_lane = {}
        print(f"\n=== Scan vs {tdir.name} ({time.time()-t1:.1f}s) ===", flush=True)
        for ln, n_blk in sorted(lane_blocks.items()):
            nh = len(hits.get(ln, ()))
            pct = (100.0 * nh / n_blk) if n_blk else 0.0
            status = "FAIL" if pct > args.max_overlap_pct else "OK"
            if status == "FAIL":
                any_fail = True
            per_lane[ln] = {"matched_blocks": nh, "total_blocks": n_blk, "overlap_pct": round(pct, 3), "status": status}
            if nh > 0 or status == "FAIL":
                print(f"  {ln:20s}: {nh:5d}/{n_blk:6d} ({pct:6.3f}%) [{status}]", flush=True)
        zero_lanes = sum(1 for v in per_lane.values() if v["matched_blocks"] == 0)
        print(f"  Summary: {zero_lanes}/{len(lane_blocks)} lanes have 0.000% overlap | gate={'FAIL' if any_fail else 'PASS'}", flush=True)
        report["scans"][tdir.name] = per_lane

    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}", flush=True)
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
