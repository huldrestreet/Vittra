#!/usr/bin/env python3
"""heldout_leak_check.py — Verify zero file-hash leakage between `cl_val` and training shards.

Compares the SHA-256 digest of every validation shard under `<root>/data/cl_val/<lane>/`
against all training files under `<root>/data/fas1` (using exact byte size as a fast
pre-filter before hashing). Read-only; exits non-zero if any overlap is detected.

Usage:
    python3 heldout_leak_check.py --local /path/to/mini-AGI
"""
import glob
import hashlib
import os
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_root(root, val_rel="data/cl_val", train_rel="data/fas1"):
    val_hashes, val_counts = {}, {}
    val_base = os.path.join(root, val_rel)
    train_base = os.path.join(root, train_rel)
    for lane in sorted(os.listdir(val_base)):
        lane_dir = os.path.join(val_base, lane)
        if not os.path.isdir(lane_dir):
            continue
        val_counts[lane] = 0
        for p in glob.glob(os.path.join(lane_dir, "*")):
            if os.path.isfile(p):
                val_hashes[sha256_file(p)] = (lane, os.path.basename(p), os.path.getsize(p))
                val_counts[lane] += 1
    sizes = {v[2] for v in val_hashes.values()}
    hits = {}
    n_train = 0
    for dirpath, _, files in os.walk(train_base):
        for fn in files:
            p = os.path.join(dirpath, fn)
            n_train += 1
            try:
                if os.path.getsize(p) in sizes:
                    digest = sha256_file(p)
                    if digest in val_hashes:
                        hits.setdefault(val_hashes[digest][0], []).append((p, val_hashes[digest][1]))
            except OSError:
                pass
    print("held-out shards : %d across %d lanes" % (len(val_hashes), len(val_counts)))
    print("training shards : %d" % n_train)
    total_leaks = 0
    for lane in sorted(val_counts):
        leaked = hits.get(lane, [])
        total_leaks += len(leaked)
        status = "LEAK" if leaked else "CLEAN"
        print("%-20s %d/%d  %s" % (lane, len(leaked), val_counts[lane], status))
        for p, _ in leaked[:5]:
            print("    ", p)
    print("TOTAL leaked shards: %d" % total_leaks)
    return 1 if total_leaks else 0


def main():
    if "--local" in sys.argv:
        idx = sys.argv.index("--local")
        if idx + 1 >= len(sys.argv):
            sys.exit("Usage: python3 heldout_leak_check.py --local <root_dir> [val_rel] [train_rel]")
        root = sys.argv[idx + 1]
        val_rel = sys.argv[idx + 2] if idx + 2 < len(sys.argv) else "data/cl_val"
        train_rel = sys.argv[idx + 3] if idx + 3 < len(sys.argv) else "data/fas1"
        sys.exit(check_root(root, val_rel=val_rel, train_rel=train_rel))
    sys.exit("Usage: python3 heldout_leak_check.py --local <root_dir> [val_rel] [train_rel]")


if __name__ == "__main__":
    main()
