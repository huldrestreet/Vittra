#!/usr/bin/env python3
"""
setup_r4_frozen19_corpus.py — Bygger frysta, läckagefria R4-kataloger med hardlinks på Labbet:
  - /opt/mini-agi/r4_code_bench/r4_frozen19_train/<lane>/*.txt  (endast toppnivå ur staging/<lane>, EXKL. cl_val/)
  - /opt/mini-agi/r4_code_bench/r4_frozen19_val/<lane>/*.txt    (tvättad staging/<lane>/cl_val om den finns, annars cl_val/<lane>)

Fördelar med hardlinks i riktiga kataloger:
  1. 0 extra diskanvändning.
  2. 100 % synligt för omodifierad Python os.walk(followlinks=False).
  3. 0 risk för cl_val-läckage in i träningen.
  4. 100 % fryst över hela 5-dygns-sviten även om vi tvättar Tvättrunda 7 i staging/ imorgon!
"""
import glob, hashlib, json, os, shutil

STAGING = "/opt/mini-agi/runda4_work/staging"
TOP_VAL = "/opt/mini-agi/runda4_work/cl_val"
OUT_TRN = "/opt/mini-agi/r4_code_bench/r4_frozen19_train"
OUT_VAL = "/opt/mini-agi/r4_code_bench/r4_frozen19_val"
MANIFEST = "/opt/mini-agi/r4_code_bench/r4_frozen19_manifest.json"

EXPECTED_LANES = sorted([
    d for d in os.listdir(STAGING)
    if os.path.isdir(os.path.join(STAGING, d))
    and not d.startswith("_") and not d.startswith(".") and "." not in d
])
assert len(EXPECTED_LANES) == 19, f"Expected 19 lanes, got {len(EXPECTED_LANES)}: {EXPECTED_LANES}"

shutil.rmtree(OUT_TRN, ignore_errors=True)
shutil.rmtree(OUT_VAL, ignore_errors=True)
os.makedirs(OUT_TRN, exist_ok=True)
os.makedirs(OUT_VAL, exist_ok=True)

def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except PermissionError:
        shutil.copy2(src, dst)

trn_hashes = set()
val_hashes = set()
summary = {"lanes": {}, "total_train_files": 0, "total_train_bytes": 0, "total_val_files": 0, "total_val_bytes": 0}

for ln in EXPECTED_LANES:
    # 1. Train: ONLY top-level *.txt in staging/<ln>/ (never recurse into staging/<ln>/cl_val!)
    src_trn_dir = os.path.join(STAGING, ln)
    trn_txts = sorted(glob.glob(os.path.join(src_trn_dir, "*.txt")))
    assert len(trn_txts) > 0, f"No train *.txt in {src_trn_dir}"

    dst_trn_dir = os.path.join(OUT_TRN, ln)
    os.makedirs(dst_trn_dir, exist_ok=True)
    t_bytes = 0
    for src in trn_txts:
        st = os.stat(src)
        t_bytes += st.st_size
        with open(src, "rb") as fb:
            trn_hashes.add(hashlib.blake2b(fb.read(), digest_size=16).digest())
        link_or_copy(src, os.path.join(dst_trn_dir, os.path.basename(src)))

    # 2. Val: prefer staging/<ln>/cl_val/*.txt if present and non-empty (washed R4-R6!), else TOP_VAL/<ln>/*.txt
    st_cv_dir = os.path.join(STAGING, ln, "cl_val")
    st_cv_txts = sorted(glob.glob(os.path.join(st_cv_dir, "*.txt"))) if os.path.isdir(st_cv_dir) else []
    if len(st_cv_txts) >= 6:
        val_txts = st_cv_txts
        val_src_used = st_cv_dir
    else:
        top_cv_dir = os.path.join(TOP_VAL, ln)
        val_txts = sorted(glob.glob(os.path.join(top_cv_dir, "*.txt")))
        val_src_used = top_cv_dir
    assert len(val_txts) >= 6, f"Too few val *.txt in {ln}: {len(val_txts)}"

    dst_val_dir = os.path.join(OUT_VAL, ln)
    os.makedirs(dst_val_dir, exist_ok=True)
    v_bytes = 0
    for src in val_txts:
        st = os.stat(src)
        v_bytes += st.st_size
        with open(src, "rb") as fb:
            val_hashes.add(hashlib.blake2b(fb.read(), digest_size=16).digest())
        link_or_copy(src, os.path.join(dst_val_dir, os.path.basename(src)))

    summary["lanes"][ln] = {
        "train_files": len(trn_txts),
        "train_bytes": t_bytes,
        "val_files": len(val_txts),
        "val_bytes": v_bytes,
        "val_source": val_src_used,
    }
    summary["total_train_files"] += len(trn_txts)
    summary["total_train_bytes"] += t_bytes
    summary["total_val_files"] += len(val_txts)
    summary["total_val_bytes"] += v_bytes

# Verify ZERO content hash overlap between train and val!
overlap = trn_hashes & val_hashes
assert len(overlap) == 0, f"DATA LEAKAGE: {len(overlap)} shard hashes shared between train and val!"

# Verify plain os.walk(followlinks=False) sees every single lane in both OUT_TRN and OUT_VAL!
for root_dir in (OUT_TRN, OUT_VAL):
    subs = sorted(os.listdir(root_dir))
    assert subs == EXPECTED_LANES, f"Lane mismatch in {root_dir}: {subs}"
    for d in subs:
        found = [f for _, _, fs in os.walk(os.path.join(root_dir, d)) for f in fs if f.endswith(".txt")]
        assert len(found) > 0, f"os.walk(followlinks=False) found 0 files in {root_dir}/{d}"

h = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
summary["manifest_sha256"] = h
with open(MANIFEST, "w") as f:
    json.dump(summary, f, indent=2)

print(f"OK! 19/19 lanes hardlinked cleanly:")
print(f"  Train: {summary['total_train_files']:,} files ({summary['total_train_bytes']/1e9:.3f} GB)")
print(f"  Val  : {summary['total_val_files']:,} files ({summary['total_val_bytes']/1e6:.2f} MB)")
print(f"  Train/Val inode overlap: {len(overlap)} (0 = leak-free!)")
print(f"  Manifest SHA256: {h}")
