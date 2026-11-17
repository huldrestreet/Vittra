#!/usr/bin/env python3
"""gallra_niva.py — tar bort dokument över en LIX/FK-tröskel ur en lane (väg c).

Ordning (husets regel efter sv-web-incidenten):
  1. `cp -al`-backup, fallback till kopior när hardlinks nekas (protected_hardlinks).
  2. Läs hela strömmen, behåll dokument <= tröskel, packa om dokumentgränsat (min 8 192 B).
  3. INDEX skrivs om från disken: rader vars sha256 finns kvar behålls, övriga faller.
  4. LANE-RAPPORT räknas mot disk.

Lägen: --dry-run (default) | --apply
Kör: python3 gallra_niva.py --lane staging/sv-so-r4 --troskel 60 [--apply]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

EOT = chr(60) + "|endoftext|" + chr(62)
MAKS_SHARD, MIN_SHARD = 30000, 8192


def lix(t):
    w = re.findall(r"[A-Za-zÅÄÖåäö]+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))
    return len(w) / s + 100 * sum(1 for x in w if len(x) > 6) / len(w)


def packa(dok):
    shardar, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > MAKS_SHARD:
            shardar.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shardar.append(EOT.join(buf) + EOT)
    i = len(shardar) - 1
    while i > 0:
        if len(shardar[i]) < MIN_SHARD:
            shardar[i - 1] += shardar[i]
            shardar.pop(i)
        i -= 1
    if len(shardar) > 1 and len(shardar[0]) < MIN_SHARD:
        shardar[1] = shardar[0] + shardar[1]
        shardar.pop(0)
    return shardar


def backup(katalog, mål):
    os.makedirs(mål, exist_ok=True)
    länk = kopia = 0
    for rot, _, filer in os.walk(katalog):
        m = os.path.join(mål, os.path.relpath(rot, katalog))
        os.makedirs(m, exist_ok=True)
        for f in filer:
            src, dst = os.path.join(rot, f), os.path.join(m, f)
            try:
                os.link(src, dst)
                länk += 1
            except OSError:
                shutil.copy2(src, dst)
                kopia += 1
    return "hardlinks %d, kopior %d" % (länk, kopia)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--troskel", type=float, required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup-dir", default="")
    a = ap.parse_args()
    lane = a.lane.rstrip("/")

    sf = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
    dok = [b.strip() for b in hel.split(EOT) if b.strip()]
    par = [(d, lix(d)) for d in dok]
    kvar = [d for d, l in par if l is not None and l <= a.troskel]
    bort = [d for d, l in par if l is None or l > a.troskel]

    import statistics
    med_innan = statistics.median([l for _, l in par if l is not None])
    med_efter = statistics.median([lix(d) for d in kvar])
    info = {
        "lane": lane, "tröskel": a.troskel, "läge": "apply" if a.apply else "dry-run",
        "dok_innan": len(dok), "dok_kvar": len(kvar), "dok_bort": len(bort),
        "tecken_innan_M": round(sum(len(d) for d in dok) / 1e6, 2),
        "tecken_kvar_M": round(sum(len(d) for d in kvar) / 1e6, 2),
        "median_innan": round(med_innan, 1), "median_efter": round(med_efter, 1),
    }
    print(json.dumps(info, indent=1, ensure_ascii=False))
    if not a.apply:
        return 0

    förälder = a.backup_dir.rstrip("/") if a.backup_dir else os.path.dirname(lane)
    info["backup"] = backup(lane, os.path.join(
        förälder, "_backup_pre_gallring_%s" % time.strftime("%Y%m%d_%H%M%S"), os.path.basename(lane)))

    texter = packa(kvar)
    tmp = os.path.join(lane, "._ny_%d_%d" % (os.getpid(), int(time.time())))
    os.makedirs(tmp, exist_ok=True)
    for n, t in enumerate(texter):
        open(os.path.join(tmp, "shard-%05d.txt" % n), "w", encoding="utf-8").write(t)
    for p in list(sf):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    for n in range(len(texter)):
        nm = "shard-%05d.txt" % n
        os.replace(os.path.join(tmp, nm), os.path.join(lane, nm))
    shutil.rmtree(tmp, ignore_errors=True)
    giltiga = {os.path.join(lane, "shard-%05d.txt" % n) for n in range(len(texter))}
    for p in sorted(glob.glob(os.path.join(lane, "shard-*.txt"))):
        if p not in giltiga:
            os.remove(p)

    kvar_hash = {hashlib.sha256(d.encode()).hexdigest() for d in kvar}
    idx = os.path.join(lane, "INDEX.jsonl")
    rader = [json.loads(l) for l in open(idx, encoding="utf-8") if l.strip()]
    behåll = [r for r in rader if r.get("sha256") in kvar_hash]
    with open(idx, "w", encoding="utf-8") as fh:
        for r in behåll:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    info["index_innan"] = len(rader)
    info["index_kvar"] = len(behåll)

    rp = os.path.join(lane, "LANE-RAPPORT.json")
    if os.path.exists(rp):
        rap = json.load(open(rp))
        sf2 = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
        sh = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sf2]
        h2 = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf2)
        d2 = [b.strip() for b in h2.split(EOT) if b.strip()]
        rap.setdefault("dokument", {})["lane"] = len(d2)
        rap.setdefault("rader", {})["lane"] = len(d2)
        rap.setdefault("tecken", {})["lane"] = sum(len(x) for x in d2)
        rap.setdefault("byte", {})["lane"] = sum(os.path.getsize(p) for p in sf2)
        rap.setdefault("shards", {})["lane"] = len(sf2)
        rap.setdefault("packhash", {})["lane"] = hashlib.sha256("".join(sh).encode()).hexdigest()
        rap["tvattad"] = rap.get("tvattad", "") + "+nivagallring-%g-20261117" % a.troskel
        json.dump(rap, open(rp, "w"), indent=2, ensure_ascii=False)
    info["shards_efter"] = len(glob.glob(os.path.join(lane, "shard-*.txt")))
    info["min_byte"] = min(os.path.getsize(p) for p in glob.glob(os.path.join(lane, "shard-*.txt")))
    print(json.dumps(info, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
