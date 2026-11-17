#!/usr/bin/env python3
"""Tar bort dokument som verifieraren fäller på 'a op b = c'-aritmetik.

Används när ett enstaka dokument bär en medvetet "felaktig" ekvation som grindar
fäller (mätt: ett NO-dokument som diskuterar tesen 1+1=1). Dokumentet hör inte i
lanen ändå — det är filosofi om aritmetik, inte naturvetenskap.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, "/opt/mini-agi/runda4_work/tools")
import verifiera_lane_r4 as V

EOT = chr(60) + "|endoftext|" + chr(62)
MAKS, MIN = 30000, 8192


def packa(dok):
    shardar, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > MAKS:
            shardar.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shardar.append(EOT.join(buf) + EOT)
    i = len(shardar) - 1
    while i > 0:
        if len(shardar[i]) < MIN:
            shardar[i - 1] += shardar[i]
            shardar.pop(i)
        i -= 1
    if len(shardar) > 1 and len(shardar[0]) < MIN:
        shardar[1] = shardar[0] + shardar[1]
        shardar.pop(0)
    return shardar


def main():
    lane = sys.argv[1]
    apply = "--apply" in sys.argv
    språk = "sv"
    for i, a in enumerate(sys.argv):
        if a == "--lang" and i + 1 < len(sys.argv):
            språk = sys.argv[i + 1]
    sf = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
    dok = [b.strip() for b in hel.split(EOT) if b.strip()]
    kvar = [d for d in dok if not V.omberäkna(d, språk)]
    print("innan %d -> kvar %d (bort %d)" % (len(dok), len(kvar), len(dok) - len(kvar)))
    if not apply:
        return 0

    förälder = os.path.dirname(lane.rstrip("/"))
    bak = os.path.join(förälder, "_backup_pre_aritm_%s" % time.strftime("%Y%m%d_%H%M%S"),
                       os.path.basename(lane.rstrip("/")))
    os.makedirs(bak, exist_ok=True)
    for rot, _, filer in os.walk(lane):
        m = os.path.join(bak, os.path.relpath(rot, lane))
        os.makedirs(m, exist_ok=True)
        for f in filer:
            src, dst = os.path.join(rot, f), os.path.join(m, f)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    texter = packa(kvar)
    tmp = os.path.join(lane, "._ny_%d" % int(time.time()))
    os.makedirs(tmp, exist_ok=True)
    for n, t in enumerate(texter):
        open(os.path.join(tmp, "shard-%05d.txt" % n), "w", encoding="utf-8").write(t)
    for p in sf:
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
    with open(idx, "w", encoding="utf-8") as fh:
        for r in rader:
            if r.get("sha256") in kvar_hash:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    rp = os.path.join(lane, "LANE-RAPPORT.json")
    rap = json.load(open(rp))
    sf2 = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    sh = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sf2]
    h2 = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf2)
    d2 = [b.strip() for b in h2.split(EOT) if b.strip()]
    rap["dokument"]["lane"] = len(d2)
    rap["rader"]["lane"] = len(d2)
    rap["tecken"]["lane"] = sum(len(x) for x in d2)
    rap["byte"]["lane"] = sum(os.path.getsize(p) for p in sf2)
    rap["shards"]["lane"] = len(sf2)
    rap["packhash"]["lane"] = hashlib.sha256("".join(sh).encode()).hexdigest()
    rap["tvattad"] = rap.get("tvattad", "") + "+aritmetik-20261117"
    json.dump(rap, open(rp, "w"), indent=2, ensure_ascii=False)
    print("efter: %d dok, %d shards" % (len(d2), len(sf2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
