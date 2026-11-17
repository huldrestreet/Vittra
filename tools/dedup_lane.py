#!/usr/bin/env python3
"""dedup_lane.py — ta bort interna normaliserade dubbletter ur en lane.

Verifieraren räknar dubbletter på normaliserad form (lowercase + kollapsade
mellanrum), inte på rå sha256. Det här skriptet använder samma mått: behåller
första förekomsten, tar bort senare kopior, packar om dokumentgränsat och
skriver INDEX/RAPPORT från disken.

Kör: python3 tools/dedup_lane.py --lane staging/sv-wiki-r4 [--apply]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

EOT = chr(60) + "|endoftext|" + chr(62)
SHARD, MIN_SHARD = 30_000, 8_192


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    sedda, dok, bort = set(), [], 0
    for p in sorted(glob.glob(os.path.join(a.lane, "shard-*.txt"))):
        for b in open(p, encoding="utf-8", errors="ignore").read().split(EOT):
            b = b.strip()
            if not b:
                continue
            k = norm(b)
            if k in sedda:
                bort += 1
                continue
            sedda.add(k)
            dok.append(b)

    tecken = sum(len(d) for d in dok)
    print("dokument: %d | tecken: %.2f M | borttagna dubbletter: %d"
          % (len(dok), tecken / 1e6, bort))

    if not a.apply:
        print("(dry-run)")
        return 0

    shards, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > SHARD:
            shards.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shards.append(EOT.join(buf) + EOT)
    i = len(shards) - 1
    while i > 0:
        if len(shards[i].encode()) < MIN_SHARD:
            shards[i - 1] += shards[i]
            shards.pop(i)
        i -= 1
    if len(shards) > 1 and len(shards[0].encode()) < MIN_SHARD:
        shards[1] = shards[0] + shards[1]
        shards.pop(0)

    # exakt lista, aldrig glob
    gamla = sorted(f for f in os.listdir(a.lane) if f.startswith("shard-"))
    for f in gamla:
        os.remove(os.path.join(a.lane, f))
    for n, s in enumerate(shards):
        open(os.path.join(a.lane, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)

    # metadata: behåll per-dokument-rader från gamla INDEX där de finns
    gammal = {}
    ip = os.path.join(a.lane, "INDEX.jsonl")
    if os.path.exists(ip):
        for l in open(ip, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                gammal[d["sha256"]] = d
    with open(ip, "w", encoding="utf-8") as fh:
        for d in dok:
            h = hashlib.sha256(d.encode()).hexdigest()
            r = gammal.get(h) or {"sha256": h, "typ": "okänd", "band": "4-6",
                                  "moment": "", "register": "prosa", "id": h[:16],
                                  "situation": ""}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    rp = os.path.join(a.lane, "LANE-RAPPORT.json")
    r = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {"lane": os.path.basename(a.lane.rstrip("/"))}
    h = hashlib.sha256("".join(hashlib.sha256(s.encode()).hexdigest() for s in shards).encode()).hexdigest()
    # samma mått som verifiera_lane_r4.py: sha256 av konkateneringen av varje
    # shards hex-digest (inte sha256 över rå bytes)
    r.setdefault("dokument", {})["lane"] = len(dok)
    r.setdefault("rader", {})["lane"] = len(dok)
    r.setdefault("tecken", {})["lane"] = tecken
    r.setdefault("byte", {})["lane"] = sum(len(s.encode()) for s in shards)
    r.setdefault("shards", {})["lane"] = len(shards)
    r.setdefault("packhash", {})["lane"] = h.hexdigest()
    json.dump(r, open(rp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("ompackat: %d shards, min %d B" % (len(shards), min(len(s.encode()) for s in shards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
