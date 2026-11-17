#!/usr/bin/env python3
"""mal_uppfyllnad.py — hur mycket av varje lane är NYTT (mot 25 %-golvet)?

Räknar per lane: andel dokument och tecken som inte är `r3-behållen*`, samt
jämför mot behovet (+25 % av lanens tecken vid oförändrad gammal volym).
"""
import glob
import hashlib
import json
import os

EOT = chr(60) + "|endoftext|" + chr(62)
BASE = "/opt/mini-agi/runda4_work/staging"

rader = []
for d in sorted(glob.glob(BASE + "/*/")):
    lane = os.path.basename(d.rstrip("/"))
    if lane.startswith("_") or lane.endswith(".saga-orig"):
        continue
    if not os.path.isdir(os.path.join(d, "cl_val")):
        continue
    idx = {}
    p = os.path.join(d, "INDEX.jsonl")
    if os.path.exists(p):
        for rad in open(p, encoding="utf-8"):
            if rad.strip():
                r = json.loads(rad)
                idx[r["sha256"]] = r
    sf = sorted(glob.glob(os.path.join(d, "shard-*.txt")))
    hel = ""
    for s in sf:
        hel += open(s, encoding="utf-8", errors="ignore").read()
    dok = [b.strip() for b in hel.split(EOT) if b.strip()]
    gammal_t = ny_t = 0.0
    gammal_n = ny_n = 0
    for x in dok:
        r = idx.get(hashlib.sha256(x.encode()).hexdigest(), {})
        typ = (r.get("typ") or "")
        if typ.startswith("r3-"):
            gammal_t += len(x)
            gammal_n += 1
        else:
            ny_t += len(x)
            ny_n += 1
    tot = gammal_t + ny_t
    if tot <= 0:
        continue
    andel = ny_t / tot * 100
    # behov för 25 % nytt: ny = 0,25 * (gammal + ny) -> ny = gammal/3
    behov = gammal_t / 3
    rader.append((lane, tot / 1e6, gammal_t / 1e6, ny_t / 1e6, andel,
                  behov / 1e6, max(0.0, behov - ny_t) / 1e6, ny_n))

rader.sort(key=lambda r: r[4])
print("%-18s %8s %8s %8s %7s %9s %9s" % ("lane", "totalt M", "gammalt", "nytt", "nytt%", "behov25%", "saknas"))
print("-" * 78)
for lane, tot, g, n, andel, behov, saknas, nn in rader:
    flagga = "OK " if saknas == 0 else "   "
    print("%-18s %8.1f %8.1f %8.1f %6.1f%% %9.1f %8.1f %s"
          % (lane, tot, g, n, andel, behov, saknas, flagga))
print("-" * 78)
tot_alla = sum(r[1] for r in rader)
g_alla = sum(r[2] for r in rader)
n_alla = sum(r[3] for r in rader)
print("%-18s %8.1f %8.1f %8.1f %6.1f%%" % ("SUMMA", tot_alla, g_alla, n_alla, 100 * n_alla / tot_alla))
print("saknas totalt för 25 %%-golv i alla lanes: %.1f M" % sum(r[6] for r in rader))
