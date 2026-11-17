#!/usr/bin/env python3
"""mal_uppfyllnad2.py — andel nytt material per lane, strömmande (låg minnesfot).

Varför v2: v1 byggde hela lanen som en enda sträng (`hel += ...`), vilket på
sv-web (706 MB) både tog minuter och kunde fastna. Här läses en shard i taget,
dokumenten räknas per typ och kastas direkt.

Typen slås upp på sha256 i lane-INDEX. Dokument som inte finns i INDEX räknas
som okända (redovisas separat) — de kan vara rester från äldre packningar.
"""
import glob
import hashlib
import json
import os
import sys

EOT = chr(60) + "|endoftext|" + chr(62)
BASE = sys.argv[1] if len(sys.argv) > 1 else "/opt/mini-agi/runda4_work/staging"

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
                idx[r["sha256"]] = r.get("typ") or ""

    gammal_t = ny_t = 0
    gammal_n = ny_n = okand_t = okand_n = 0
    for s in sorted(glob.glob(os.path.join(d, "shard-*.txt"))):
        try:
            txt = open(s, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for bit in txt.split(EOT):
            bit = bit.strip()
            if not bit:
                continue
            typ = idx.get(hashlib.sha256(bit.encode()).hexdigest())
            if typ is None:
                okand_t += len(bit)
                okand_n += 1
            elif typ.startswith("r3-"):
                gammal_t += len(bit)
                gammal_n += 1
            else:
                ny_t += len(bit)
                ny_n += 1
        del txt

    tot = gammal_t + ny_t + okand_t
    if tot <= 0:
        continue
    # okända räknas som gamla (försiktighetsprincip)
    g_eff = gammal_t + okand_t
    andel = ny_t / tot * 100
    behov = g_eff / 3          # 25 % nytt => ny = gammal/3
    rader.append((lane, tot / 1e6, g_eff / 1e6, ny_t / 1e6, andel,
                  behov / 1e6, max(0.0, behov - ny_t) / 1e6, ny_n, okand_n))
    print("  klar: %-18s %.1f M" % (lane, tot / 1e6), flush=True)

rader.sort(key=lambda r: r[4])
print()
print("%-18s %8s %8s %8s %7s %9s %8s %5s" %
      ("lane", "totalt M", "gammalt", "nytt", "nytt%", "behov25%", "saknas", "okänd"))
print("-" * 82)
for lane, tot, g, n, andel, behov, saknas, _, okand in rader:
    print("%-18s %8.1f %8.1f %8.1f %6.1f%% %9.1f %8.1f %5d %s"
          % (lane, tot, g, n, andel, behov, saknas, okand,
             "OK" if saknas <= 0 else ""))
print("-" * 82)
tot_alla = sum(r[1] for r in rader)
g_alla = sum(r[2] for r in rader)
n_alla = sum(r[3] for r in rader)
print("%-18s %8.1f %8.1f %8.1f %6.1f%%" % ("SUMMA", tot_alla, g_alla, n_alla, 100 * n_alla / tot_alla))
print("saknas totalt för 25 %%-golv: %.1f M tecken" % sum(r[6] for r in rader))
print("lanes under golvet: %d av %d" % (sum(1 for r in rader if r[6] > 0), len(rader)))
