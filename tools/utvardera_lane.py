#!/usr/bin/env python3
"""utvardera_lane.py — utvärdering av en lane efter påfyllnad.

Svarar på fem frågor:
  1. Volym och sammansättning (typ/moment, nya vs burna).
  2. RLHF-mask — andelen assistentsvar som säger "As an AI…" (det vi tvättade
     bort ur en-chatt i R4; påfyllnad får inte återinföra den).
  3. Nivå som INSTRUMENTPANEL (LIX/FK), inte som grind — Toms beslut 2026-11-17.
  4. Dubbletter och nästan-dubbletter mot lanen själv.
  5. Tre ordagranna prover från det nya materialet.

Kör: python3 utvardera_lane.py --lane staging/en-chatt-r4 --typ chatt-oasst2-smoltalk
"""
import argparse
import collections
import glob
import json
import re
import statistics
import sys

EOT = chr(60) + "|endoftext|" + chr(62)
MASK = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\bi am an ai\b|\blanguage model\b", re.I)


def lix(t):
    w = re.findall(r"[A-Za-zÅÄÖåäö]+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))
    return len(w) / s + 100 * sum(1 for x in w if len(x) > 6) / len(w)


def fk(t):
    w = re.findall(r"[A-Za-z']+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))

    def stav(x):
        x = x.lower()
        g = re.findall(r"[aeiouy]+", x)
        n = len(g)
        if x.endswith("e") and n > 1:
            n -= 1
        return max(1, n)

    return 0.39 * (len(w) / s) + 11.8 * (sum(stav(x) for x in w) / len(w)) - 15.59


ap = argparse.ArgumentParser()
ap.add_argument("--lane", required=True)
ap.add_argument("--typ", default="")
ap.add_argument("--lang", default="en")
a = ap.parse_args()
lane = a.lane.rstrip("/")

idx = {}
for rad in open(f"{lane}/INDEX.jsonl", encoding="utf-8"):
    if rad.strip():
        r = json.loads(rad)
        idx[r["sha256"]] = r

hel = "".join(open(p, encoding="utf-8", errors="ignore").read()
              for p in sorted(glob.glob(f"{lane}/shard-*.txt")))
dok = [b.strip() for b in hel.split(EOT) if b.strip()]

typ = collections.Counter()
moment = collections.Counter()
nya, burna = [], []
for d in dok:
    import hashlib
    r = idx.get(hashlib.sha256(d.encode()).hexdigest(), {})
    typ[r.get("typ", "?")] += 1
    moment[r.get("moment", "?")] += 1
    if a.typ and r.get("typ") == a.typ:
        nya.append(d)
    else:
        burna.append(d)

print("=== 1. VOLYM ===")
print("dok: %d | tecken: %.2f M | shards: %d" % (
    len(dok), sum(len(d) for d in dok) / 1e6,
    len(glob.glob(f"{lane}/shard-*.txt"))))
print("nya (typ=%s): %d dok / %.2f M" % (a.typ or "-", len(nya), sum(len(d) for d in nya) / 1e6))
print("burna: %d dok / %.2f M" % (len(burna), sum(len(d) for d in burna) / 1e6))
print("typer:", dict(typ.most_common(6)))
print("moment:", dict(moment.most_common(6)))

print("\n=== 2. RLHF-MASK ===")
for namn, grupp in (("NYA", nya), ("BURNA", burna)):
    n = sum(1 for d in grupp if MASK.search(d))
    print("  %-6s %4d/%d = %.2f %% säger 'as an AI'/'language model'"
          % (namn, n, len(grupp), 100 * n / max(1, len(grupp))))

print("\n=== 3. NIVÅ (instrumentpanel, inte grind) ===")
lixar = [x for x in (lix(d) for d in dok) if x is not None]
fkar = [x for x in (fk(d) for d in dok) if x is not None]
print("  LIX median %.1f · andel <=48 %.1f %% | FK median %.1f · andel <=12 %.1f %%"
      % (statistics.median(lixar), 100 * sum(1 for x in lixar if x <= 48) / len(lixar),
         statistics.median(fkar), 100 * sum(1 for x in fkar if x <= 12) / len(fkar)))
if nya:
    ln = [x for x in (lix(d) for d in nya) if x is not None]
    fn = [x for x in (fk(d) for d in nya) if x is not None]
    print("  nya:  LIX median %.1f | FK median %.1f" % (statistics.median(ln), statistics.median(fn)))

print("\n=== 4. DUBBLETTER ===")
sedda, dup = set(), 0
for d in dok:
    import hashlib
    hn = hashlib.sha256(" ".join(d.lower().split()).encode()).hexdigest()
    if hn in sedda:
        dup += 1
    sedda.add(hn)
print("  interna normaliserade dubbletter: %d" % dup)

print("\n=== 5. PROVER (nya) ===")
import random
random.seed(3)
for d in random.sample(nya, min(3, len(nya))) if nya else []:
    print("---")
    print(d[:420].replace("\n", " | "))
