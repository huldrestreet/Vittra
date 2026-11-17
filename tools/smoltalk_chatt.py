#!/usr/bin/env python3
"""smoltalk_chatt.py — SmolTalk (HuggingFaceTB) -> en-chatt-format.

Toms beslut 2026-11-17: SmolTalk är en legitim källa. Datasetet är taggat
`synthetic` i sitt kort, och det skrivs in i protokollet — därför filtreras det
hårt mot samma RLHF-mask som vi tvättade bort ur en-chatt i R4.

Bara `smol-magpie-ultra` används: `everyday-conversations` har 2 260 rader och
proverna är artighetsfraser ("Hi there" -> "Hello! How can I help you today?"),
vilket inte bär något. magpie-ultra har 409 537 rader med förklarande svar.

Format ut: <user>...</user> <bot>...</bot> (flera turer staplas efter varandra).

Lägen: --skriv · --cap <M tecken> · --config <namn>
"""
import glob
import hashlib
import json
import os
import re
import statistics
import sys

import pyarrow.parquet as pq

BASE = "/opt/mini-agi/.cache/huggingface/hub/datasets--HuggingFaceTB--smoltalk"
RAW = "/opt/mini-agi/runda4_work/raw/smoltalk"
OUTDIR = "/opt/mini-agi/runda4_work/staging/_pilot/smoltalk-chatt"
MIN_TUR = 40
SHARD, MIN_SHARD = 30_000, 8_192
EOT = chr(60) + "|endoftext|" + chr(62)

SKRIV = "--skriv" in sys.argv
CAP = 1e12
CFG = "smol-magpie-ultra"
for i, a in enumerate(sys.argv):
    if a == "--cap" and i + 1 < len(sys.argv):
        CAP = float(sys.argv[i + 1]) * 1e6
    if a == "--config" and i + 1 < len(sys.argv):
        CFG = sys.argv[i + 1]

MASK = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\bi am an ai\b|\blanguage model\b|"
                  r"\bi cannot (help|assist|provide)\b|\bi'?m unable to\b|"
                  r"\bi apologi[sz]e, but\b", re.I)
SKRÄP = re.compile(r"\{\{|\}\}|<\|")


def hitta_filer():
    # filerna ligger antingen i HF-cachen eller i raw/ (nedladdade för hand)
    filer = sorted(glob.glob(os.path.join(BASE, "snapshots", "*", CFG, "train-*.parquet")))
    if not filer:
        filer = sorted(glob.glob(os.path.join(RAW, "*.parquet")))
    return filer


filer = hitta_filer()
print("config:", CFG, "| filer:", len(filer), flush=True)
if not filer:
    sys.exit("hittar inga parquet-filer för %s" % CFG)

par, sedda = [], set()
mask_ut = kort_ut = tur_ut = skrap_ut = 0
for f in filer:
    t = pq.read_table(f, columns=["messages"])
    for r in t.to_pylist():
        msgs = r.get("messages") or []
        delar = []
        for m in msgs:
            roll = (m.get("role") or "").lower()
            txt = (m.get("content") or "").strip()
            if roll == "system":
                tur_ut += 1
                continue
            if roll not in ("user", "assistant") or len(txt) < MIN_TUR:
                tur_ut += 1
                continue
            if roll == "assistant" and MASK.search(txt):
                mask_ut += 1
                delar = []
                break
            if SKRÄP.search(txt):
                skrap_ut += 1
                delar = []
                break
            delar.append("<%s>\n%s\n</%s>" % ("user" if roll == "user" else "bot", txt,
                                              "user" if roll == "user" else "bot"))
        if len(delar) < 2:
            kort_ut += 1
            continue
        doc = "\n".join(delar)
        h = hashlib.sha256(doc.encode()).hexdigest()
        if h in sedda:
            continue
        sedda.add(h)
        par.append((h, doc))
        if sum(len(d) for _, d in par) >= CAP:
            break
    if sum(len(d) for _, d in par) >= CAP:
        break

tecken = sum(len(d) for _, d in par)
print("samtal: %d | tecken: %.2f M" % (len(par), tecken / 1e6))
print("bortsorterat: mask %d · för korta %d · turproblem %d · skräp %d"
      % (mask_ut, kort_ut, tur_ut, skrap_ut))
if par:
    print("medianlängd: %d tecken" % statistics.median([len(d) for _, d in par]))
    print("\n2 prover:")
    for _, d in par[:2]:
        print("---")
        print(d[:400].replace("\n", " | "))

if not SKRIV:
    print("\n(dry-run)")
    sys.exit(0)

os.makedirs(OUTDIR, exist_ok=True)
for f in os.listdir(OUTDIR):
    if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
        os.remove(os.path.join(OUTDIR, f))

buf, shards = [], []
for _, d in par:
    if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > SHARD:
        shards.append(EOT.join(buf) + EOT)
        buf = []
    buf.append(d)
if buf:
    shards.append(EOT.join(buf) + EOT)
i = len(shards) - 1
while i > 0:
    if len(shards[i]) < MIN_SHARD:
        shards[i - 1] += shards[i]
        shards.pop(i)
    i -= 1
if len(shards) > 1 and len(shards[0]) < MIN_SHARD:
    shards[1] = shards[0] + shards[1]
    shards.pop(0)

for n, s in enumerate(shards):
    open(os.path.join(OUTDIR, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)
with open(os.path.join(OUTDIR, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
    for h, _ in par:
        fh.write(json.dumps({"sha256": h, "typ": "smoltalk-" + CFG, "band": "4-6",
                             "moment": "bas-kärna", "register": "chatt", "id": h[:16],
                             "situation": "", "kalla": "HuggingFaceTB/smoltalk (synthetic)"},
                            ensure_ascii=False) + "\n")
json.dump({"lane": "smoltalk-chatt", "kalla": "HuggingFaceTB/smoltalk %s (synthetic)" % CFG,
           "dokument": {"lane": len(par)}, "rader": {"lane": len(par)},
           "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
           "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
          open(os.path.join(OUTDIR, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
print("packat: %d dok, %d shards, min %d B" % (len(par), len(shards),
                                               min(len(s.encode()) for s in shards)))
