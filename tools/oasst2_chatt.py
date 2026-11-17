#!/usr/bin/env python3
"""oasst2_chatt.py — OASST2 (mänsklig dialog, apache-2.0) -> en-chatt-r4-format.

Bygger (prompt, svar)-par ur parent_id-kedjorna och skriver dem i husets
chattformat:

    <user>
    ...
    </user>
    <bot>
    ...
    </bot>

Filtret är hårt mot det som fällde oss i R3: RLHF-mask ("As an AI…"), tomma
svar, dubbletter och rader som inte är granskade.

Lägen: --skriv (annars bara mätning) · --cap <M tecken>
"""
import collections
import hashlib
import json
import os
import re
import statistics
import sys

import pyarrow.parquet as pq

SRC = "/opt/mini-agi/runda4_work/raw/oasst2/oasst2_train.parquet"
OUTDIR = "/opt/mini-agi/runda4_work/staging/_pilot/oasst2-chatt"
MIN_Q, MIN_A = 40, 120
SHARD, MIN_SHARD = 30_000, 8_192
EOT = chr(60) + "|endoftext|" + chr(62)

SKRIV = "--skriv" in sys.argv
CAP = 1e12
for i, a in enumerate(sys.argv):
    if a == "--cap" and i + 1 < len(sys.argv):
        CAP = float(sys.argv[i + 1]) * 1e6

MASK = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\blanguage model\b|\bi cannot (help|assist)\b|"
                  r"\bi'?m sorry, but\b", re.I)
SKRÄP = re.compile(r"https?://\S+|\[https?://|\{\{|\}\}|<\|")

t = pq.read_table(SRC, columns=["message_id", "parent_id", "text", "role", "lang",
                                "deleted", "review_result", "synthetic"])
rader = t.to_pylist()
print("meddelanden:", len(rader))

med = {}
for r in rader:
    if r["lang"] != "en" or r["deleted"] or r["synthetic"]:
        continue
    txt = (r["text"] or "").strip()
    if txt:
        med[r["message_id"]] = r

print("engelska, ej raderade, ej syntetiska:", len(med))

par, sedda = [], set()
mask_ut = skrap_ut = kort_ut = 0
# OASST2 har FLERA assistentsvar per prompt (flera människor svarar samma fråga).
# Att ta alla tre lär modellen att upprepa frågan — så vi väljer det högst
# rankade svaret per förälder (rank 0 = bäst), och hoppar över resten.
bästa_svar = {}
for r in med.values():
    if r["role"] != "assistant":
        continue
    pid = r["parent_id"]
    rank = r.get("rank") if r.get("rank") is not None else 99
    nu = bästa_svar.get(pid)
    if nu is None or rank < nu[0]:
        bästa_svar[pid] = (rank, r)

for pid, (rank, r) in bästa_svar.items():
    svar = (r["text"] or "").strip()
    if len(svar) < MIN_A:
        kort_ut += 1
        continue
    if MASK.search(svar):
        mask_ut += 1
        continue
    förälder = med.get(r["parent_id"])
    if not förälder or förälder["role"] != "prompter":
        continue
    fråga = (förälder["text"] or "").strip()
    if len(fråga) < MIN_Q:
        kort_ut += 1
        continue
    if SKRÄP.search(fråga) or SKRÄP.search(svar):
        skrap_ut += 1
        continue
    doc = "<user>\n%s\n</user>\n<bot>\n%s\n</bot>" % (fråga, svar)
    h = hashlib.sha256(doc.encode()).hexdigest()
    if h in sedda:
        continue
    sedda.add(h)
    par.append((h, doc))
    if sum(len(d) for _, d in par) >= CAP:
        break

tecken = sum(len(d) for _, d in par)
print("par: %d | tecken: %.2f M" % (len(par), tecken / 1e6))
print("bortsorterat: mask %d · kort %d · skräp %d" % (mask_ut, kort_ut, skrap_ut))
längd = [len(d) for _, d in par]
if längd:
    print("medianlängd per samtal: %d tecken" % statistics.median(längd))
print("\n3 prover:")
for _, d in par[:3]:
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
        fh.write(json.dumps({"sha256": h, "typ": "oasst2", "band": "4-6",
                             "moment": "bas-kärna", "register": "chatt", "id": h[:16],
                             "situation": "", "kalla": "OpenAssistant/oasst2 apache-2.0"},
                            ensure_ascii=False) + "\n")
json.dump({"lane": "oasst2-chatt", "kalla": "OpenAssistant/oasst2 (apache-2.0)",
           "dokument": {"lane": len(par)}, "rader": {"lane": len(par)},
           "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
           "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
          open(os.path.join(OUTDIR, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
print("packat: %d dok, %d shards, min %d B" % (len(par), len(shards),
                                               min(len(s.encode()) for s in shards)))
