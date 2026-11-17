#!/usr/bin/env python3
"""ell_chatt.py — English Language Learners (Stack Exchange) -> en-chatt-format.

Källa: dumps från archive.org, CC BY-SA 4.0. Bara Posts.xml används (Users.xml
innehåller personuppgifter och rörs inte).

Bygger (fråga, bästa svar)-par: accepterat svar om det finns, annars högst
röstat. Rensar HTML och skriver husets chattformat:

    <user>
    ...
    </user>
    <bot>
    ...
    </bot>

Lägen: --skriv · --cap <M tecken>
"""
import hashlib
import html
import json
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET

SRC = "/opt/mini-agi/runda4_work/raw/stackexchange/Posts.xml"
OUTDIR = "/opt/mini-agi/runda4_work/staging/_pilot/ell-chatt"
MIN_Q, MIN_A = 40, 200
SHARD, MIN_SHARD = 30_000, 8_192
EOT = chr(60) + "|endoftext|" + chr(62)

SKRIV = "--skriv" in sys.argv
CAP = 1e12
for i, a in enumerate(sys.argv):
    if a == "--cap" and i + 1 < len(sys.argv):
        CAP = float(sys.argv[i + 1]) * 1e6

MASK = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\blanguage model\b", re.I)
SKRÄP = re.compile(r"\{\{|\}\}|<\|")


def rensa_h(t: str) -> str:
    if not t:
        return ""
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<code>(.*?)</code>", r" \1 ", t, flags=re.S | re.I)
    t = re.sub(r"<pre>(.*?)</pre>", r" \1 ", t, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"</p>", "\n\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


print("läser", SRC, flush=True)
frågor, svar = {}, {}
# root.clear() per rad är inte kosmetika: utan den växer ElementTree-trädet med
# hela filen och processen dör tyst mitt i en 325 MB-dump (mätt 2026-11-17).
context = ET.iterparse(SRC, events=("start", "end"))
_, root = next(context)
for event, el in context:
    if event != "end" or el.tag != "row":
        continue
    typ = el.get("PostTypeId")
    if typ == "1":
        frågor[el.get("Id")] = {
            "titel": el.get("Title") or "",
            "body": el.get("Body") or "",
            "acc": el.get("AcceptedAnswerId"),
            "score": int(el.get("Score") or 0),
        }
    elif typ == "2":
        p = el.get("ParentId")
        if p:
            svar.setdefault(p, []).append({
                "body": el.get("Body") or "",
                "score": int(el.get("Score") or 0),
                "id": el.get("Id"),
            })
    el.clear()
    root.clear()

print("frågor: %d | föräldrar med svar: %d" % (len(frågor), len(svar)))

par, sedda = [], set()
mask_ut = kort_ut = skrap_ut = 0
for qid, q in frågor.items():
    kand = svar.get(qid) or []
    if not kand:
        continue
    bästa = None
    if q["acc"]:
        bästa = next((s for s in kand if s["id"] == q["acc"]), None)
    if bästa is None:
        bästa = max(kand, key=lambda s: s["score"])
    fråga = rensa_h(q["body"])
    if q["titel"]:
        fråga = q["titel"].strip() + "\n\n" + fråga
    svar_t = rensa_h(bästa["body"])
    if len(svar_t) < MIN_A or len(fråga) < MIN_Q:
        kort_ut += 1
        continue
    if MASK.search(svar_t):
        mask_ut += 1
        continue
    if SKRÄP.search(fråga) or SKRÄP.search(svar_t):
        skrap_ut += 1
        continue
    doc = "<user>\n%s\n</user>\n<bot>\n%s\n</bot>" % (fråga, svar_t)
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
if par:
    print("medianlängd: %d tecken" % statistics.median([len(d) for _, d in par]))
    print("\n2 prover:")
    for _, d in par[:2]:
        print("---")
        print(d[:420].replace("\n", " | "))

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
        fh.write(json.dumps({"sha256": h, "typ": "ell-stackexchange", "band": "4-6",
                             "moment": "bas-kärna", "register": "chatt", "id": h[:16],
                             "situation": "", "kalla": "ell.stackexchange.com CC BY-SA 4.0"},
                            ensure_ascii=False) + "\n")
json.dump({"lane": "ell-chatt", "kalla": "ell.stackexchange.com (CC BY-SA 4.0)",
           "dokument": {"lane": len(par)}, "rader": {"lane": len(par)},
           "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
           "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
          open(os.path.join(OUTDIR, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
print("packat: %d dok, %d shards, min %d B" % (len(par), len(shards),
                                               min(len(s.encode()) for s in shards)))
