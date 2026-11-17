#!/usr/bin/env python3
"""html_avkoda_lane.py — avkoda dubbelkodade HTML-entiteter i ett EOT-paket.

`svwiki_full.py` kör `html.unescape()` en gång, men Wikipedia-dumpar dubbelkodar
ibland (`&amp;nbsp;` -> `&nbsp;`). Resultatet är att `&nbsp;` — Wikipedias
tusentalsseparator — blir kvar i texten, och `intagsgrind.py` ser det som skräp
(SKRÄP-filtret fångar `&nbsp;`). Det kostade 28 828 dokument (~100 M tecken) i
första `sv-web`-intaget 2026-11-17.

Körningen är dokumentgränsad: EOT-delarna behandlas var för sig och skrivs
tillbaka i samma ordning, så INDEX-raderna förblir positionsvis giltiga
(sha256 ändras dock — därför skrivs INDEX om).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

EOT = chr(60) + "|endoftext|" + chr(62)
ERB = [
    (re.compile(r"&nbsp;"), " "),
    (re.compile(r"&amp;"), "&"),
    (re.compile(r"&quot;"), '"'),
    (re.compile(r"&#39;|&apos;"), "'"),
    (re.compile(r"&lt;"), "<"),
    (re.compile(r"&gt;"), ">"),
    (re.compile(r"[ \t]{2,}"), " "),
]
# wikitextrester som skräpgrinden fångar men som inte är skräp
WIKI = [(re.compile(r"\[\[([^\]|]*)\|([^\]]*)\]\]"), r"\2"),
        (re.compile(r"\[\[([^\]]*)\]\]"), r"\1"),
        (re.compile(r"\[https?://[^\]]*\]"), " "),
        # kvarvarande HTML-block efter `rensa_wiki()`: behåll innehållet, släpp taggen
        (re.compile(r"<\s*/?\s*(div|span|p|small|big|center|sup|sub|u|s|b|i)\b[^>]*>", re.I), " "),
        (re.compile(r"<\s*(script|style)\b.*?<\s*/\s*\1\s*>", re.I | re.S), " "),
        # trasiga wikilänkar: ensam `[[`, `]]`, `{{`, `}}`
        (re.compile(r"\[\[|\]\]|\{\{|\}\}"), " "),
        # kommentar/referensrester
        (re.compile(r"<[^>]{1,40}>"), " ")]


def städa(t):
    for rx, repl in ERB:
        t = rx.sub(repl, t)
    for rx, repl in WIKI:
        t = rx.sub(repl, t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    filer = sorted(glob.glob(os.path.join(a.dir, "shard-*.txt")))
    dok, ändrade, bort = [], 0, 0
    for p in filer:
        txt = open(p, encoding="utf-8", errors="ignore").read()
        for bit in txt.split(EOT):
            if not bit.strip():
                continue
            ny = städa(bit)
            if ny != bit.strip():
                ändrade += 1
            if len(ny) < 400:
                bort += 1
                continue
            dok.append(ny)

    tecken = sum(len(d) for d in dok)
    print("dokument: %d | tecken: %.2f M | ändrade: %d | bort <400: %d"
          % (len(dok), tecken / 1e6, ändrade, bort))

    if not a.apply:
        print("(dry-run)")
        return 0

    # packa om dokumentgränsat
    SHARD, MIN_SHARD = 30_000, 8_192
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

    for f in os.listdir(a.dir):
        if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
            os.remove(os.path.join(a.dir, f))
    for n, s in enumerate(shards):
        open(os.path.join(a.dir, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)
    with open(os.path.join(a.dir, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for d in dok:
            h = hashlib.sha256(d.encode()).hexdigest()
            fh.write(json.dumps({"sha256": h, "typ": "svwiki-full", "band": "4-6",
                                 "moment": "bas-kärna", "register": "prosa", "id": h[:16],
                                 "situation": ""}, ensure_ascii=False) + "\n")
    json.dump({"lane": os.path.basename(a.dir.rstrip("/")), "typ": "svwiki-full",
               "dokument": {"lane": len(dok)}, "rader": {"lane": len(dok)},
               "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
              open(os.path.join(a.dir, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("skrev om: %d dok, %d shards, min %d B"
          % (len(dok), len(shards), min(len(s.encode()) for s in shards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
