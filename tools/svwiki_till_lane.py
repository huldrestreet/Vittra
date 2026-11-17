#!/usr/bin/env python3
"""svwiki_till_lane.py — pilot-shards (\\n\\n-separerade) -> husets EOT-format.

`svwiki_web.py` skriver varje shard som "\\n\\n".join(artiklar) UTAN EOT.
Det fungerar för mätning men inte för intagsgrinden, som kräver EOT-separerade
dokument (EOT = dok-grinden).

Säkert att splitta på "\\n\\n" eftersom `rensa_wiki()` kollapsar `\\n{2,}` till `\\n`
inuti varje artikel — dubbel radbrytning kan därför bara vara avgränsaren.

Lägen: --apply · --ut <katalog> · --in <katalog>
"""
import argparse
import glob
import hashlib
import json
import os
import sys

EOT = chr(60) + "|endoftext|" + chr(62)
SHARD = 30_000
MIN_SHARD = 8_192
MIN_DOK = 400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="/opt/mini-agi/runda4_work/staging/_pilot/svwiki-web")
    ap.add_argument("--ut", dest="utdir", default="/opt/mini-agi/runda4_work/staging/_pilot/svwiki-web-eot")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    dok, sedda = [], set()
    kort = 0
    for p in sorted(glob.glob(os.path.join(a.indir, "shard-*.txt"))):
        txt = open(p, encoding="utf-8", errors="ignore").read()
        for bit in txt.split("\n\n"):
            bit = bit.strip()
            if not bit:
                continue
            if len(bit) < MIN_DOK:
                kort += 1
                continue
            h = hashlib.sha256(bit.encode()).hexdigest()
            if h in sedda:
                continue
            sedda.add(h)
            dok.append((h, bit))

    tecken = sum(len(d) for _, d in dok)
    print("dokument: %d | tecken: %.2f M | för korta: %d" % (len(dok), tecken / 1e6, kort))

    buf, shards, idx = [], [], []
    for h, d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > SHARD:
            shards.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
        idx.append(h)
    if buf:
        shards.append(EOT.join(buf) + EOT)

    i = len(shards) - 1
    while i > 0:
        if len(shards[i].encode()) < MIN_SHARD:
            shards[i - 1] += shards[i]
            shards.pop(i)
            idx.pop(i)
        i -= 1
    if len(shards) > 1 and len(shards[0].encode()) < MIN_SHARD:
        shards[1] = shards[0] + shards[1]
        shards.pop(0)

    print("shards: %d | min_byte: %d" % (len(shards), min(len(s.encode()) for s in shards)))

    if not a.apply:
        print("(dry-run)")
        return 0

    os.makedirs(a.utdir, exist_ok=True)
    for f in os.listdir(a.utdir):
        if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
            os.remove(os.path.join(a.utdir, f))

    for n, s in enumerate(shards):
        open(os.path.join(a.utdir, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)

    # INDEX: en rad per dokument, positionsvis mot dok-listan
    with open(os.path.join(a.utdir, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for h, d in dok:
            fh.write(json.dumps({"sha256": h, "typ": "svwiki-full", "band": "4-6",
                                 "moment": "bas-kärna", "register": "prosa", "id": h[:16],
                                 "situation": ""}, ensure_ascii=False) + "\n")

    json.dump({"lane": os.path.basename(a.utdir.rstrip("/")), "typ": "svwiki-full",
               "dokument": {"lane": len(dok)}, "rader": {"lane": len(dok)},
               "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
              open(os.path.join(a.utdir, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("skrev %s" % a.utdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
