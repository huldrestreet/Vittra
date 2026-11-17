#!/usr/bin/env python3
"""sla_ihop_paket.py — slår ihop flera _pilot-paket till en katalog för ett intag.

Alla källor skriver EOT-avgränsade dokument, så sammanslagningen är en
konkatenering av shard-innehållet + en hopfogad INDEX. Det gör att en-chatt kan
fyllas i ETT intag i stället för tre (varje intag läser och skriver om hela
lanen, vilket är dyrt på en lane med 9 000 shards).

Kör: python3 sla_ihop_paket.py --ut <dir> --kalla <dir> [--kalla <dir> ...]
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

EOT = chr(60) + "|endoftext|" + chr(62)
MAKS, MIN = 30_000, 8_192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ut", required=True)
    ap.add_argument("--kalla", action="append", required=True)
    a = ap.parse_args()

    dok, rader, källor = [], [], []
    for k in a.kalla:
        sf = sorted(glob.glob(os.path.join(k, "shard-*.txt")))
        hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
        d = [b.strip() for b in hel.split(EOT) if b.strip()]
        idx = {}
        p = os.path.join(k, "INDEX.jsonl")
        if os.path.exists(p):
            for rad in open(p, encoding="utf-8"):
                if rad.strip():
                    r = json.loads(rad)
                    idx[r["sha256"]] = r
        n_med = 0
        for x in d:
            h = hashlib.sha256(x.encode()).hexdigest()
            # dokumentet kan ha strippats av läsvägen — slå upp på båda
            r = idx.get(h)
            if r is None:
                r = {"sha256": h, "typ": os.path.basename(k.rstrip("/")), "band": "4-6",
                     "moment": "bas-kärna", "register": "chatt", "id": h[:16], "situation": ""}
            else:
                n_med += 1
            rader.append(dict(r, sha256=h, id=h[:16]))
        dok.extend(d)
        källor.append({"katalog": k, "dok": len(d), "index": len(idx), "index_med": n_med})
        print("%-45s %6d dok (%d med indexpost)" % (k, len(d), n_med))

    # dedupa på normaliserat mått (verifierarens dubblettgrind)
    sedda, unika, dup = set(), [], 0
    for x, r in zip(dok, rader):
        hn = hashlib.sha256(" ".join(x.lower().split()).encode()).hexdigest()
        if hn in sedda:
            dup += 1
            continue
        sedda.add(hn)
        unika.append((x, r))
    print("totalt %d dok, %d dubbletter bort, %d kvar" % (len(dok), dup, len(unika)))

    os.makedirs(a.ut, exist_ok=True)
    for f in os.listdir(a.ut):
        if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
            os.remove(os.path.join(a.ut, f))

    shards, buf = [], []
    for x, _ in unika:
        if buf and sum(len(y) + len(EOT) for y in buf) + len(x) + len(EOT) > MAKS:
            shards.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(x)
    if buf:
        shards.append(EOT.join(buf) + EOT)
    i = len(shards) - 1
    while i > 0:
        if len(shards[i]) < MIN:
            shards[i - 1] += shards[i]
            shards.pop(i)
        i -= 1
    if len(shards) > 1 and len(shards[0]) < MIN:
        shards[1] = shards[0] + shards[1]
        shards.pop(0)

    for n, s in enumerate(shards):
        open(os.path.join(a.ut, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)
    with open(os.path.join(a.ut, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for _, r in unika:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"lane": os.path.basename(a.ut.rstrip("/")), "källor": källor,
               "dokument": {"lane": len(unika)}, "rader": {"lane": len(unika)},
               "tecken": {"lane": sum(len(x) for x, _ in unika)},
               "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
              open(os.path.join(a.ut, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("packat: %d dok, %d shards, min %d B, %.2f M tecken"
          % (len(unika), len(shards), min(len(s.encode()) for s in shards),
             sum(len(x) for x, _ in unika) / 1e6))


if __name__ == "__main__":
    main()
