#!/usr/bin/env python3
"""reasoning_extrakt.py — Dolci + Codeforces-cots -> husets resonemangsformat.

Viktigt: `en-reasoning-r4` och `en-kod-r4` använder **ren prosa**, inte
<user>/<bot>-omslag (kontrollerat på lanens shards 2026-11-17). Därför skrivs
dokumenten som:

    {fråga/uppgift}

    {svar med  thinking…</think> och kod}

Två källor:
  --kalla dolci   : allenai/Dolci-Think-SFT-Clean-v2 (odc-by), fält messages
  --kalla cf      : open-r1/codeforces-cots (cc-by-4.0), fält messages
  --kalla medical : FreedomIntelligence/medical-o1-reasoning-SFT (apache-2.0),
                    Complex_CoT i ren prosa — omsluts ENBART för att det redan
                    resonerar stegvis (Sagas regel: omslut resonemang, aldrig slutsatser)

Lägen: --cap <M tecken> · --skriv · --ut <katalog>
"""
import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys

import pyarrow.parquet as pq

EOT = chr(60) + "|endoftext|" + chr(62)
SHARD, MIN_SHARD = 30_000, 8_192
MIN_DOK = 400
MASK = re.compile(r"\bas an ai\b|\bi'?m an ai\b|\blanguage model\b", re.I)


def text_av(msgs):
    """messages -> (fråga, svar) med roller."""
    fråga, svar = "", []
    for m in msgs:
        roll = (m.get("role") or m.get("from") or "").lower()
        txt = (m.get("content") or m.get("value") or "").strip()
        if not txt:
            continue
        if roll in ("user", "human", "prompter"):
            if not fråga:
                fråga = txt
        elif roll in ("assistant", "gpt", "bot"):
            svar.append(txt)
    return fråga, "\n\n".join(svar)


def bygg_dok(fråga, svar):
    if not fråga or not svar:
        return None
    d = "%s\n\n%s" % (fråga.strip(), svar.strip())
    if len(d) < MIN_DOK:
        return None
    if MASK.search(d):
        return None
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kalla", required=True, choices=["dolci", "cf"])
    ap.add_argument("--cap", type=float, default=50.0)
    ap.add_argument("--skriv", action="store_true")
    ap.add_argument("--ut", required=True)
    a = ap.parse_args()

    if a.kalla == "dolci":
        filer = sorted(glob.glob("/opt/mini-agi/runda4_work/raw/dolci/*.parquet"))
        typ = "dolci-think"
    else:
        filer = sorted(glob.glob("/opt/mini-agi/runda4_work/raw/codeforces/*.parquet"))
        typ = "codeforces-cots"

    print("%s: %d filer" % (a.kalla, len(filer)), flush=True)
    dok, sedda = [], set()
    utan_think = 0
    cap = a.cap * 1e6
    for f in filer:
        t = pq.read_table(f, columns=["messages"])
        for r in t.to_pylist():
            msgs = r.get("messages") or []
            fråga, svar = text_av(msgs)
            d = bygg_dok(fråga, svar)
            if not d:
                continue
            if "</think>" not in d:
                utan_think += 1
                continue
            h = hashlib.sha256(d.encode()).hexdigest()
            if h in sedda:
                continue
            sedda.add(h)
            dok.append((h, d))
            if sum(len(x) for _, x in dok) >= cap:
                break
        if sum(len(x) for _, x in dok) >= cap:
            break

    tecken = sum(len(d) for _, d in dok)
    print("dokument: %d | tecken: %.2f M" % (len(dok), tecken / 1e6))
    print("utan </think> (bortsorterat): %d" % utan_think)
    if dok:
        print("medianlängd: %d tecken" % statistics.median([len(d) for _, d in dok]))
        print("\nsmakprov:\n---")
        print(dok[0][1][:500].replace("\n", " | "))

    if not a.skriv:
        print("\n(dry-run)")
        return 0

    os.makedirs(a.ut, exist_ok=True)
    for f in os.listdir(a.ut):
        if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
            os.remove(os.path.join(a.ut, f))

    buf, shards = [], []
    for _, d in dok:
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
        open(os.path.join(a.ut, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)
    with open(os.path.join(a.ut, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for h, _ in dok:
            fh.write(json.dumps({"sha256": h, "typ": typ, "band": "4-6",
                                 "moment": "bas-kärna", "register": "prosa", "id": h[:16],
                                 "situation": ""}, ensure_ascii=False) + "\n")
    json.dump({"lane": os.path.basename(a.ut.rstrip("/")), "typ": typ,
               "dokument": {"lane": len(dok)}, "rader": {"lane": len(dok)},
               "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
              open(os.path.join(a.ut, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("packat: %d dok, %d shards, min %d B" % (len(dok), len(shards),
                                                   min(len(s.encode()) for s in shards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
