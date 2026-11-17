#!/usr/bin/env python3
"""Städar sv-so-r4 efter Wikimini-intaget: läckage mot cl_val, tomma dok,
decimalpunkter och interna dubbletter — i EN säker operation med backup.

Ordning: backup → filtrera/rätta → packa om dokumentgränsat → INDEX från disk
(metadata positionsvis, så moment/typ bevaras) → LANE-RAPPORT mot disk.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

EOT = chr(60) + "|endoftext|" + chr(62)
LANE = "staging/sv-so-r4"
MAKS, MIN = 30000, 8192
MIN_LEN = 400


def packa(dok):
    shardar, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > MAKS:
            shardar.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shardar.append(EOT.join(buf) + EOT)
    i = len(shardar) - 1
    while i > 0:
        if len(shardar[i]) < MIN:
            shardar[i - 1] += shardar[i]
            shardar.pop(i)
        i -= 1
    if len(shardar) > 1 and len(shardar[0]) < MIN:
        shardar[1] = shardar[0] + shardar[1]
        shardar.pop(0)
    return shardar


def läs(katalog):
    sf = sorted(glob.glob(os.path.join(katalog, "shard-*.txt")))
    hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
    return sf, [b.strip() for b in hel.split(EOT) if b.strip()]


def main():
    apply = "--apply" in sys.argv
    sf, dok = läs(LANE)
    _, val = läs(os.path.join(LANE, "cl_val"))
    val_hash = {hashlib.sha256(d.encode()).hexdigest() for d in val}

    behåll, stat = [], {"läckage": 0, "tomma": 0, "dubbletter": 0, "decimal": 0}
    sedda = set()
    sedda_norm = set()
    for d in dok:
        if hashlib.sha256(d.encode()).hexdigest() in val_hash:
            stat["läckage"] += 1
            continue
        if len(d) < MIN_LEN:
            stat["tomma"] += 1
            continue
        ny = re.sub(r"(?<=\d)\.(?=\d)", ",", d)
        if ny != d:
            stat["decimal"] += 1
            d = ny
        h = hashlib.sha256(d.encode()).hexdigest()
        # verifierarens dubblettmått är NORMALISERAT (lowercase + kollapsade
        # mellanrum), inte exakt hash — dedupa på samma mått eller lanen fälls
        hn = hashlib.sha256(re.sub(r"\s+", " ", d.strip().lower()).encode()).hexdigest()
        if h in sedda or hn in sedda_norm:
            stat["dubbletter"] += 1
            continue
        sedda.add(h)
        sedda_norm.add(hn)
        behåll.append(d)

    print("innan %d dok -> kvar %d" % (len(dok), len(behåll)))
    for k, v in stat.items():
        print("  %-12s %d" % (k, v))
    if not apply:
        print("(dry-run; kör med --apply)")
        return 0

    förälder = os.path.dirname(LANE)
    bak = os.path.join(förälder, "_backup_pre_stad_%s" % time.strftime("%Y%m%d_%H%M%S"), "sv-so-r4")
    os.makedirs(bak, exist_ok=True)
    länk = kopia = 0
    for rot, _, filer in os.walk(LANE):
        m = os.path.join(bak, os.path.relpath(rot, LANE))
        os.makedirs(m, exist_ok=True)
        for f in filer:
            src, dst = os.path.join(rot, f), os.path.join(m, f)
            try:
                os.link(src, dst)
                länk += 1
            except OSError:
                shutil.copy2(src, dst)
                kopia += 1
    print("backup: %s (hardlinks %d, kopior %d)" % (bak, länk, kopia))

    # gamla INDEX-rader i dokumentordning (positionsvis metadata)
    gamla = [json.loads(l) for l in open(os.path.join(LANE, "INDEX.jsonl"), encoding="utf-8") if l.strip()]
    texter = packa(behåll)
    tmp = os.path.join(LANE, "._ny_%d" % int(time.time()))
    os.makedirs(tmp, exist_ok=True)
    for n, t in enumerate(texter):
        open(os.path.join(tmp, "shard-%05d.txt" % n), "w", encoding="utf-8").write(t)
    for p in sf:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    for n in range(len(texter)):
        nm = "shard-%05d.txt" % n
        os.replace(os.path.join(tmp, nm), os.path.join(LANE, nm))
    shutil.rmtree(tmp, ignore_errors=True)
    giltiga = {os.path.join(LANE, "shard-%05d.txt" % n) for n in range(len(texter))}
    for p in sorted(glob.glob(os.path.join(LANE, "shard-*.txt"))):
        if p not in giltiga:
            os.remove(p)

    # INDEX från disk: metadata från gamla rader, indexerad på gammal hash där den finns
    gammal_map = {r["sha256"]: r for r in gamla}
    # och en positionskarta som reserv (decimalrättningen byter hash)
    pos_map = {hashlib.sha256(d.encode()).hexdigest(): i for i, d in enumerate(dok)}
    with open(os.path.join(LANE, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for d in behåll:
            h = hashlib.sha256(d.encode()).hexdigest()
            rad = gammal_map.get(h)
            if rad is None:
                # dokumentet ändrades av decimalrättningen: hitta gamla raden via
                # den ostrippade originaltexten i samma position
                for gd in dok:
                    if re.sub(r"(?<=\d)\.(?=\d)", ",", gd) == d and hashlib.sha256(gd.encode()).hexdigest() in gammal_map:
                        rad = gammal_map[hashlib.sha256(gd.encode()).hexdigest()]
                        break
            if rad is None:
                rad = {"typ": "wikimini", "band": "4-6", "moment": "samhallskunskap",
                       "register": "prosa", "situation": ""}
            rad = dict(rad)
            rad["sha256"] = h
            rad["id"] = h[:16]
            fh.write(json.dumps(rad, ensure_ascii=False) + "\n")

    rp = os.path.join(LANE, "LANE-RAPPORT.json")
    rap = json.load(open(rp))
    sf2 = sorted(glob.glob(os.path.join(LANE, "shard-*.txt")))
    sh = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sf2]
    h2 = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf2)
    d2 = [b.strip() for b in h2.split(EOT) if b.strip()]
    rap["dokument"]["lane"] = len(d2)
    rap["rader"]["lane"] = len(d2)
    rap["tecken"]["lane"] = sum(len(x) for x in d2)
    rap["byte"]["lane"] = sum(os.path.getsize(p) for p in sf2)
    rap["shards"]["lane"] = len(sf2)
    rap["packhash"]["lane"] = hashlib.sha256("".join(sh).encode()).hexdigest()
    rap["tvattad"] = rap.get("tvattad", "") + "+stad-20261117"
    json.dump(rap, open(rp, "w"), indent=2, ensure_ascii=False)
    print("efter: %d dok, %d shards, min %d B" % (
        len(d2), len(sf2), min(os.path.getsize(p) for p in sf2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
