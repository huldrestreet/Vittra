#!/usr/bin/env python3
"""ompack_eot.py — lagar lanes vars shards saknar EOT-separatorer.

Diagnosen den svarar på (2026-11-17):
  verifieraren: "lane: EOT 7921 ≠ dok 7923"
  orsak: N shards är fyllda till ~32 KB men innehåller NOLL EOT. De skrevs av en
  äldre packare som skar mitt i byte-strömmen. `läs_sida()` konkatenerar allt och
  splittar på EOT, så en EOT-fri shard smälter samman med grannens sista dokument:
  dokumentgränser försvinner (texten finns kvar, men två dokument blir ett).

Vad skriptet gör:
  1. `cp -al` hardlink-backup av lanen (och cl_val) FÖRE allt som skriver.
  2. Läser hela strömmen, splittar på EOT, strippar — de EOT-fria bitarna blir
     delar av sina grannar (samma tolkning som verifieraren gör).
  3. Packar om med EOT efter VARJE dokument och MIN_SHARD = 8192 B.
  4. Skriver om INDEX: behåller rader vars sha256 finns kvar, lägger till nya
     rader för de dokument som slagits samman (markerade `situation: ompackad`).
  5. Räknar om LANE-RAPPORT mot disk.

Lägen: --dry-run (default, skriver inget) | --apply

Kör: python3 ompack_eot.py --lane staging/en-stories-r4 [--apply]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import time

EOT = chr(60) + "|endoftext|" + chr(62)
MAKS_SHARD = 30000
MIN_SHARD = 8192


def läs_sidor(katalog: str) -> tuple[list[str], list[str], list[dict]]:
    sf = sorted(glob.glob(os.path.join(katalog, "shard-*.txt")))
    hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
    dok = [b.strip() for b in hel.split(EOT) if b.strip()]
    idx_path = os.path.join(katalog, "INDEX.jsonl")
    rader = [json.loads(l) for l in open(idx_path, encoding="utf-8") if l.strip()] if os.path.exists(idx_path) else []
    return sf, dok, rader


def packa(dok: list[str]) -> list[str]:
    shardar, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > MAKS_SHARD:
            shardar.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shardar.append(EOT.join(buf) + EOT)
    i = len(shardar) - 1
    while i > 0:
        if len(shardar[i]) < MIN_SHARD:
            shardar[i - 1] += shardar[i]
            shardar.pop(i)
        i -= 1
    if len(shardar) > 1 and len(shardar[0]) < MIN_SHARD:
        shardar[1] = shardar[0] + shardar[1]
        shardar.pop(0)
    return shardar


def säkerhetskopiera(katalog: str, backup: str) -> str:
    """Kopierar hela sidan. Hardlink först, riktig kopia som fallback.

    `os.link` nekar med "Operation not permitted" när källfilen ägs av en annan
    användare och `fs.protected_hardlinks=1` (kärnans default). Shardarna i en lane
    kan vara blandade — några skrevs av ett syskon — så en ren `copy_function=os.link`
    fäller hela backupen på de filerna och då avbryts allt innan något skrivs.
    """
    os.makedirs(os.path.dirname(backup), exist_ok=True)
    if os.path.exists(backup):
        return backup
    os.makedirs(backup, exist_ok=True)
    länkade = kopierade = 0
    for rot, _, filer in os.walk(katalog):
        mål_rot = os.path.join(backup, os.path.relpath(rot, katalog))
        os.makedirs(mål_rot, exist_ok=True)
        for f in filer:
            src = os.path.join(rot, f)
            dst = os.path.join(mål_rot, f)
            try:
                os.link(src, dst)
                länkade += 1
            except OSError:
                shutil.copy2(src, dst)
                kopierade += 1
    return f"{backup} (hardlinks {länkade}, kopior {kopierade})"


def bearbeta(katalog: str, apply: bool, rapport: dict, backup_dir: str = "") -> None:
    sf, dok, rader = läs_sidor(katalog)
    if not sf:
        return
    eot_innan = sum(open(p, encoding="utf-8", errors="ignore").read().count(EOT) for p in sf)
    min_innan = min(os.path.getsize(p) for p in sf)
    texter = packa(dok)
    har = {hashlib.sha256(d.encode()).hexdigest() for d in dok}
    behållna = [r for r in rader if r.get("sha256") in har]
    gamla_hash = {r.get("sha256") for r in rader}
    nya = [d for d in dok if hashlib.sha256(d.encode()).hexdigest() not in gamla_hash]

    info = {
        "katalog": katalog,
        "shards_innan": len(sf), "shards_efter": len(texter),
        "EOT_innan": eot_innan, "dok": len(dok),
        "min_byte_innan": min_innan,
        "min_byte_efter": min(len(t.encode()) for t in texter),
        "rader_innan": len(rader), "rader_behallna": len(behållna), "rader_nya": len(nya),
    }
    rapport[katalog] = info
    if not apply:
        return

    # backup (hardlinks där det går, annars kopior) — i egen katalog om --backup-dir
    förälder = backup_dir.rstrip("/") if backup_dir else os.path.dirname(katalog.rstrip("/"))
    backup = os.path.join(förälder, f"_backup_pre_ompack_{time.strftime('%Y%m%d_%H%M%S')}",
                          os.path.basename(katalog.rstrip("/")))
    info["backup"] = säkerhetskopiera(katalog, backup)

    # skriv i temp, radera exakt lista, flytta in
    tmp = os.path.join(katalog, f"._ny_{os.getpid()}_{int(time.time())}")
    os.makedirs(tmp, exist_ok=True)
    for n, t in enumerate(texter):
        open(os.path.join(tmp, f"shard-{n:05d}.txt"), "w", encoding="utf-8").write(t)
    radera = list(sf)
    for p in radera:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    for n in range(len(texter)):
        nm = f"shard-{n:05d}.txt"
        os.replace(os.path.join(tmp, nm), os.path.join(katalog, nm))
    shutil.rmtree(tmp, ignore_errors=True)
    giltiga = {os.path.join(katalog, f"shard-{n:05d}.txt") for n in range(len(texter))}
    for p in sorted(glob.glob(os.path.join(katalog, "shard-*.txt"))):
        if p not in giltiga:
            os.remove(p)

    # INDEX: behåll + nya rader för sammanslagna dokument
    with open(os.path.join(katalog, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for r in behållna:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        mall = behållna[0] if behållna else {"typ": "okand", "band": "4-6", "moment": "bas-kärna"}
        for d in nya:
            h = hashlib.sha256(d.encode()).hexdigest()
            fh.write(json.dumps({"sha256": h, "typ": mall.get("typ", "okand"),
                                 "band": mall.get("band", "4-6"),
                                 "moment": mall.get("moment", "bas-kärna"),
                                 "register": mall.get("register", "prosa"),
                                 "id": h[:16], "situation": "ompackad"}, ensure_ascii=False) + "\n")

    # LANE-RAPPORT mot disk
    rp = os.path.join(katalog, "LANE-RAPPORT.json")
    if os.path.exists(rp):
        rap = json.load(open(rp))
        sf2 = sorted(glob.glob(os.path.join(katalog, "shard-*.txt")))
        sh = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sf2]
        hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf2)
        d2 = [b.strip() for b in hel.split(EOT) if b.strip()]
        nyckel = "heldout" if katalog.rstrip("/").endswith("cl_val") else "lane"
        rap.setdefault("dokument", {})[nyckel] = len(d2)
        rap.setdefault("rader", {})[nyckel] = len(d2)
        rap.setdefault("tecken", {})[nyckel] = sum(len(x) for x in d2)
        rap.setdefault("byte", {})[nyckel] = sum(os.path.getsize(p) for p in sf2)
        rap.setdefault("shards", {})[nyckel] = len(sf2)
        if nyckel == "lane":
            rap.setdefault("packhash", {})["lane"] = hashlib.sha256("".join(sh).encode()).hexdigest()
        rap["tvattad"] = rap.get("tvattad", "") + "+eot-ompack-20261117"
        json.dump(rap, open(rp, "w"), indent=2, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--kvitto", default="")
    ap.add_argument("--hoppa-cl-val", action="store_true",
                    help="rör inte cl_val (använd när cl_val ägs av ett syskon och lane-katalogen inte)")
    ap.add_argument("--backup-dir", default="",
                    help="var backupen ska ligga (default: lanens förälder). Sätt till /tmp när "
                         "föräldern inte är skrivbar för den användare som kör ompackningen")
    a = ap.parse_args()
    lane = a.lane.rstrip("/")
    rapport: dict = {"läge": "apply" if a.apply else "dry-run"}
    bearbeta(lane, a.apply, rapport, a.backup_dir)
    if not a.hoppa_cl_val and os.path.isdir(os.path.join(lane, "cl_val")):
        bearbeta(os.path.join(lane, "cl_val"), a.apply, rapport, a.backup_dir)
    print(json.dumps(rapport, indent=1, ensure_ascii=False))
    if a.kvitto:
        json.dump(rapport, open(a.kvitto, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
