#!/usr/bin/env python3
"""synka_rapport_heldout.py — räkna om en lanes heldout-siffror ur disken.

`intagsgrind --apply` skriver LANE-RAPPORT med det *nya* cl_val-antaget, men när
cl_val sedan återställs ur backup stämmer inte rapportens `heldout` längre.
Detta skript mäter cl_val på disk och skriver tillbaka rätt siffror.

Kör som lane-ägaren:
    sudo -u saga python3 tools/synka_rapport_heldout.py --lane staging/en-stories-r4 --apply
"""
import argparse
import glob
import hashlib
import json
import os
import sys

EOT = chr(60) + "|endoftext|" + chr(62)


def mät(kat):
    filer = sorted(glob.glob(os.path.join(kat, "*.txt")))
    dok = byte = 0
    h = hashlib.sha256()
    for p in filer:
        raw = open(p, "rb").read()
        h.update(raw)
        byte += len(raw)
        dok += len([b for b in raw.decode("utf-8", "ignore").split(EOT) if b.strip()])
    return {"dok": dok, "byte": byte, "filer": len(filer), "packhash": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    p = os.path.join(a.lane, "LANE-RAPPORT.json")
    r = json.load(open(p, encoding="utf-8"))
    c = mät(os.path.join(a.lane, "cl_val"))
    print("cl_val på disk: %d dok i %d filer, %d byte" % (c["dok"], c["filer"], c["byte"]))
    print("rapporten sa:   %s dok, %s shards/filer" % (
        r["dokument"].get("heldout"), r["shards"].get("heldout")))
    if not a.apply:
        print("(dry-run)")
        return 0
    r["dokument"]["heldout"] = c["dok"]
    r["rader"]["heldout"] = c["dok"]
    r["byte"]["heldout"] = c["byte"]
    r["shards"]["heldout"] = c["filer"]
    r["packhash"]["heldout"] = c["packhash"]
    json.dump(r, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("rapport uppdaterad")
    return 0


if __name__ == "__main__":
    sys.exit(main())
