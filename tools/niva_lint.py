#!/usr/bin/env python3
"""niva_lint.py — nivågrind för R4-lanes enligt husets regel (2026-11-16).

REGELNS ORDNING (Toms beslut 2026-11-16):
  1. Kvalitativt material och material som lär om läroplanens faktiska ämnen har
     FÖRTUR att komma med — oavsett LIX. Nivån får aldrig fälla ett ämnesriktigt dokument.
  2. Nivågrinden vaktar LANENS CENTRUM, inte enskilda dokument: median ska ligga i
     acceptansbandet och den svåraste svansen får inte äta lanen.
  3. Två kategorier: registerlanes (språk/samtal/format) och kunskapslanes (ämnen).

GRINDAR
  FAIL  median utanför acceptansen (sv LIX > 48 / en FK > 12)
  FAIL  hård svans (gymnasium + vuxen) > 25 % SAMT median utanför acceptansen
  WARN  hård svans > 15 %
  WARN  över acceptansen > 25 % (register) / > 65 % (kunskap)
  WARN  i bandet < 40 % (register)

Exit: 0 = OK, 1 = WARN, 2 = FAIL.
Kör: python3 niva_lint.py --lane-dir <staging>/<lane> [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

METER = "/opt/mini-agi/runda4_work/tools/laroplanmät/niva_meter.py"
PY = "python3"
KUNSKAP = ("sv-so", "en-so", "sv-no", "en-no", "sv-wiki", "en-wiki", "sv-web", "en-edu")

def nyckel(lane: str) -> str:
    return re.sub(r"-r[0-9]+$", "", lane)


def mät(lane_dir: str) -> dict:
    lane = os.path.basename(lane_dir.rstrip("/"))
    lang = "en" if lane.startswith("en-") else "sv"   # huset är svensk; allt utan en-prefix mäts som svenska
    out = subprocess.run([PY, METER, "--lane", lane_dir, "--lang", lang],
                         capture_output=True, text=True, timeout=7200).stdout
    def f(pat, default=None):
        m = re.search(pat, out)
        return float(m.group(1).replace(",", ".")) if m else default
    band = {}
    for namn in ("lagstadiet", "mellanstadiet", "hogstadiet", "gymnasium", "vuxen_fack"):
        m = re.search(rf"^{namn}\s+[\d,]+\s+([\d.,]+)%", out, re.M)
        if m:
            band[namn] = float(m.group(1).replace(",", "."))
    return {
        "lane": lane,
        "median": f(r"median\s+LIX/FK\s*=\s*([\d.,]+)"),
        "acceptans": f(r"ACCEPTANS[^:]*:\s*[\d,]+\s*/\s*[\d,]+\s*=\s*([\d.,]+)%"),
        "över": f(r"över acceptansen:\s*[\d,]+\s*\(([\d.,]+)%\)"),
        "band": band,
    }


def bedöm(d: dict) -> tuple[int, list[str]]:
    lane, med = d["lane"], d["median"] or 0.0
    acc = d["acceptans"] or 0.0
    över = d["över"] if d["över"] is not None else max(0.0, 100.0 - acc)
    i_band = d["band"].get("mellanstadiet", 0.0)
    hård = d["band"].get("gymnasium", 0.0) + d["band"].get("vuxen_fack", 0.0)
    lang = "en" if lane.startswith("en-") else "sv"
    gräns = 12.0 if lang == "en" else 48.0
    kunskap = nyckel(lane) in KUNSKAP

    fel, varn = [], []
    if med > gräns:
        fel.append(f"median {med:.1f} utanför acceptansen (>{gräns:.0f}) — lanen saknar mellanstadiecentrum")
    if hård > 25 and med > gräns:
        fel.append(f"hård svans {hård:.1f}% > 25% med median utanför bandet")
    if hård > 15:
        varn.append(f"hård svans {hård:.1f}% > 15%")
    if över > (65.0 if kunskap else 25.0):
        varn.append(f"över acceptansen {över:.1f}% > {65.0 if kunskap else 25.0:.0f}%")
    if not kunskap and i_band < 40:
        varn.append(f"i bandet {i_band:.1f}% < 40%")

    kod = 2 if fel else (1 if varn else 0)
    rader = [f"{lane}: median {med:.1f} · acceptans {acc:.1f}% · över {över:.1f}% · "
             f"i bandet {i_band:.1f}% · hård svans {hård:.1f}% · "
             f"{'kunskapslane' if kunskap else 'registerlane'}"]
    rader += [f"  FEL:  {x}" for x in fel] + [f"  VARN: {x}" for x in varn]
    rader.append("  " + ("FAIL" if kod == 2 else "WARN" if kod == 1 else "OK"))
    return kod, rader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane-dir", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    kod, rader = bedöm(mät(a.lane_dir))
    print("\n".join(rader))
    if a.json:
        print(json.dumps({"lane": rader[0].split(":")[0], "kod": kod}, ensure_ascii=False))
    return kod


if __name__ == "__main__":
    sys.exit(main())
