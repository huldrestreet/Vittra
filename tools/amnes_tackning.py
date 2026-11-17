#!/usr/bin/env python3
"""
amnes_tackning.py — mäter hur väl en lane täcker läroplanens innehåll.

Grundat i riktiga läroplaner, inte i gissningar:
  sv  Skolverket Lgr22, centralt innehåll årskurs 4-6
  en  Department for Education, National Curriculum key stage 2 (OGL v3.0)

METOD (och dess ärliga begränsning)
  Varje läroplanspunkt ger innehållsord (>= 4 tecken, stoppord borttagna).
  Ett nyckelord räknas som TÄCKT om det förekommer i minst `--min-dok` dokument
  i lanen. Täckning = täckta nyckelord / alla nyckelord, per ämnesområde.

  Det här är en ORDFÖVERLAPP-PROXY, inte en förståelsemätning: en text kan
  nämna "fotosyntes" utan att förklara den. Måttet svarar på frågan "finns
  materialet alls?" — inte "är det bra?". Det står i varje utskrift.

Användning
  python3 amnes_tackning.py --lane /path/till/lane --amne no.bio
  python3 amnes_tackning.py --lane ... --amne so.samhallskunskap
  python3 amnes_tackning.py --lista            # visa alla ämnesnycklar
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import unicodedata

EOT = chr(60) + "|endoftext|" + chr(62)
HAR = os.path.dirname(os.path.abspath(__file__))

SV_STOPP = set("""
och att det som en ett den har de inte om han men var jag sig från vi så kan man
när år under också efter eller nu sin där vid mot ska skulle kommer hade alla
andra mycket mer många hur vad vem vilken detta dessa denna här då bara även
sedan igen redan ut upp ned in över genom mellan hos utan inom bland för bli
blir blev varit vara har hade kan kunde vill ville måste får fick gör gjorde gå
går gick kom kommer tar tog ser såg säger sa vet visste tror trodde tycker
tänker menar med till på av för som samt olika några någon något exempel
samt hur deras dessa detta sina sitt sin vissa viss enligt utifrån kring
""".split())

EN_STOPP = set("""
the a an and or but if then than that this these those there here from into
onto over with about after again against all also any because before between
both each few more most other some such only own same very just what which who
whom whose when where why how they them their use used using make makes made
pupils should taught including range different types type key study studies
area areas local world example examples non-statutory content subject
programme study pupils' understanding develop knowledge skills
""".split())


def normalisera(s: str) -> str:
    # Skolverkets texter innehåller mjuka bindestreck (U+00AD) mitt i ord:
    # "Bio\xadlogisk". De måste bort innan ordmatchning, annars blir varje
    # sådant ord omatchbart.
    s = s.replace("\u00ad", "").replace("\u200b", "")
    return unicodedata.normalize("NFC", s.lower())


def nyckelord(text: str, sprak: str) -> set[str]:
    stopp = SV_STOPP if sprak == "sv" else EN_STOPP
    ord_ = re.findall(r"[a-zA-ZåäöÅÄÖéèü]{4,}", normalisera(text))
    return {w for w in ord_ if w not in stopp}


def las_lane(path: str, max_dok: int = 0) -> list[str]:
    out, buf = [], ""
    for f in sorted(glob.glob(os.path.join(path, "shard-*.txt"))):
        buf += open(f, encoding="utf-8", errors="replace").read()
        delar = buf.split(EOT)
        out.extend(x.strip() for x in delar[:-1] if x.strip())
        buf = delar[-1]
        if max_dok and len(out) >= max_dok:
            break
    if buf.strip():
        out.append(buf.strip())
    return out[:max_dok] if max_dok else out


def las_laroplan() -> dict:
    """Läser läroplansdata som ligger i tools/laroplan/ (fristående i repot)."""
    def ladda(namn):
        p = os.path.join(HAR, "laroplan", namn)
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

    sv = ladda("lgr22_ak46.json")
    en_sci = ladda("en_ks2_science.json")
    en_hg = ladda("en_ks2_hist_geo.json")
    en_maths = ladda("en_ks2_maths.json")
    en_comp = ladda("en_ks2_computing.json")

    matris = {}
    for amne, text in sv.items():
        omraden, cur = {}, None
        for rad in text.split("\n"):
            r = rad.strip()
            if r.startswith("## "):
                cur = r[3:].strip()
                omraden.setdefault(cur, [])
            elif r.startswith("- ") and cur:
                omraden[cur].append(r[2:].strip())
        if not omraden:
            continue
        nyckel = _sv_nyckel(amne)
        post = matris.setdefault(nyckel, {}).setdefault(
            "sv", {"kalla": [], "omraden": {}})
        post["kalla"].append(f"Lgr22 {amne}")
        # prefixa området med ämnet så Biologi/Fysik/Kemi inte kolliderar
        for o, punkter in omraden.items():
            post["omraden"][f"{amne}: {o}"] = punkter
    for k in matris:
        if "sv" in matris[k]:
            matris[k]["sv"]["kalla"] = " + ".join(matris[k]["sv"]["kalla"]) + " åk 4-6"

    matris.setdefault("no", {})["en"] = {"kalla": "NC England KS2 Science",
                                          "omraden": en_sci}
    matris.setdefault("so", {})["en"] = {
        "kalla": "NC England KS2 History + Geography",
        "omraden": {"History": en_hg.get("History", []),
                    "Geography": en_hg.get("Geography", [])}}
    # Matematik och datorkunskap finns bara i den engelska sidan så länge:
    # Lgr22 saknar ett eget kodämne (programmering ligger under Teknik), och
    # matte är en egen lane. Utan dessa två gick det inte att mäta täckningen i
    # en-matte-r4/en-kod-r4 alls — måtten svarade "ingen läroplansdata".
    matris.setdefault("matte", {})["en"] = {
        "kalla": "NC England KS2 Mathematics (years 3-6)",
        "omraden": en_maths}
    matris.setdefault("kod", {})["en"] = {
        "kalla": "NC England KS2 Computing",
        "omraden": en_comp}
    return matris


def _sv_nyckel(amne: str) -> str:
    a = amne.lower()
    if a in ("biologi", "fysik", "kemi", "teknik"):
        return "no" if a != "teknik" else "teknik"
    if a in ("samhällskunskap", "historia", "geografi", "religionskunskap"):
        return "so"
    if a == "matematik":
        return "matte"
    if a in ("svenska", "engelska"):
        return "sprak"
    return a


def jamfor(lane_texter: list[str], omrade_texter: list[str], sprak: str,
           min_dok: int) -> dict:
    """Rapporterar TVÅ saker, och den andra är den användbara:

    1. `andel` — ordöverläpp. SVAG: svänger 95 -> 24 % beroende på tröskel,
       eftersom vanliga ord som "vatten" och "energi" finns i all text.
       Redovisas för transparens, används inte för beslut.
    2. `dok_med_omrade` — antal dokument som innehåller minst `troskel_omrade`
       av områdets nyckelord. Det svarar på frågan påfyllnaden faktiskt ställer:
       "finns det tillräckligt många dokument om det här momentet?"
    """
    kandidat = set()
    for t in omrade_texter:
        kandidat |= nyckelord(t, sprak)
    if not kandidat:
        return {"nyckelord": 0, "tackta": 0, "andel": 0.0, "saknas": [],
                "dok_med_omrade": 0, "troskel_omrade": 0}

    traffar = {k: 0 for k in kandidat}
    dok_med_omrade = 0
    troskel_omrade = max(3, min(10, len(kandidat) // 8))
    ORD = re.compile(r"[a-zA-ZåäöÅÄÖéèü]{4,}")
    for d in lane_texter:
        # mängdmedlemskap i stället för delsträngssökning per nyckelord:
        # O(ord i dokumentet) i stället för O(nyckelord × textlängd)
        ord_i_dok = set(ORD.findall(normalisera(d)))
        gemensamma = kandidat & ord_i_dok
        for k in gemensamma:
            traffar[k] += 1
        if len(gemensamma) >= troskel_omrade:
            dok_med_omrade += 1

    tackta = [k for k, v in traffar.items() if v >= min_dok]
    saknas = sorted((k for k in kandidat if traffar[k] < min_dok),
                    key=lambda k: -len(k))[:25]
    return {"nyckelord": len(kandidat), "tackta": len(tackta),
            "andel": len(tackta) / len(kandidat), "saknas": saknas,
            "dok_med_omrade": dok_med_omrade, "troskel_omrade": troskel_omrade}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane")
    ap.add_argument("--amne", help="no | so | matte | kod | sprak | teknik")
    ap.add_argument("--min-dok", type=int, default=3)
    ap.add_argument("--max-dok", type=int, default=0)
    ap.add_argument("--lista", action="store_true")
    a = ap.parse_args()

    matris = las_laroplan()
    if a.lista or not a.lane:
        for k, v in sorted(matris.items()):
            print(f"\n{k}:")
            for sprak, d in v.items():
                n = sum(len(x) for x in d["omraden"].values())
                print(f"  {sprak}: {d['kalla']} — {len(d['omraden'])} områden, {n} punkter")
                for o in d["omraden"]:
                    print(f"      {o}")
        return 0

    sprak = "en" if os.path.basename(a.lane.rstrip("/")).startswith("en-") else "sv"
    texter = las_lane(a.lane, a.max_dok)
    print(f"Lane: {a.lane}  ({len(texter):,} dokument)  språk {sprak}")
    print("PROXY: ordöverläpp mot läroplanens innehållsord — mäter om materialet FINNS,")
    print("       inte om det förklarar. Ett nyckelord kräver minst %d dokument." % a.min_dok)

    d = matris.get(a.amne, {}).get(sprak)
    if not d:
        print(f"Ingen läroplansdata för {a.amne}/{sprak}. Kör --lista.")
        return 2

    print(f"\nLäroplan: {d['källa'] if 'källa' in d else d['kalla']}")
    print("-" * 92)
    print("%-40s %8s %16s %10s" % ("område", "nyckelord", "dok om området", "ordöverläpp"))
    print("-" * 92)
    tot_n = tot_t = 0
    for omrade, punkter in d["omraden"].items():
        r = jamfor(texter, punkter, sprak, a.min_dok)
        tot_n += r["nyckelord"]; tot_t += r["tackta"]
        print("%-40s %8d %16d %9.1f%%" % (omrade[:40], r["nyckelord"],
                                          r["dok_med_omrade"], 100 * r["andel"]))
        if r["saknas"]:
            print("      ord som saknas: " + ", ".join(r["saknas"][:10]))
    print("-" * 92)
    if tot_n:
        print("%-40s %8d %16s %9.1f%%" % ("TOTALT", tot_n, "—", 100 * tot_t / tot_n))
    print("\n'dok om området' = dokument med minst N av områdets nyckelord (N skalar med"
          "\nområdets storlek). Det är måttet påfyllnaden styrs av.")
    print("'ordöverläpp' = andel nyckelord som finns i >= %d dokument. SVAGT MÅTT:" % a.min_dok)
    print("svänger 95 -> 24 %% beroende på tröskel. Beslut fattas aldrig på det.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
