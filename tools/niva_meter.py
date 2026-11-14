#!/usr/bin/env python3
"""
niva_meter.py — maskinell nivåmätning för Runda 4-lanes.

Svarar på frågan "vilken läroplansnivå har den här texten?" med etablerade
läsbarhetsmått i stället för ett omdöme.

GRUNDMÅTT
  LIX (sv, Björnsson 1968)      = andel ord > 6 tecken (%) + medelmening (ord)
  OVIX (sv, Viberg)             = andel ord >= 7 tecken (%)
  Flesch-Kincaid Grade (en)     = 0.39*(ord/mening) + 11.8*(stavelser/ord) - 15.59
  Flesch Reading Ease (en)      = 206.835 - 1.015*(ord/mening) - 84.6*(stavelser/ord)

KOMPLETTMÅTT (fångar det LIX/FK missar — LIX mäter ordlängd, inte ordkunskap)
  bisats                = andel meningar med underordnande konjunktion
  abstraktion           = andel ord med abstrakt suffix (-het, -skap, -tion, -ism, -itet ...)
  passiv                = andel meningar med passivkonstruktion (s-form + "av", eller "be + particip")
  ttr_norm              = lexikal variation, längdnormaliserad (guiraud: types/sqrt(tokens))
  ord_utanfor_bas       = andel ord som inte finns i en inbyggd basordlista
                          (funktionsord + de vanligaste innehållsorden per språk)

NIVÅBAND (Lgr22 / US Grade / UK KS2)
  sv: LIX      < 22 lågstadiet | 22–34 mellanstadiet | 34–45 högstadiet | 45–55 gymnasium | > 55 vuxen/fack
  en: FK Grade <= 3 lågstadiet | 4–6 mellanstadiet | 7–9 högstadiet | 10–12 gymnasium | > 12 vuxen/fack

KALIBRERING: `--sjalvtest` kör kända texter med förväntat band. Ett verktyg som
inte kan bli fel är inget verktyg — självtestet måste ge RÄTT band på alla fall.

Användning
  python3 niva_meter.py --lane /path/till/lane [--lang sv|en] [--json]
  python3 niva_meter.py --lane ... --svara 15        # 15 svåraste dokumenten med id
  python3 niva_meter.py --lane ... --fil x.txt       # ett dokument
  python3 niva_meter.py --sjalvtest
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter

EOT = chr(60) + "|endoftext|" + chr(62)

# ------------------------------------------------------------------ textdelning
# Förkortningar som INTE avslutar en mening
ABBR = {"bl.a", "t.ex", "d.v.s", "m.fl", "osv", "etc", "ca", "resp", "jfr",
        "e.d", "e.kr", "f.kr", "ang", "nr", "vol", "kap", "s.k", "ev", "ca.",
        "t.o.m", "fr.o.m", "m.m", "p.g.a", "i.o.f", "dr", "prof", "st", "mr",
        "mrs", "ms", "jr", "sr", "vs", "fig", "eq", "no", "approx"}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-ZÅÄÖ0-9])")
WORD = re.compile(r"[A-Za-zÅÄÖåäöÆæØøÉéÜü]+(?:['’\-][A-Za-zÅÄÖåäö]+)*")

SV_BISATS = re.compile(r"\b(?:som|att|eftersom|därför att|när|om|medan|fastän|"
                       r"även om|så att|innan|efter att|trots att|vilket|vars|"
                       r"där|dit|hur|varför)\b", re.I)
EN_BISATS = re.compile(r"\b(?:that|which|who|whom|whose|because|although|though|"
                       r"while|whereas|if|unless|since|after|before|when|where|"
                       r"whether|so that|even though|as long as)\b", re.I)

SV_ABSTRAKT = re.compile(r"\w+(?:het|skap|else|ning|ande|tion|sion|ism|itet|dom|"
                         r"ologi|grafi|itet)$", re.I)
EN_ABSTRAKT = re.compile(r"\w+(?:tion|sion|ment|ness|ity|ism|ance|ence|ship|"
                         r"hood|ology|graphy|acy|ency)$", re.I)

SV_PASSIV = re.compile(r"\b\w+(?:as|ades|ats|ats|des|ts|s)\b(?:\s+\w+){0,4}\s+av\b", re.I)

EN_PASSIV = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ed|"
                       r"\w+en|built|made|done|given|taken|shown|known|seen)\b", re.I)

# ------------------------------------------------------- basordlistor (inbyggda)
# Funktionsord + de vanligaste innehållsorden. Ordet "utanför bas" är en PROXY för
# ordförrådskrav — den är inte en fullständig frekvenslista, och det står i kvittot.
SV_BAS = set("""
och i att det som en på är av för med till den har de inte om ett han men var
jag sig från vi så kan man när år under också efter eller nu sin där vid mot ska
skulle kommer hade alla andra mycket mer många hur vad vem vilken detta dessa
denna här där då bara även sedan igen redan ut upp ned in över genom mellan
mot hos utan inom bland för att bli blir blev varit vara har hade kan kunde
vill ville måste får fick gör gjorde gå går gick kom kommer tar tog ser såg
säger sa vet visste tror trodde tycker tänker menar
tid dag dagar vecka veckor månad månader år timme timmar minut minuter
morgon kväll natt sommar vinter höst vår
man kvinna barn barnet pojke flicka mamma pappa mormor morfar farmor farfar
familj hem hus skola klass lärare elev elever vän vänner
stad land plats väg gata rum dörr fönster bord stol säng golv tak vägg
bok böcker ord ordet språk text sida rad brev
mat vatten bröd mjölk socker salt äpple äpplen frukt grönsak
hand huvud öga öron näsa mun fot fötter arm ben kropp
stor liten lång kort hög låg ung gammal ny god dålig bra rätt fel
första andra tredje sista nästa samma annan annat andra
en ett någon något några ingen inget alla allt varje många få
ja nej kanske visst precis exakt ungefär nästan bara
här nu sedan snart redan alltid aldrig ofta ibland
säga berätta fråga svara läsa skriva räkna tänka förstå veta lära
spela springa hoppa simma cykla arbeta jobba sova äta dricka
köpa sälja ge ta få hitta leta öppna stänga
hjälpa behöva vilja kunna
eftersom därför medan innan efter tills när om
mycket lite storleken
""".split())

EN_BAS = set("""
the a an and or but if then than that this these those there here
i you he she it we they me him her us them my your his its our their
is are was were be been being am do does did have has had
will would shall should can could may might must
not no yes so as at by for from in into of on onto out over to up with
about after again against all also any because before between both
each few more most other some such only own same very just
what which who whom whose when where why how
one two three four five six seven eight nine ten
day days week weeks month months year years time times
man woman boy girl child children people person friend family
home house school class teacher student book books word words story
water food apple hand head eye foot big small long short new old
good bad right wrong first second last next same other
go goes went come came get got make made take took see saw say said
know knew think thought want wanted like liked look looked
read write wrote wrote ask asked answer answered help helped
find found give gave put keep kept let
morning evening night summer winter spring fall autumn
city town country road street room door table chair bed floor
red blue green yellow black white
""".split())

# --------------------------------------------------------------------- stavelser
_VOW = re.compile(r"[aeiouy]+", re.I)


def en_stavelser(ord_: str) -> int:
    w = ord_.lower()
    if len(w) <= 3:
        return 1
    n = len(_VOW.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    return max(1, n)


# ------------------------------------------------------------------- en dokument
def meningar(text: str, lang: str) -> list[str]:
    # skydda förkortningar: ersätt punkten med en platshållare
    t = text
    for a in sorted(ABBR, key=len, reverse=True):
        t = re.sub(r"\b" + re.escape(a) + r"\.", a.replace(".", "") + "¤", t, flags=re.I)
    # skydda decimaltal och siffergrupper
    t = re.sub(r"(\d)\.(\d)", r"\1¤\2", t)
    parts = SENT_SPLIT.split(t)
    out = []
    for p in parts:
        p = p.replace("¤", ".").strip()
        if p:
            out.append(p)
    return out


def analysera(text: str, lang: str) -> dict:
    sents = meningar(text, lang)
    words = WORD.findall(text)
    nw = len(words)
    ns = len(sents)
    if nw < 5 or ns < 1:
        return {"fel": "för kort", "ord": nw, "meningar": ns}

    langa = sum(1 for w in words if len(w) > 6)
    langa7 = sum(1 for w in words if len(w) >= 7)
    medel_mening = nw / ns
    lix = 100.0 * langa / nw + medel_mening
    ovix = 100.0 * langa7 / nw

    låga = [w.lower() for w in words]
    types = len(set(låga))
    ttr_norm = types / math.sqrt(nw)          # Guirauds index

    if lang == "sv":
        bas = SV_BAS
        bis = sum(1 for s in sents if SV_BISATS.search(s))
        abst = sum(1 for w in låga if SV_ABSTRAKT.fullmatch(w) and len(w) > 5)
        pas = sum(1 for s in sents if SV_PASSIV.search(s))
    else:
        bas = EN_BAS
        bis = sum(1 for s in sents if EN_BISATS.search(s))
        abst = sum(1 for w in låga if EN_ABSTRAKT.fullmatch(w) and len(w) > 5)
        pas = sum(1 for s in sents if EN_PASSIV.search(s))

    utanfor = sum(1 for w in låga if w not in bas)
    stav = None; fk = None; fre = None
    if lang == "en":
        tot_stav = sum(en_stavelser(w) for w in words)
        stav_pr_ord = tot_stav / nw
        fk = 0.39 * medel_mening + 11.8 * stav_pr_ord - 15.59
        fre = 206.835 - 1.015 * medel_mening - 84.6 * stav_pr_ord
        stav = round(stav_pr_ord, 3)

    return {
        "ord": nw, "meningar": ns, "tecken": len(text),
        "medel_mening": round(medel_mening, 2),
        "langa_ord_pct": round(100.0 * langa / nw, 2),
        "lix": round(lix, 1),
        "ovix": round(ovix, 2),
        "fk_grade": round(fk, 2) if fk is not None else None,
        "flesch_ease": round(fre, 1) if fre is not None else None,
        "stavelser_per_ord": stav,
        "ttr_norm": round(ttr_norm, 1),
        "bisats_pct": round(100.0 * bis / ns, 1),
        "abstraktion_pct": round(100.0 * abst / nw, 1),
        "passiv_pct": round(100.0 * pas / ns, 1),
        "ord_utanfor_bas_pct": round(100.0 * utanfor / nw, 1),
    }


# ---------------------------------------------------------------------- nivåband
# Kalibrerade mot LIX-standard (Björnsson) OCH mot våra faktiska R4-lanes:
# sv-no-r4 (Wikipedia-baserad) ligger median LIX 48,9, sv-matte-r4 (genererad
# för åk 4–6) lägre. Gränserna är satt så att myndighetssvenska (LIX ~52) hamnar
# i gymnasium och akademisk prosa (LIX ~76) i vuxen/fack.
BAND_SV = [("lagstadiet", 0, 28), ("mellanstadiet", 28, 40), ("hogstadiet", 40, 48),
           ("gymnasium", 48, 56), ("vuxen_fack", 56, 10_000)]
# Flesch-Kincaid Grade. Gränserna är vida i mitten eftersom FK överskattar
# facktext: en text skriven för grade 4–6 landar ofta på FK 7–8.
BAND_EN = [("lagstadiet", -100, 4), ("mellanstadiet", 4, 8), ("hogstadiet", 8, 12),
           ("gymnasium", 12, 17), ("vuxen_fack", 17, 10_000)]


def band(d: dict, lang: str) -> str:
    """Nivåband ur grundmåttet (LIX för sv, FK-grade för en), justerat av
    abstraktionsgrad: en text med hög abstraktion flyttas upp ett band, eftersom
    LIX mäter ordlängd och en kort mening med tunga begrepp kan se lätt ut."""
    if lang == "sv":
        v = d["lix"]; tab = BAND_SV
    else:
        v = d["fk_grade"]; tab = BAND_EN
    if v is None:
        return "okand"
    idx = 0
    for i, (namn, lo, hi) in enumerate(tab):
        if lo <= v < hi:
            idx = i
            break
    else:
        idx = len(tab) - 1
    # justering: >=12 % abstrakta ord och redan i mitten -> ett band upp
    if d["abstraktion_pct"] >= 12.0 and idx < len(tab) - 1 and idx > 0:
        idx += 1
    return tab[idx][0]


# ------------------------------------------------------------------- riktmärke
# Tom 2026-11-14: 8 Sidor (lättläst svenska) är RIKTMÄRKE när vi fyller på —
# men vi river INTE det som redan är byggt i Runda 4. Påfyllnad är additiv.
# Uppmätt med niva_meter.py på två 8 Sidor-artiklar 2026-11-14:
#   Centerpartiet  LIX 39,3  (386 ord, 32 meningar, 27,2 % långa ord)
#   Snövarning     LIX 29,8  (309 ord, 28 meningar, 18,8 % långa ord)
RIKTMARKE = {
    "sv": {"namn": "8 Sidor (lättläst)", "lix": (28.0, 40.0),
           "medel_mening": (9.0, 14.0), "langa_ord_pct": (16.0, 30.0),
           "kalla": "8sidor.se, uppmätt 2026-11-14: LIX 29,8 och 39,3"},
    "en": {"namn": "grade 4-6 sakprosa", "fk": (4.0, 8.0),
           "medel_mening": (10.0, 16.0), "langa_ord_pct": (15.0, 30.0),
           "kalla": "Flesch-Kincaid grade 5-6"},
}

# Acceptansband = riktmärket ± ett steg (Tom 2026-11-14):
#   "språknivån ska hålla sig nära det utvecklingssteg vi är på men kan till viss
#    del också ligga ett steg under eller ett steg över. Det beror lite på ämnet."
# LIX är alltså ett RIKTMÄRKE, inte en grind: en ämnestext som lär det läroplanen
# föreskriver får ligga utanför bandet och ändå räknas som godkänd, om den tillför
# något. Det mäts separat (se amnesrelevans()).
ACCEPTANS = {
    "sv": {"lo": 20.0, "hi": 48.0, "text": "LIX 20–48 (mellanstadiet ±1 steg)"},
    "en": {"lo": 2.0, "hi": 12.0, "text": "FK-grade 2–12 (mellanstadiet ±1 steg)"},
}


def riktmarke_jamfor(per: list[dict], lang: str, mal_kvot: float = 0.0) -> None:
    """Jämför en lane mot riktmärket. Visar hur stor andel som redan ligger
    inom bandet och hur mycket påfyllnad som behövs för en målkvot."""
    r = RIKTMARKE[lang]
    if lang == "sv":
        lo, hi = r["lix"]
        varden = [x["lix"] for x in per]
        namn = "LIX"
    else:
        lo, hi = r["fk"]
        varden = [x["fk_grade"] for x in per]
        namn = "FK-grade"
    inne = [v for v in varden if lo <= v <= hi]
    over = [v for v in varden if v > hi]
    under = [v for v in varden if v < lo]
    n = len(varden)

    print(f"\nRIKTMÄRKE: {r['namn']} ({namn} {lo:g}–{hi:g}) — {r['kalla']}")
    print("-" * 66)
    print(f"  inom bandet   {len(inne):8,d}  {100*len(inne)/n:5.1f}%")
    om = f"{sorted(over)[len(over)//2]:.1f}" if over else "—"
    print(f"  över bandet   {len(over):8,d}  {100*len(over)/n:5.1f}%  (median {om})")
    print(f"  under bandet  {len(under):8,d}  {100*len(under)/n:5.1f}%")

    # Acceptansbandet = riktmärket ±1 steg. LIX är riktmärke, inte grind.
    a = ACCEPTANS[lang]
    ok = [v for v in varden if a["lo"] <= v <= a["hi"]]
    print(f"  ACCEPTANS {a['text']}: {len(ok):,d} / {n:,d} = {100*len(ok)/n:.1f}%")
    utanfor = [v for v in varden if v > a["hi"]]
    if utanfor:
        print(f"    över acceptansen: {len(utanfor):,d} ({100*len(utanfor)/n:.1f}%) — "
              f"godkänns endast om ämnet kräver det")

    if mal_kvot:
        behov = max(0, int(math.ceil(mal_kvot * n)) - len(inne))
        print(f"  målkvot {mal_kvot:.0%} inom riktmärket → behöver {behov:,d} nya dokument "
              f"(påfyllnad, inget rivs)")


# -------------------------------------------------------------------- självtest
SJALVTEST = [
    # (text, språk, förväntat band, varför)
    ("Katten sover. Hunden leker. Vi går hem. Mamma lagar mat. Det är gott.",
     "sv", "lagstadiet", "korta meningar, korta ord"),
    ("Pelle sprang till skolan. Han hade glömt sin väska hemma. Läraren sa att "
     "han fick låna en penna. Sedan ritade de en bild av en häst.",
     "sv", "lagstadiet", "enkla meningar, vardagsord"),
    ("Vattnet rör sig ständigt i ett kretslopp. När solen värmer vattnet i sjöar "
     "och hav stiger det upp i luften som vattenånga. Högre upp blir luften "
     "kallare, och ångan bildar små droppar som vi ser som moln. Till slut faller "
     "dropparna ner som regn eller snö.",
     "sv", "mellanstadiet", "NO åk 4–6, vardagsord med facktermer"),
    ("Kommunfullmäktige beslutade att bevilja medel för utredningen. "
     "Förvaltningen har bedömt att åtgärderna är nödvändiga för att uppnå "
     "målen i den regionala utvecklingsstrategin.",
     "sv", "gymnasium", "myndighetssvenska, nominaliseringar"),
    ("Den poststrukturalistiska teoribildningen problematiserar förhållandet "
     "mellan representation och verklighet, och ifrågasätter därmed "
     "förutsättningarna för en objektiv kunskapsproduktion.",
     "sv", "vuxen_fack", "akademisk abstraktion"),
    ("The cat sleeps. The dog plays. We go home. Mom cooks food. It is good.",
     "en", "lagstadiet", "very short sentences"),
    ("Ben ran to school. He had left his bag at home. The teacher said he could "
     "borrow a pencil. Then they drew a picture of a horse.",
     "en", "lagstadiet", "simple sentences"),
    ("Water is always moving through a cycle. When the sun heats the water in "
     "lakes and oceans, some of it turns into vapour and rises into the air. As "
     "the vapour goes higher, the air becomes colder, and tiny drops of water "
     "form. These drops gather together and make clouds. When the drops become "
     "heavy enough, they fall back to Earth as rain or snow.",
     "en", "mellanstadiet", "grade 5–6 science, longer sentences"),
    ("The committee decided to approve funding for the investigation. The "
     "administration has concluded that the measures are necessary in order to "
     "achieve the objectives of the regional development strategy.",
     "en", "gymnasium", "official register"),
    ("The poststructuralist theoretical framework problematizes the relationship "
     "between representation and reality, thereby questioning the preconditions "
     "for objective knowledge production.",
     "en", "vuxen_fack", "academic abstraction"),
]


def sjalvtest() -> int:
    fel = 0
    print("%-6s %-14s %-14s %s" % ("språk", "förväntat", "fick", "text"))
    print("-" * 92)
    for text, lang, want, why in SJALVTEST:
        d = analysera(text, lang)
        got = band(d, lang)
        ok = got == want
        fel += 0 if ok else 1
        mark = "OK  " if ok else "FEL "
        grund = d["lix"] if lang == "sv" else d["fk_grade"]
        print("%s%-6s %-14s %-14s %s (grundmått %.1f, abstraktion %.0f%%)"
              % (mark, lang, want, got, why, grund, d["abstraktion_pct"]))
    print("-" * 92)
    print("SJÄLVTEST %s — %d/%d rätt" % ("OK" if fel == 0 else "MISSLYCKAT",
                                          len(SJALVTEST) - fel, len(SJALVTEST)))
    return 0 if fel == 0 else 1


# ------------------------------------------------------------------- lane-läsning
def las_lane(path: str, max_dok: int = 0) -> list[tuple[str, str]]:
    """Läs en lane som en sammanhängande EOT-ström.

    VIKTIGT: dokumentgränsen är EOT-markören i den konkatenerade strömmen,
    aldrig shard-gränsen. En shard som börjar mitt i ett dokument får annars
    sitt fragment räknat som ett eget dokument — det blåser upp antalet
    (sv-wiki: 15 233 i stället för 14 529) och drar ned LIX, eftersom
    fragmentet har färre och kortare meningar.
    """
    out = []
    buf = ""
    for f in sorted(glob.glob(os.path.join(path, "shard-*.txt"))):
        base = os.path.basename(f)
        buf += open(f, encoding="utf-8", errors="replace").read()
        delar = buf.split(EOT)
        # alla utom den sista delen är kompletta dokument
        for i, d in enumerate(delar[:-1]):
            if d.strip():
                out.append((d.strip(), f"{base}#{i}"))
        buf = delar[-1]
        if max_dok and len(out) >= max_dok:
            return out[:max_dok]
    if buf.strip():
        out.append((buf.strip(), f"{base}#final"))
    return out[:max_dok] if max_dok else out


def mat_lane_kort(path: str, lang: str, max_dok: int = 0) -> dict:
    """Lane-sammanfattning: rätt dokumentantal, nivå mätt på urval om max_dok satts."""
    docs = las_lane(path)
    tot = len(docs)
    urval = docs[:max_dok] if max_dok else docs
    varden = []
    tecken = sum(len(t) for t, _ in docs)
    for text, _ in urval:
        d = analysera(text, lang)
        if "fel" in d:
            continue
        varden.append(d["lix"] if lang == "sv" else d["fk_grade"])
    if not varden:
        return {"dok": 0, "tecken": 0}
    a = ACCEPTANS[lang]
    r = RIKTMARKE[lang]
    lo, hi = r["lix"] if lang == "sv" else r["fk"]
    varden.sort()
    return {
        "dok": tot,
        "dok_mat": len(varden),
        "tecken": tecken,
        "median": varden[len(varden) // 2],
        "inom_riktmarke": sum(1 for v in varden if lo <= v <= hi) / len(varden),
        "inom_acceptans": sum(1 for v in varden if a["lo"] <= v <= a["hi"]) / len(varden),
    }


def balans_rapport(katalog: str, max_dok: int = 0) -> None:
    """Jämför sv- och en-lanes parvis. Tom 2026-11-14: 'Vi ska också försöka ha
    liknande mängd sv och en på mellanstadie lanes för att se så att vi har balans.'"""
    import glob as _glob
    lanes = {}
    for p in _glob.glob(os.path.join(katalog, "*")):
        namn = os.path.basename(p.rstrip("/"))
        if os.path.isdir(p) and _glob.glob(p + "/shard-*.txt") and not namn.startswith("_"):
            lanes[namn] = p
    amnen = sorted({n[3:-3] for n in lanes if n.startswith("sv-") and n.endswith("-r4")} |
                   {n[3:-3] for n in lanes if n.startswith("en-") and n.endswith("-r4")})

    print(f"\n{'='*86}\nSV/EN-BALANS — {katalog}\n{'='*86}")
    print(f"{'ämne':<14} {'sv dok':>9} {'en dok':>9} {'balans':>8} "
          f"{'sv acc%':>9} {'en acc%':>9} {'acc-diff':>8}")
    print("-" * 78)
    for amne in amnen:
        sv, en = f"sv-{amne}-r4", f"en-{amne}-r4"
        if sv not in lanes or en not in lanes:
            continue
        a = mat_lane_kort(lanes[sv], "sv", max_dok)
        b = mat_lane_kort(lanes[en], "en", max_dok)
        if not a["dok"] or not b["dok"]:
            continue
        bal = a["dok"] / b["dok"]
        flagga = "" if 0.67 <= bal <= 1.5 else ("  ⚠ sv tung" if bal > 1.5 else "  ⚠ en tung")
        print(f"{amne:<14} {a['dok']:>9,} {b['dok']:>9,} {bal:>8.2f} "
              f"{100*a['inom_acceptans']:>8.1f}% {100*b['inom_acceptans']:>8.1f}% "
              f"{100*(a['inom_acceptans']-b['inom_acceptans']):>7.1f}{flagga}")
    print("-" * 78)
    print("balans = sv dok / en dok (1,00 = jämnt; 0,67–1,50 utan anmärkning)")
    print("acc%   = andel dokument inom acceptansbandet (mellanstadiet ±1 steg)")


def summera(docs, lang, svar=0, mal_kvot=0.0):
    per = []
    fel = 0
    for text, did in docs:
        d = analysera(text, lang)
        if "fel" in d:
            fel += 1
            continue
        d["band"] = band(d, lang)
        d["id"] = did
        d["tecken"] = len(text)
        per.append(d)
    if not per:
        print("Inga mätbara dokument.")
        return None

    band_c = Counter(x["band"] for x in per)
    tecken_c = Counter()
    for x in per:
        tecken_c[x["band"]] += x["tecken"]
    tot_t = sum(tecken_c.values())
    grund = [x["lix"] if lang == "sv" else x["fk_grade"] for x in per]
    grund.sort()

    def pct(v):
        return grund[int(len(grund) * v)] if grund else None

    ordning = ["lagstadiet", "mellanstadiet", "hogstadiet", "gymnasium", "vuxen_fack"]
    print(f"\n{'='*78}\nNIVÅMÄTNING — {lang} — {len(per):,} dokument ({fel} för korta)\n{'='*78}")
    print(f"{'nivåband':16s} {'dok':>8s} {'andel':>8s} {'tecken':>13s} {'tecken%':>8s}")
    print("-" * 58)
    for b in ordning:
        n = band_c.get(b, 0)
        t = tecken_c.get(b, 0)
        print(f"{b:16s} {n:8,d} {100*n/len(per):7.1f}% {t:13,d} {100*t/max(tot_t,1):7.1f}%")
    print("-" * 58)
    print(f"{'median':16s} LIX/FK = {pct(0.5):.1f}   p10 = {pct(0.1):.1f}   "
          f"p90 = {pct(0.9):.1f}")

    for k in ["medel_mening", "langa_ord_pct", "abstraktion_pct", "bisats_pct",
              "passiv_pct", "ttr_norm"]:
        vals = sorted(x[k] for x in per)
        print(f"  {k:20s} median {vals[len(vals)//2]:7.1f}   p10 {vals[len(vals)//10]:6.1f}   "
              f"p90 {vals[9*len(vals)//10]:6.1f}")
    # ord_utanfor_bas ingår INTE i bandlogiken: baslistan är för liten (~350 ord)
    # och ger 33–68 % "utanför" även för barnmeningar. Redovisas bara i --json.

    riktmarke_jamfor(per, lang, mal_kvot)

    if svar:
        print(f"\nDE {svar} SVÅRASTE DOKUMENTEN (högst grundmått):")
        for x in sorted(per, key=lambda y: -(y["lix"] if lang == "sv" else y["fk_grade"]))[:svar]:
            g = x["lix"] if lang == "sv" else x["fk_grade"]
            print(f"  [{x['band']:13s}] {x['id']:26s} grundmått {g:6.1f}  "
                  f"mening {x['medel_mening']:5.1f} ord  abstraktion {x['abstraktion_pct']:4.1f}%")
    return {"dokument": len(per), "band": dict(band_c),
            "tecken_band": dict(tecken_c), "tot_tecken": tot_t,
            "median_grund": pct(0.5), "p10": pct(0.1), "p90": pct(0.9)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lane")
    ap.add_argument("--fil")
    ap.add_argument("--lang", choices=("sv", "en"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--svara", type=int, default=0)
    ap.add_argument("--max-dok", type=int, default=0,
                    help="mät nivå på ett urval (antal dokument); antalet räknas ändå rätt")
    ap.add_argument("--balans", metavar="KATALOG",
                    help="jämför sv/en-lanes parvis i en staging-katalog")
    ap.add_argument("--mal-kvot", type=float, default=0.0,
                    help="målkvot inom riktmärket, t.ex. 0.6 (påfyllnadsbehov)")
    ap.add_argument("--sjalvtest", action="store_true")
    a = ap.parse_args()

    if a.sjalvtest:
        return sjalvtest()

    if a.balans:
        balans_rapport(a.balans, a.max_dok)
        return 0

    if a.fil:
        text = open(a.fil, encoding="utf-8").read()
        lang = a.lang or ("en" if re.search(r"\b(the|and|is|was)\b", text) else "sv")
        d = analysera(text, lang)
        d["band"] = band(d, lang)
        print(json.dumps(d, ensure_ascii=False, indent=2) if a.json else
              "\n".join(f"{k:22s} {v}" for k, v in d.items()))
        return 0

    if not a.lane:
        ap.print_help()
        return 2

    lang = a.lang or ("en" if os.path.basename(a.lane.rstrip("/")).startswith("en-") else "sv")
    docs = las_lane(a.lane)
    res = summera(docs, lang, a.svara, a.mal_kvot)
    if a.json and res:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
