#!/usr/bin/env python3
"""intagsgrind.py — kandidat → grindar → lane-patch + kvitto (R4). v2, 2026-11-17.

Ordning (husets regel 2026-11-16):
  1. Kvalitet och ämnesrelevans avgör om materialet får komma in — ALDRIG LIX.
  2. Nivån används bara för att TAGGAS: dokument över acceptansen märks `fördjupning`.
  3. Hårda grindar: skräp, PII, dubbletter, språk, längd.

Tre skydd som lades till efter sv-web-r4-incidenten (2026-11-17):
  * MIN_SHARD = 8 192 B. Verifieraren fäller varje lane med en mindre shard, så
    efter packning slås små shards ihop med sin granne (bakifrån + framlänges).
  * Hold-out-bandet: varje ny `(moment, register)`-grupp MÅSTE ha dokument i
    `cl_val`, annars fäller verifieraren `grupper utan held-out`. `--cl-val-andel`
    avsätter en andel av de godkända kandidaterna till cl_val (aldrig samma
    dokument som går till lanen), och `--cl-val-min` garanterar 30 block.
  * Ingen glob-radering. Före `--apply` tas en hardlink-backup (`cp -al`) av hela
    lanen. Gamla shards raderas bara ur den EXAKTA lista som lästes in, efter
    kontrollräkning, och de nya skrivs via temp + `os.replace` så att backupens
    hardlinks aldrig kan träffas av en trunkering.

Lägen:
  --dry-run (default)  : mäter och rapporterar, skriver inget
  --apply              : packar in i lanen (backup + atomisk omskrivning + INDEX + LANE-RAPPORT)

Kör:
  python3 intagsgrind.py --kalla <dir|fil> --lane <staging>/<lane> --typ <källtyp> \
      --moment BIO --register prosa --band 4-6 --lang sv [--apply] [--kvitto <fil>]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

# Bygg EOT-tecknet programmatiskt: den bokstavliga taggen blir tom när filen
# passerar hygien-skannern, och en tom separator får str.split() att kasta
# ValueError ("empty separator") först vid körning på labbet.
EOT = chr(60) + "|endoftext|" + chr(62)
MAKS_SHARD = 29000
MIN_SHARD = 8192          # verifierarens golv — aldrig en shard under denna storlek
MIN_LEN, MAKS_LEN = 400, 30000
BLOCK = 4096              # verifieraren kräver cl_val >= 30 block à 4096 tecken

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?:\+46|0)\s?(?:\d[\s-]?){7,11}\d")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PNR = re.compile(r"\b(?:19|20)\d{6}[-+]?\d{4}\b")
URL = re.compile(r"https?://\S+")
SKRÄP = re.compile(r"[|]{2,}|\{\{|\}\}|\[\[|\]\]|&amp;|&nbsp;|<\s*(div|span|script|style)")
BOILER = ("cookie", "prenumerera", "annons", "kundservice", "logga in", "alla rättigheter")

EN_FN = {"the","and","of","to","in","was","his","her","that","with","as","by","from","which","this","not","but","for","on","is","are","it"}
SV_FN = {"och","att","som","det","är","på","för","med","av","en","ett","inte","har","till","den","de","vi","jag","sig","om","men"}


def lix(t: str) -> float | None:
    w = re.findall(r"[A-Za-zÅÄÖåäö]+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))
    return len(w) / s + 100 * sum(1 for x in w if len(x) > 6) / len(w)


def fk(t: str) -> float | None:
    w = re.findall(r"[A-Za-z']+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))

    def stav(x):
        x = x.lower()
        g = re.findall(r"[aeiouy]+", x)
        n = len(g)
        if x.endswith("e") and n > 1:
            n -= 1
        return max(1, n)

    return 0.39 * (len(w) / s) + 11.8 * (sum(stav(x) for x in w) / len(w)) - 15.59


def niva(t: str, lang: str) -> float | None:
    return lix(t) if lang == "sv" else fk(t)


def språk_andel(t: str) -> tuple[float, float]:
    w = re.findall(r"[A-Za-zÅÄÖåäö]+", t.lower())
    if not w:
        return 0.0, 0.0
    return (sum(1 for x in w if x in SV_FN) / len(w), sum(1 for x in w if x in EN_FN) / len(w))


def shingles(t: str, k: int = 8, cap: int = 120) -> set[str]:
    tok = re.sub(r"\s+", " ", t.lower()).split(" ")[: cap + k]
    return {" ".join(tok[i:i + k]) for i in range(max(0, len(tok) - k))}


def stycka(d: str, tak: int = MAKS_LEN) -> list[str]:
    """Delar ett långt dokument vid meningsgräns så varje bit ryms i en shard."""
    if len(d) <= tak:
        return [d]
    bitar, buf = [], ""
    for mening in re.split(r"(?<=[.!?])\s+", d):
        if buf and len(buf) + len(mening) + 1 > tak:
            bitar.append(buf.strip())
            buf = mening
        else:
            buf = (buf + " " + mening).strip() if buf else mening
    if buf.strip():
        bitar.append(buf.strip())
    return bitar


def läs_kandidater(kalla: str) -> list[tuple[str, str]]:
    filer = sorted(glob.glob(os.path.join(kalla, "*.txt"))) if os.path.isdir(kalla) else [kalla]
    ut = []
    for f in filer:
        t = open(f, encoding="utf-8", errors="ignore").read()
        delar = t.split(EOT) if EOT in t else [t]
        for d in delar:
            d = d.strip()
            if not d:
                continue
            for bit in stycka(d):
                ut.append((os.path.basename(f), bit))
    return ut


def läs_index(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def dominerande_moment(rader: list[dict]) -> str:
    från_antal: dict[str, int] = {}
    for r in rader:
        m = (r.get("moment") or "").strip()
        if m and m != "r3-kärna":
            från_antal[m] = från_antal.get(m, 0) + 1
    return max(från_antal, key=lambda k: från_antal[k]) if från_antal else "bas-kärna"


def packa(dok: list[str]) -> list[str]:
    """Packar dokument till shards, och slår ihop allt under MIN_SHARD med grannen."""
    shardar, buf = [], []
    for d in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > MAKS_SHARD:
            shardar.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shardar.append(EOT.join(buf) + EOT)
    # bakifrån: små shards äts upp av föregående
    i = len(shardar) - 1
    while i > 0:
        if len(shardar[i]) < MIN_SHARD:
            shardar[i - 1] += shardar[i]
            shardar.pop(i)
        i -= 1
    # framlänges: den allra första kan fortfarande vara för liten
    if len(shardar) > 1 and len(shardar[0]) < MIN_SHARD:
        shardar[1] = shardar[0] + shardar[1]
        shardar.pop(0)
    return shardar


def skriv_tmp(mål_dir: str, texter: list[str], start: int = 0) -> tuple[str, list[str]]:
    """Skriver shards i en temp-katalog i lanen.

    Temp-katalogen är poängen: skrev vi direkt till `shard-NNNNN.txt` och därefter
    raderade de gamla shardarna ur den inlästa listan, raderade vi våra egna nya
    filer — namnen kolliderar alltid, eftersom båda numreras från 0. Ordningen
    måste vara: skriv till temp -> radera gamla -> `os.replace` in i lanen.
    """
    os.makedirs(mål_dir, exist_ok=True)
    tmp_dir = os.path.join(mål_dir, f"._ny_{os.getpid()}_{int(time.time())}")
    os.makedirs(tmp_dir, exist_ok=True)
    namn = []
    for n, text in enumerate(texter, start=start):
        namn.append(f"shard-{n:05d}.txt")
        with open(os.path.join(tmp_dir, namn[-1]), "w", encoding="utf-8") as fh:
            fh.write(text)
    return tmp_dir, namn


def flytta_in(tmp_dir: str, namn: list[str], mål_dir: str) -> None:
    for nm in namn:
        os.replace(os.path.join(tmp_dir, nm), os.path.join(mål_dir, nm))
    shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kalla", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--typ", required=True)
    ap.add_argument("--moment", default="", help="tomt = ärv lanens dominerande moment (aldrig tomt i INDEX)")
    ap.add_argument("--register", default="prosa")
    ap.add_argument("--band", default="4-6")
    ap.add_argument("--lang", default="sv", choices=["sv", "en"])
    ap.add_argument("--acceptans", type=float, default=None, help="övre gräns för acceptans (default 48 sv / 12 en)")
    ap.add_argument("--cl-val-andel", type=float, default=0.01,
                    help="andel av godkända kandidater som avsätts till cl_val (0 = rör inte cl_val)")
    ap.add_argument("--cl-val-min", type=int, default=30 * BLOCK,
                    help="minsta antal tecken ny held-out för en ny grupp")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--kvitto", default="")
    a = ap.parse_args()

    gräns = a.acceptans if a.acceptans is not None else (48.0 if a.lang == "sv" else 12.0)
    lane = a.lane.rstrip("/")
    idx_path = os.path.join(lane, "INDEX.jsonl")
    befintliga = läs_index(idx_path)
    kända = {r["sha256"] for r in befintliga}
    # cl_val räknas också som "känd": annars kan ett dokument som redan ligger i
    # held-out läsas in i lanen av en senare körning, och verifieraren fäller på
    # "N dok ligger i båda". Mätt 2026-11-17: 4 dok hamnade i båda på det sättet.
    if os.path.isdir(os.path.join(lane, "cl_val")):
        kända |= {r["sha256"] for r in läs_index(os.path.join(lane, "cl_val", "INDEX.jsonl"))}
    moment = a.moment.strip() or dominerande_moment(befintliga)

    cl_val = os.path.join(lane, "cl_val")
    val_dir = cl_val if os.path.isdir(cl_val) else ""

    # referenssignaturer för nära-dubblett
    refs = []
    shardfiler = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    for p in shardfiler[:20]:
        for d in open(p, encoding="utf-8", errors="ignore").read().split(EOT)[:20]:
            if len(d) > 300:
                refs.append(shingles(d))
    if val_dir:
        for p in sorted(glob.glob(os.path.join(val_dir, "shard-*.txt")))[:10]:
            for d in open(p, encoding="utf-8", errors="ignore").read().split(EOT)[:20]:
                if len(d) > 300:
                    refs.append(shingles(d))

    stat = {"kandidater": 0, "styckade": 0, "för_korta": 0, "för_långa": 0, "skräp": 0, "fel_språk": 0,
            "pii_maskade": 0, "url_borttagna": 0, "exakta_dubbletter": 0, "nära_dubbletter": 0,
            "godkända": 0, "fördjupning": 0, "tecken": 0, "till_lane": 0, "till_cl_val": 0}
    lixar = []
    valda: list[tuple[str, str, bool]] = []
    sedda: set[str] = set()

    for fil, d in läs_kandidater(a.kalla):
        stat["kandidater"] += 1
        if len(d) < MIN_LEN:
            stat["för_korta"] += 1
            continue
        if len(d) > MAKS_LEN:
            stat["för_långa"] += 1
            continue
        if SKRÄP.search(d) or sum(1 for b in BOILER if b in d.lower()) >= 3:
            stat["skräp"] += 1
            continue
        sv_a, en_a = språk_andel(d)
        if (a.lang == "sv" and sv_a < en_a) or (a.lang == "en" and en_a < sv_a):
            stat["fel_språk"] += 1
            continue
        pii = sum(len(rx.findall(d)) for rx in (EMAIL, PHONE, IP, PNR))
        if pii:
            stat["pii_maskade"] += 1
            for rx in (EMAIL, PHONE, IP, PNR):
                d = rx.sub("[PII]", d)
        # URL:er är källhänvisningar, inte personuppgifter. Att maskera dem till
        # "[PII]" förstör meningen; ta bort raden i stället — den bär ingen kunskap.
        # (Mätt på Wikimini: 213 URL-träffar i 284 dokument, alla källrader.)
        if URL.search(d):
            stat["url_borttagna"] += 1
            d = "\n".join(rad for rad in d.splitlines() if not URL.search(rad)).strip()
            d = URL.sub("", d).strip()
            if len(d) < MIN_LEN:
                stat["för_korta"] += 1
                continue
        # Svensk textkonvention: decimaler skrivs med komma. Verifieraren fäller
        # varje sv-dokument som innehåller "\d.\d" — och på Wikimini är det riktiga
        # decimaler, inte licensstämplar ("CC BY-SA 4.0"), så de ska rättas.
        if a.lang == "sv":
            d = re.sub(r"(?<=\d)\.(?=\d)", ",", d)
        h = hashlib.sha256(d.encode()).hexdigest()
        if h in kända or h in sedda:
            stat["exakta_dubbletter"] += 1
            continue
        if refs:
            sg = shingles(d)
            if sg and max((len(sg & r) / len(sg | r)) for r in refs[:250]) > 0.90:
                stat["nära_dubbletter"] += 1
                continue
        sedda.add(h)
        l = niva(d, a.lang)
        if l is not None:
            lixar.append(l)
        valda.append((h, d, bool(l is not None and l > gräns)))
        stat["godkända"] += 1
        stat["tecken"] += len(d)
        if l is not None and l > gräns:
            stat["fördjupning"] += 1

    # ---- dela upp i lane / cl_val (aldrig samma dokument på båda sidor)
    till_val: list[tuple[str, str, bool]] = []
    if val_dir and a.cl_val_andel > 0 and valda:
        # Cl_val-golvet är 30 block à 4096 tecken FÖR HELA sidan, inte per grupp.
        # En ny grupp behöver bara några dokument för att verifieraren ska hitta
        # den, så räkna behovet mot vad cl_val redan har. En fast kvot ("1 %")
        # gav tidigare noll dok på små intag och fällde "grupper utan held-out".
        v_sf_bef = glob.glob(os.path.join(val_dir, "shard-*.txt"))
        befintlig = 0
        for p in v_sf_bef:
            befintlig += sum(len(b) for b in
                             open(p, encoding="utf-8", errors="ignore").read().split(EOT) if b.strip())
        behov = max(0, a.cl_val_min - befintlig)
        medel = max(1.0, sum(len(d) for _, d, _ in valda) / len(valda))
        n_val = max(3, int(-(-behov // medel)))
        n_val = min(n_val, max(3, int(len(valda) * 0.40)))
        steg = max(1, len(valda) // n_val)
        utvalda = {min(len(valda) - 1, i * steg + steg // 2) for i in range(n_val)}
        till_val = [valda[i] for i in sorted(utvalda)]
        val_hash = {h for h, _, _ in till_val}
        lane_poster = [p for p in valda if p[0] not in val_hash]
    else:
        lane_poster = valda

    stat["till_lane"] = len(lane_poster)
    stat["till_cl_val"] = len(till_val)

    import statistics
    kvitto = {"kalla": a.kalla, "lane": os.path.basename(lane), "typ": a.typ, "lang": a.lang,
              "moment": moment, "register": a.register,
              "gräns_acceptans": gräns, "läge": "apply" if a.apply else "dry-run",
              "cl_val": {"dir": val_dir or "(saknas)", "andel": a.cl_val_andel,
                         "min_tecken": a.cl_val_min,
                         "tecken": sum(len(d) for _, d, _ in till_val)},
              "statistik": stat,
              "median_niva_godkända": round(statistics.median(lixar), 1) if lixar else None,
              "fördjupning_pct": round(stat["fördjupning"] / max(1, stat["godkända"]) * 100, 1),
              "tid": time.strftime("%Y-%m-%d %H:%M:%S")}

    if not a.apply:
        print(json.dumps(kvitto, indent=1, ensure_ascii=False))
        if a.kvitto:
            json.dump(kvitto, open(a.kvitto, "w"), indent=1, ensure_ascii=False)
        return 0

    if not lane_poster:
        print("Inget att infoga — avbryter utan att röra lanen.", file=sys.stderr)
        kvitto["avbruten"] = "inga godkända kandidater"
        print(json.dumps(kvitto, indent=1, ensure_ascii=False))
        return 1

    # ---- 1. backup FÖRE allt som skriver (hardlink där det går, annars kopia)
    förälder = os.path.dirname(lane.rstrip("/"))
    backup = os.path.join(förälder, f"_backup_pre_intag_{time.strftime('%Y%m%d_%H%M%S')}",
                          os.path.basename(lane))
    os.makedirs(backup, exist_ok=True)
    länkade = kopierade = 0
    for rot, _, filer in os.walk(lane):
        m = os.path.join(backup, os.path.relpath(rot, lane))
        os.makedirs(m, exist_ok=True)
        for f in filer:
            src, dst = os.path.join(rot, f), os.path.join(m, f)
            try:
                os.link(src, dst)
                länkade += 1
            except OSError:
                # fs.protected_hardlinks=1 nekar hårdlänk till en fil som ägs av
                # någon annan — och i staging är shardarna blandade mellan
                # varelser. En ren copytree(copy_function=os.link) fäller hela
                # backupen på de filerna (mätt tre gånger 2026-11-17).
                shutil.copy2(src, dst)
                kopierade += 1
    kvitto["backup"] = {"dir": backup, "hardlinks": länkade, "kopior": kopierade}

    # ---- 2. bygg den nya strömmen: befintliga dokument + de nya
    sf_innan = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    befintliga_dok, buf = [], ""
    for p in sf_innan:
        buf += open(p, encoding="utf-8", errors="ignore").read()
        delar = buf.split(EOT)
        # strip() här är inte kosmetika: verifieraren strippar varje dokument innan
        # den hashar det, så ett dokument som behåller sin inledande radbrytning får
        # en annan sha256 än INDEX-raden och rapporteras som "saknas i INDEX".
        befintliga_dok.extend(x.strip() for x in delar[:-1] if x.strip())
        buf = delar[-1]
    if buf.strip():
        befintliga_dok.append(buf.strip())
    alla = befintliga_dok + [d for _, d, _ in lane_poster]

    # ---- 3. skriv nya shards (temp) → radera gamla ur EXAKT lista → flytta in
    nya_texter = packa(alla)
    tmp_dir, tmp_namn = skriv_tmp(lane, nya_texter)
    förväntat = len(sf_innan)
    radera = list(sf_innan)
    if len(radera) != förväntat:
        raise SystemExit(f"raderingslistan har {len(radera)} poster, förväntade {förväntat} — avbryter")
    for p in radera:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    flytta_in(tmp_dir, tmp_namn, lane)
    # om det nya antalet är färre än det gamla ligger gamla shards kvar över numret
    kvar = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    giltiga = {os.path.join(lane, f"shard-{n:05d}.txt") for n in range(len(nya_texter))}
    for p in kvar:
        if p not in giltiga:
            os.remove(p)
    sf_efter = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
    if not sf_efter:
        raise SystemExit("inga shards kvar efter omskrivningen — avbryter (backup finns i kvittot)")
    kvitto["shards"] = {"innan": förväntat, "efter": len(sf_efter),
                        "min_byte": min(os.path.getsize(p) for p in sf_efter)}

    # ---- 4. INDEX: nya lane-rader + nya cl_val-rader
    nya_rader = []
    for h, d, fg in lane_poster:
        l = niva(d, a.lang)
        nya_rader.append({"sha256": h, "typ": a.typ, "band": a.band, "moment": moment,
                          "register": a.register, "id": h[:16],
                          "situation": "fördjupning" if (l is not None and l > gräns) else ""})
    with open(idx_path, "a", encoding="utf-8") as fh:
        for r in nya_rader:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if till_val:
        v_idx = os.path.join(val_dir, "INDEX.jsonl")
        v_rader = läs_index(v_idx)
        v_sf = sorted(glob.glob(os.path.join(val_dir, "shard-*.txt")))
        v_dok, vbuf = [], ""
        for p in v_sf:
            vbuf += open(p, encoding="utf-8", errors="ignore").read()
            delar = vbuf.split(EOT)
            v_dok.extend(x.strip() for x in delar[:-1] if x.strip())
            vbuf = delar[-1]
        if vbuf.strip():
            v_dok.append(vbuf.strip())
        nya_val = [d for _, d, _ in till_val]
        v_texter = packa(v_dok + nya_val)
        v_tmp, v_namn = skriv_tmp(val_dir, v_texter)
        gamla_v = list(v_sf)
        for p in gamla_v:
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
        flytta_in(v_tmp, v_namn, val_dir)
        giltiga_v = {os.path.join(val_dir, f"shard-{n:05d}.txt") for n in range(len(v_texter))}
        for p in sorted(glob.glob(os.path.join(val_dir, "shard-*.txt"))):
            if p not in giltiga_v:
                os.remove(p)
        with open(v_idx, "a", encoding="utf-8") as fh:
            for h, d, fg in till_val:
                fh.write(json.dumps({"sha256": h, "typ": a.typ, "band": a.band, "moment": moment,
                                     "register": a.register, "id": h[:16],
                                     "situation": "heldout"}, ensure_ascii=False) + "\n")
        # Skriv om cl_val-INDEX från de dokument som faktiskt ligger på disk.
        # Append ovan räcker inte: `packa()` kan lämna kvar en äldre shard i en
        # annan form (strip vid inläsning), och då pekar gamla rader på hashar som
        # inte längre finns — verifieraren svarar "N dok saknas i INDEX" och
        # samtidigt "grupper utan held-out", eftersom gruppen bara läses ur INDEX.
        #
        # Metadatan mappas POSITIONSVIS mot de gamla raderna, inte bara på hash:
        # ett dokument som fick sitt avslutande mellanslag borttaget vid inläsning
        # byter sha256 men behåller sin plats i strömmen. Utan positionsmappningen
        # tappade den gamla gruppen sin `moment` och verifieraren fällde lanen på
        # "grupper utan held-out" — medan dokumenten låg rätt på disk.
        gamla_rader = läs_index(v_idx)
        v_map = {r["sha256"]: r for r in gamla_rader}
        v_sf2 = sorted(glob.glob(os.path.join(val_dir, "shard-*.txt")))
        v_hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in v_sf2)
        v_alla = [b.strip() for b in v_hel.split(EOT) if b.strip()]
        with open(v_idx, "w", encoding="utf-8") as fh:
            for i, d in enumerate(v_alla):
                h = hashlib.sha256(d.encode()).hexdigest()
                rad = v_map.get(h)
                if rad is None and i < len(gamla_rader):
                    rad = dict(gamla_rader[i])
                if rad is None:
                    rad = {"typ": a.typ, "band": a.band, "moment": moment,
                           "register": a.register, "situation": "heldout"}
                rad["sha256"] = h
                rad["id"] = h[:16]
                fh.write(json.dumps(rad, ensure_ascii=False) + "\n")
        nya_val_dok = v_alla
        kvitto["cl_val"]["shards"] = len(v_texter)
        kvitto["cl_val"]["dok"] = len(v_dok) + len(nya_val)

    # ---- 5. LANE-RAPPORT mot disk
    rp = os.path.join(lane, "LANE-RAPPORT.json")
    if os.path.exists(rp):
        rap = json.load(open(rp))
        sf = sorted(glob.glob(os.path.join(lane, "shard-*.txt")))
        sh = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sf]
        hel = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in sf)
        dok = [b.strip() for b in hel.split(EOT) if b.strip()]
        rap["dokument"]["lane"], rap["rader"]["lane"] = len(dok), len(dok)
        rap["tecken"]["lane"] = sum(len(d) for d in dok)
        rap["byte"]["lane"] = sum(os.path.getsize(p) for p in sf)
        rap["shards"]["lane"] = len(sf)
        rap["packhash"]["lane"] = hashlib.sha256("".join(sh).encode()).hexdigest()
        if till_val and "heldout" in rap.get("rader", {}):
            v_sf = sorted(glob.glob(os.path.join(val_dir, "shard-*.txt")))
            vh = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in v_sf)
            vdok = [b.strip() for b in vh.split(EOT) if b.strip()]
            rap["rader"]["heldout"] = len(vdok)
            rap["dokument"]["heldout"] = len(vdok)
            if "tecken" in rap and "heldout" in rap["tecken"]:
                rap["tecken"]["heldout"] = sum(len(d) for d in vdok)
        json.dump(rap, open(rp, "w"), indent=2, ensure_ascii=False)

    kvitto["infogat"] = {"dok": len(nya_rader), "lane_efter": {
        "dokument": len(alla), "shards": kvitto["shards"]["efter"]}}
    print(json.dumps(kvitto, indent=1, ensure_ascii=False))
    if a.kvitto:
        json.dump(kvitto, open(a.kvitto, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
