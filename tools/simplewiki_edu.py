#!/usr/bin/env python3
"""simplewiki_edu.py — Simple English Wikipedia -> ren prosa för en-edu-r4.

Bygger på svwiki_full.py men för engelsk text: engelska sektionsstopp, filtrerar
bort förgreningssidor ("may refer to"), stubbar och listartiklar, och mäter
överlapp mot den befintliga lanen innan något packas.

Lägen:
  --cap <M>     packa högst så många miljoner tecken (default 3 = pilot)
  --prov N      skriv N ordagranna prover (default 6)
  --skriv       skriv shards + INDEX till OUTDIR (annars bara mätning)
"""
import bz2
import collections
import glob
import hashlib
import html
import json
import os
import re
import statistics

SRC = "/opt/mini-agi/runda4_work/raw/simplewiki/simplewiki-latest-pages-articles.xml.bz2"
STAGING = "/opt/mini-agi/runda4_work/staging/en-edu-r4"
OUTDIR = "/opt/mini-agi/runda4_work/staging/_pilot/simplewiki-edu"
MIN_LEN = 800
SHARD = 30_000
MIN_SHARD = 8_192
EOT = chr(60) + "|endoftext|" + chr(62)

import sys
CAP = 3_000_000
SKRIV = "--skriv" in sys.argv
NPROV = 6
for i, a in enumerate(sys.argv):
    if a == "--cap" and i + 1 < len(sys.argv):
        CAP = int(float(sys.argv[i + 1]) * 1e6)
    if a == "--prov" and i + 1 < len(sys.argv):
        NPROV = int(sys.argv[i + 1])

STOP_SEK = {"references", "external links", "see also", "sources", "navigation",
            "further reading", "notes", "footnotes", "literature", "gallery", "images",
            "other websites", "related pages", "other pages"}
FÖRGRENING = re.compile(r"\bmay refer to\b|\bis a disambiguation\b|\bcan mean\b", re.I)
STUB = re.compile(r"\bis a stub\b|\bexpand it\b", re.I)


def rensa_wiki(t):
    t = re.sub(r"<ref[^>]*/>", " ", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)
    out, djup, i = [], 0, 0
    while i < len(t):
        if t.startswith("{{", i):
            djup += 1
            i += 2
            continue
        if t.startswith("}}", i) and djup:
            djup -= 1
            i += 2
            continue
        if djup == 0:
            out.append(t[i])
        i += 1
    t = "".join(out)
    t = re.sub(r"\[\[(?:File|Image|Category|Template):[^\]]*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[([^\]|]*)\|([^\]]*)\]\]", r"\2", t)
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://[^\]]*\]", " ", t)
    t = re.sub(r"'{2,}", "", t)
    # kvarlämnade wikilänk-rester (nästlade [[..|..]] och trasiga par): Simple
    # English-dumpen har en del `]]` kvar mitt i meningen ("Air moves air.]]").
    t = t.replace("[[", " ").replace("]]", " ")
    delar, behåll, stopp = t.split("\n"), [], False
    for rad in delar:
        r = rad.strip()
        m = re.match(r"^==+\s*(.*?)\s*==+$", r)
        if m:
            if m.group(1).strip().lower() in STOP_SEK:
                stopp = True
                continue
            stopp = False
            behåll.append(m.group(1).strip())
            continue
        if stopp:
            continue
        behåll.append(r)
    t = "\n".join(behåll)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def lix(t):
    w = re.findall(r"[A-Za-zÅÄÖåäö]+", t)
    if not w:
        return None
    s = max(1, len(re.findall(r"[.!?](\s|$)", t)))
    return len(w) / s + 100 * sum(1 for x in w if len(x) > 6) / len(w)


def fk(t):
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


def shingles(t, k=8, cap=100):
    w = re.sub(r"\s+", " ", t.lower()).split(" ")[:cap + k]
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k))}


refs = []
for p in sorted(glob.glob(os.path.join(STAGING, "shard-*.txt")))[:25]:
    refs.append(shingles(open(p, encoding="utf-8", errors="ignore").read()))
print("referens-shards:", len(refs), flush=True)

buf, idx, sn = [], [], 0
chars = arts = 0
lixar, fk_ar = [], []
dubbl, overlapp, forgrening, stubbar = 0, 0, 0, 0
prover = []
sedda = set()

with bz2.open(SRC, "rt", encoding="utf-8", errors="ignore") as fh:
    text = None
    for rad in fh:
        if "<page>" in rad:
            text = []
        elif "</page>" in rad:
            if text is None:
                continue
            sida = "".join(text)
            text = None
            tm = re.search(r"<title>(.*?)</title>", sida, re.S)
            nm = re.search(r"<ns>(\d+)</ns>", sida)
            if not tm or (nm and nm.group(1) != "0"):
                continue
            titel = html.unescape(tm.group(1).strip())
            body = re.search(r"<text[^>]*>(.*?)</text>", sida, re.S)
            if not body:
                continue
            rått = html.unescape(body.group(1))
            if "#REDIRECT" in rått.upper()[:40] or FÖRGRENING.search(rått[:400]):
                forgrening += 1
                continue
            d = rensa_wiki(rått)
            if len(d) < MIN_LEN or STUB.search(d[:400]):
                stubbar += 1
                continue
            d = titel + "\n\n" + d
            h = hashlib.sha256(d.encode()).hexdigest()
            if h in sedda:
                dubbl += 1
                continue
            if refs:
                sg = shingles(d)
                if sg and max((len(sg & r) / len(sg | r)) for r in refs) > 0.90:
                    overlapp += 1
                    continue
            sedda.add(h)
            l = lix(d)
            f = fk(d)
            if l is not None:
                lixar.append(l)
            if f is not None:
                fk_ar.append(f)
            if len(prover) < NPROV:
                prover.append((titel, d))
            buf.append(d)
            idx.append({"sha256": h, "typ": "simplewiki", "band": "4-6",
                        "moment": "bas-kärna", "register": "prosa", "id": h[:16],
                        "situation": "", "kalla": "simple.wikipedia.org CC BY-SA 4.0",
                        "titel": titel})
            chars += len(d)
            arts += 1
            if sum(len(x) + len(EOT) for x in buf) >= SHARD:
                sn += 1
                if SKRIV:
                    os.makedirs(OUTDIR, exist_ok=True)
                    open(os.path.join(OUTDIR, "shard-%05d.txt" % (sn - 1)), "w",
                         encoding="utf-8").write(EOT.join(buf) + EOT)
                buf = []
            if chars >= CAP:
                break
        elif text is not None:
            text.append(rad)

print("artiklar: %d | tecken: %.2f M | shards: %d" % (arts, chars / 1e6, sn))
print("bortsorterat: förgrening %d · stubb/kort %d · dubblett %d · överlapp>0.90 %d"
      % (forgrening, stubbar, dubbl, overlapp))
if lixar:
    print("LIX: median %.1f · andel <=48 %.1f %%"
          % (statistics.median(lixar), sum(1 for x in lixar if x <= 48) / len(lixar) * 100))
if fk_ar:
    print("FK:  median %.1f · andel <=12 %.1f %%"
          % (statistics.median(fk_ar), sum(1 for x in fk_ar if x <= 12) / len(fk_ar) * 100))

if SKRIV:
    if buf:
        os.makedirs(OUTDIR, exist_ok=True)
        open(os.path.join(OUTDIR, "shard-%05d.txt" % sn), "w", encoding="utf-8").write(EOT.join(buf) + EOT)
        sn += 1
    shards = sorted(glob.glob(os.path.join(OUTDIR, "shard-*.txt")))
    # slå ihop för små shards med grannen
    i = len(shards) - 1
    while i > 0:
        if os.path.getsize(shards[i]) < MIN_SHARD:
            with open(shards[i - 1], "a", encoding="utf-8") as a, open(shards[i], encoding="utf-8") as b:
                a.write(b.read())
            os.remove(shards[i])
            shards.pop(i)
        i -= 1
    if len(shards) > 1 and os.path.getsize(shards[0]) < MIN_SHARD:
        with open(shards[1], "a", encoding="utf-8") as a, open(shards[0], encoding="utf-8") as b:
            a.write(b.read())
        os.remove(shards[0])
        shards.pop(0)
    with open(os.path.join(OUTDIR, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for r in idx:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"lane": "simplewiki-edu", "kalla": "simple.wikipedia.org (CC BY-SA 4.0)",
               "dokument": {"lane": len(idx)}, "rader": {"lane": len(idx)},
               "tecken": {"lane": chars},
               "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(os.path.getsize(p) for p in shards)}},
              open(os.path.join(OUTDIR, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("packat: %d shards, min %d B" % (len(shards), min(os.path.getsize(p) for p in shards)))

print("\n=== PROVER ===")
for t, d in prover:
    print("--- %s (%d tecken) ---" % (t, len(d)))
    print(d[:420].replace("\n", " "))
    print()
