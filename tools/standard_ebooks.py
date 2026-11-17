#!/usr/bin/env python3
"""standard_ebooks.py — Standard Ebooks -> husets EOT-laneformat.

Licens: källtexterna är public domain; Standard Ebooks dedikerar sitt
redaktionella arbete till public domain (CC0). Kontrollerat på deras
"About"-sida 2026-11-17.

Flöde: katalog (HTML, paginerad) -> epub-länkar -> epub (zip med XHTML)
-> ren text -> EOT-shards.

Lägen: --sidor N (antal katalogsidor) · --max-bocker N · --cap M · --apply
"""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile

EOT = chr(60) + "|endoftext|" + chr(62)
SHARD, MIN_SHARD = 30_000, 8_192
MIN_DOK = 1_500
BASE = "/opt/mini-agi/runda4_work"
RAW = os.path.join(BASE, "raw/standardebooks")

BOK = re.compile(r'href="(/ebooks/[a-z0-9\-]+/[a-z0-9\-]+)"')


def katalog(sidor):
    urls = []
    for p in range(1, sidor + 1):
        r = subprocess.run(["curl", "-s", f"https://standardebooks.org/ebooks?page={p}"],
                           capture_output=True, text=True)
        hits = BOK.findall(r.stdout)
        urls += sorted(set(hits))
        print(f"  sida {p}: {len(set(hits))} böcker", flush=True)
    # unika, behåll ordning
    sedda, ut = set(), []
    for u in urls:
        if u not in sedda:
            sedda.add(u)
            ut.append(u)
    return ut


def ladda(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        return True
    slug = url.rstrip("/").split("/")[-2:]
    dl = (f"https://standardebooks.org/ebooks/{slug[0]}/{slug[1]}/downloads/"
          f"{slug[0]}_{slug[1]}.epub?source=download")
    # Utan `?source=download` svarar servern med en interstitial-sida
    # ("Your Download Has Started!") i stället för själva epub-filen.
    r = subprocess.run(["curl", "-sL", "-A", "Mozilla/5.0", "-o", dest, "-w", "%{http_code}", dl],
                       capture_output=True, text=True)
    return r.stdout.strip() == "200" and os.path.getsize(dest) > 10_000


def epub_text(path):
    """epub -> text, en sträng per kapitel (behåller kapitel som dokument)."""
    delar = []
    try:
        with zipfile.ZipFile(path) as z:
            namn = [n for n in z.namelist()
                    if n.lower().endswith((".xhtml", ".html", ".htm"))]
            for n in sorted(namn):
                if "/text/" not in n and not n.lower().startswith("text"):
                    continue
                html = z.read(n).decode("utf-8", "ignore")
                html = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
                html = re.sub(r"</(p|div|h1|h2|h3|h4|li|br|blockquote)>", "\n\n", html, flags=re.I)
                html = re.sub(r"<[^>]+>", " ", html)
                import html as H
                txt = H.unescape(html)
                txt = re.sub(r"[ \t]+", " ", txt)
                txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
                if txt:
                    delar.append(txt)
    except (zipfile.BadZipFile, OSError):
        return []
    return delar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidor", type=int, default=6)
    ap.add_argument("--max-bocker", type=int, default=40)
    ap.add_argument("--cap", type=float, default=20.0)
    ap.add_argument("--ut", default=os.path.join(BASE, "staging/_pilot/se-stories"))
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    print("katalog:", flush=True)
    urls = katalog(a.sidor)
    print("unika böcker:", len(urls), flush=True)

    dok, sedda = [], set()
    cap = a.cap * 1e6
    hämtade = 0
    for u in urls[: a.max_bocker]:
        slug = u.rstrip("/").split("/")[-2:]
        dest = os.path.join(RAW, f"{slug[0]}__{slug[1]}.epub")
        if not ladda(u, dest):
            continue
        hämtade += 1
        for kap in epub_text(dest):
            if len(kap) < MIN_DOK:
                continue
            h = hashlib.sha256(kap.encode()).hexdigest()
            if h in sedda:
                continue
            sedda.add(h)
            dok.append((h, kap, slug[1]))
        if sum(len(d) for _, d, _ in dok) >= cap:
            break

    tecken = sum(len(d) for _, d, _ in dok)
    print(f"nedladdade: {hämtade} | dokument: {len(dok)} | tecken: {tecken/1e6:.2f} M")
    if dok:
        print("\nsmakprov:\n---")
        print(dok[0][1][:400])

    if not a.apply:
        print("(dry-run)")
        return 0

    os.makedirs(a.ut, exist_ok=True)
    for f in os.listdir(a.ut):
        if f.startswith("shard-") or f in ("INDEX.jsonl", "LANE-RAPPORT.json"):
            os.remove(os.path.join(a.ut, f))

    buf, shards = [], []
    for _, d, _ in dok:
        if buf and sum(len(x) + len(EOT) for x in buf) + len(d) + len(EOT) > SHARD:
            shards.append(EOT.join(buf) + EOT)
            buf = []
        buf.append(d)
    if buf:
        shards.append(EOT.join(buf) + EOT)
    i = len(shards) - 1
    while i > 0:
        if len(shards[i].encode()) < MIN_SHARD:
            shards[i - 1] += shards[i]
            shards.pop(i)
        i -= 1
    if len(shards) > 1 and len(shards[0].encode()) < MIN_SHARD:
        shards[1] = shards[0] + shards[1]
        shards.pop(0)

    for n, s in enumerate(shards):
        open(os.path.join(a.ut, "shard-%05d.txt" % n), "w", encoding="utf-8").write(s)
    with open(os.path.join(a.ut, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
        for h, _, titel in dok:
            fh.write(json.dumps({"sha256": h, "typ": "standard-ebooks", "band": "4-6",
                                 "moment": "litteratur", "register": "prosa", "id": h[:16],
                                 "situation": titel}, ensure_ascii=False) + "\n")
    json.dump({"lane": os.path.basename(a.ut.rstrip("/")), "typ": "standard-ebooks",
               "dokument": {"lane": len(dok)}, "rader": {"lane": len(dok)},
               "tecken": {"lane": tecken}, "shards": {"lane": len(shards)},
               "min_byte": {"lane": min(len(s.encode()) for s in shards)}},
              open(os.path.join(a.ut, "LANE-RAPPORT.json"), "w"), indent=2, ensure_ascii=False)
    print("packat: %d dok, %d shards, min %d B" % (len(dok), len(shards),
                                                   min(len(s.encode()) for s in shards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
