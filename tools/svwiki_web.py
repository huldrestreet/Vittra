#!/usr/bin/env python3
"""svwiki-pilot: wikitext -> ren prosa, mät LIX/kvalitet/överlapp mot sv-wiki-r4, packa."""
import bz2, re, os, json, glob, hashlib, statistics, collections, html

SRC = "/opt/mini-agi/runda4_work/raw/svwiki/svwiki-latest-pages-articles.xml.bz2"
STAGING = "/opt/mini-agi/runda4_work/staging/sv-wiki-r4"
OUTDIR = os.environ.get("SVWIKI_OUT", "/opt/mini-agi/runda4_work/staging/_pilot/svwiki-web")
os.makedirs(OUTDIR, exist_ok=True)
MAX_ART = 10**9
MIN_LEN = 800
SHARD = 30_000
CAP = int(float(os.environ.get("SVWIKI_CAP_M", "320")) * 1e6)  # packgräns; mätningen fortsätter över hela dumpen

STOP_SEK = {"referenser", "externa länkar", "se även", "källor", "navigeringsruta", "vidare läsning",
            "noter", "fotnoter", "litteratur", "galleri", "bilder"}

def rensa_wiki(t):
    t = re.sub(r"<ref[^>]*/>", " ", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)          # tabeller
    # mallar med djup
    out, djup, i = [], 0, 0
    while i < len(t):
        if t.startswith("{{", i):
            djup += 1; i += 2; continue
        if t.startswith("}}", i) and djup:
            djup -= 1; i += 2; continue
        if djup == 0:
            out.append(t[i])
        i += 1
    t = "".join(out)
    t = re.sub(r"\[\[(?:Fil|Bild|Image|Kategori|Category|Mal|Mall):[^\]]*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[([^\]|]*)\|([^\]]*)\]\]", r"\2", t)
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://[^\]]*\]", " ", t)
    t = re.sub(r"'{2,}", "", t)
    # rubriker + sektionsstopp
    delar, behall = t.split("\n"), []
    stopp = False
    for rad in delar:
        r = rad.strip()
        m = re.match(r"^==+\s*(.*?)\s*==+$", r)
        if m:
            if m.group(1).strip().lower() in STOP_SEK:
                stopp = True
                continue
            stopp = False
            behall.append(m.group(1).strip())
            continue
        if stopp:
            continue
        behall.append(r)
    t = "\n".join(behall)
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
    return len(w)/s + 100*sum(1 for x in w if len(x) > 6)/len(w)

def artefakt(t):
    toks = t.split()
    if not toks:
        return 0.0
    return sum(1 for x in toks if re.search(r"[{}\[\]<>|]", x)) / len(toks)

# referenssignaturer från befintlig lane
def shingles(t, k=8, cap=100):
    w = re.sub(r"\s+", " ", t.lower()).split(" ")[:cap + k]
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k))}

refs = []
for p in sorted(glob.glob(os.path.join(STAGING, "shard-*.txt")))[:30]:
    s = open(p, encoding="utf-8", errors="ignore").read()
    refs.append(shingles(s))
print("referens-shards:", len(refs), flush=True)

buf, idx, sn = [], [], 0
chars_total = arts_kept = 0
lixs, arts = [], []
jacc = []
pages = 0
prov = []
allt_hash = set()

with bz2.open(SRC, "rt", encoding="utf-8", errors="ignore") as f:
    text = ""
    for chunk in iter(lambda: f.read(1 << 20), ""):
        text += chunk
        while "<page>" in text and "</page>" in text:
            page, text = text.split("</page>", 1)
            page = page.split("<page>", 1)[1]
            pages += 1
            ns = re.search(r"<ns>(\d+)</ns>", page)
            if not ns or ns.group(1) != "0":
                continue
            if "#REDIRECT" in page[:400].upper() or "#OMDIRIGERING" in page[:400].upper():
                continue
            titel = re.search(r"<title>(.*?)</title>", page, re.S)
            titel = titel.group(1).strip() if titel else ""
            m = re.search(r"<text[^>]*>(.*?)</text>", page, re.S)
            if not m:
                continue
            t = rensa_wiki(m.group(1))
            if len(t) < MIN_LEN:
                continue
            h = hashlib.sha256(t[:400].encode()).hexdigest()
            if h in allt_hash:
                continue
            allt_hash.add(h)
            arts_kept += 1
            chars_total += len(t)
            l = lix(t)
            if l:
                lixs.append(l)
            arts.append(artefakt(t))
            if len(jacc) < 200:
                sg = shingles(t)
                best = 0.0
                for ref in refs:
                    inter = len(sg & ref)
                    if inter:
                        j = inter / len(sg | ref)
                        if j > best:
                            best = j
                            if best > 0.95:
                                break
                jacc.append(best)
            if len(prov) < 3:
                prov.append(t[:400])
            if chars_total <= CAP and buf and sum(len(x) for x in buf) + len(t) > SHARD:
                txt = "\n\n".join(buf)
                name = f"shard-{sn:05d}.txt"
                open(os.path.join(OUTDIR, name), "w", encoding="utf-8").write(txt)
                idx.append({"sha256": hashlib.sha256(txt.encode()).hexdigest(), "typ": "svwiki",
                            "band": "nytt", "moment": "pilot", "register": "sakprosa",
                            "id": hashlib.sha256(txt.encode()).hexdigest()[:16], "fil": name, "tecken": len(txt)})
                sn += 1
                buf = []
            if chars_total <= CAP:
                buf.append(t)



if buf:
    txt = "\n\n".join(buf)
    name = f"shard-{sn:05d}.txt"
    open(os.path.join(OUTDIR, name), "w", encoding="utf-8").write(txt)
    idx.append({"sha256": hashlib.sha256(txt.encode()).hexdigest(), "typ": "svwiki",
                "band": "nytt", "moment": "pilot", "register": "sakprosa",
                "id": hashlib.sha256(txt.encode()).hexdigest()[:16], "fil": name, "tecken": len(txt)})
    sn += 1

with open(os.path.join(OUTDIR, "INDEX.jsonl"), "w", encoding="utf-8") as fh:
    for r in idx:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
kv = {"kalla": "svwiki dump svwiki-latest-pages-articles", "sidor_lästa": pages,
      "artiklar": arts_kept, "tecken": chars_total, "shards": sn,
      "lix_median": round(statistics.median(lixs), 1) if lixs else None,
      "lix_p25_p75": [round(statistics.quantiles(lixs, n=4)[0], 1), round(statistics.quantiles(lixs, n=4)[2], 1)] if len(lixs) > 8 else None,
      "artefakt_median_pct": round(statistics.median(arts) * 100, 2) if arts else None,
      "overlapp_max_jaccard": round(max(jacc), 3) if jacc else None,
      "overlapp_median_jaccard": round(statistics.median(jacc), 3) if jacc else None}
json.dump(kv, open(os.path.join(OUTDIR, "KVITTO.json"), "w"), indent=1, ensure_ascii=False)
open(os.path.join(OUTDIR, "textprov.txt"), "w", encoding="utf-8").write("\n\n---\n\n".join(prov))
print(json.dumps(kv, indent=1, ensure_ascii=False))
