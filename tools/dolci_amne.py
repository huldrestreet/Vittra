#!/usr/bin/env python3
"""dolci_amne.py — hur brett är Dolci-Think-SFT-Clean-v2? Matte eller blandat?"""
import collections
import json
import re
import urllib.parse
import urllib.request

DS = "allenai/Dolci-Think-SFT-Clean-v2"
CFG = "default"

GRUPPER = {
    "matte": ["equation", "solve", "calculate", "sum of", "integer", "fraction", "geometry",
              "probability", "polynomial", "derivative", "integral", "proof"],
    "kod": ["python", "def ", "function", "code", "algorithm", "debug", "javascript",
            "sql", "compile", "class "],
    "vetenskap": ["chemical", "biology", "physics", "cell", "energy", "molecule", "species",
                  "gravity", "evolution", "ecosystem", "atom"],
    "samhälle/humaniora": ["history", "society", "government", "law", "economic", "ethic",
                           "philosoph", "literature", "politic", "culture"],
    "allmänt/vardag": ["how do i", "what is the best", "recommend", "recipe", "travel",
                       "advice", "should i", "help me write"],
}


def rows(offset, n=100):
    q = urllib.parse.urlencode({"dataset": DS, "config": CFG, "split": "train",
                                "offset": offset, "length": n})
    with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=90) as r:
        return json.load(r)


tot = collections.Counter()
exempel = {}
allt = 0
for off in (0, 900000, 1900000):
    try:
        d = rows(off)
    except Exception as e:
        print("hoppar offset", off, ":", e)
        continue
    for r in d.get("rows", []):
        msgs = r["row"].get("messages") or []
        txt = " ".join((m.get("content") or "") for m in msgs).lower()
        allt += 1
        träffad = False
        for namn, nycklar in GRUPPER.items():
            if any(k in txt for k in nycklar):
                tot[namn] += 1
                exempel.setdefault(namn, (msgs[0].get("content") or "")[:150])
                träffad = True
        if not träffad:
            tot["övrigt"] += 1
            exempel.setdefault("övrigt", (msgs[0].get("content") or "")[:150])

print("stickprov:", allt, "spridda över hela datasetet (offset 0 / 900k / 1.9M)")
for k, v in tot.most_common():
    print("  %-22s %4d  %5.1f %%" % (k, v, 100 * v / max(1, allt)))
print("\nexempel per grupp:")
for k, s in exempel.items():
    print("  [%s] %s" % (k, s.replace("\n", " ")[:140]))
