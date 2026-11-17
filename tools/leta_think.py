#!/usr/bin/env python3
"""leta_think.py — vilka öppna dataset har FAKTISKT stängda </think>-taggar?

Mäter på 100 rader per dataset via datasets-server, räknar andel svar som
innehåller </think> och visar ett ordagrant utdrag ur det första som gör det.
"""
import json
import urllib.parse
import urllib.request

KANDIDATER = [
    ("open-r1/Mixture-of-Thoughts", "default", ["messages", "conversations", "generations"]),
    ("IFM/Math-Reasoning", "default", ["messages", "conversations", "generations"]),
    ("IFM/Code-Reasoning", "default", ["messages", "conversations", "generations"]),
    ("Ever2after/3d-spatial-reasoning", "default", ["messages", "conversations", "generations"]),
    ("open-r1/codeforces", "default", ["messages", "conversations", "generations"]),
    ("reasoning-machines/gsm-hard", "default", ["messages", "conversations"]),
]


def hämta(ds, cfg, n=100):
    q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": "train",
                                "offset": 0, "length": n})
    url = "https://datasets-server.huggingface.co/rows?" + q
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.load(r)
    except Exception as e:
        return {"error": str(e)}


def text_av(v):
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return " ".join(text_av(x) for x in v)
    if isinstance(v, dict):
        return " ".join(text_av(x) for k, x in v.items() if k in ("value", "content", "text"))
    return ""


for ds, cfg, falt in KANDIDATER:
    d = hämta(ds, cfg)
    if "error" in d:
        print("%-42s FEL: %s" % (ds, d["error"][:70]))
        continue
    rows = d.get("rows", [])
    n = len(rows)
    med_stangd = 0
    exempel = ""
    for r in rows:
        row = r.get("row", {})
        txt = " ".join(text_av(row.get(f)) for f in falt if f in row)
        if "</think>" in txt:
            med_stangd += 1
            if not exempel:
                i = txt.find("</think>")
                exempel = txt[max(0, i - 120):i + 20].replace("\n", " | ")[-150:]
    print("%-42s %3d rader | %3d med </think> = %5.1f %%"
          % (ds, n, med_stangd, 100 * med_stangd / max(1, n)))
    if exempel:
        print("     t.ex.: …%s" % exempel)
