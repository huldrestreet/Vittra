#!/usr/bin/env python3
"""summarize_arms.py — parad sammanställning arm0 vs arm1 (eller valfri två armar).

Läser runs/samples.txt (15-min-block) och parar på steg (±200), samt räknar byten
ur prune_decisions.jsonl. Read-only.
"""
import re
import statistics as st
import sys

BASE = "/opt/mini-agi/r3_prune_bench"


def parse(arm):
    out = []
    for h in re.findall(r"={70,}\n(step .*?)\n={70,}",
                        open("%s/%s/repo/runs/samples.txt" % (BASE, arm)).read(), re.S):
        s = int(re.search(r"step ([\d,]+)", h).group(1).replace(",", ""))
        ho = float(re.search(r"held-out loss ([\d.]+)", h).group(1))
        rep = int(re.search(r"repeats (\d+)%", h).group(1))
        d = {k: float(v) for k, v in re.findall(r"([a-z\-]+-r3) ([\d.]+)", h)}
        out.append((s, ho, rep, d))
    return out


def swaps(arm):
    try:
        return sum(1 for l in open("%s/%s/repo/runs/prune_decisions.jsonl" % (BASE, arm)) if l.strip())
    except FileNotFoundError:
        return 0


a_name = sys.argv[1] if len(sys.argv) > 1 else "arm0_recent"
b_name = sys.argv[2] if len(sys.argv) > 2 else "arm1_queue"
a, b = parse(a_name), parse(b_name)

pairs = []
for s1, h1, r1, d1 in b:
    s0, h0, r0, d0 = min(a, key=lambda x: abs(x[0] - s1))
    if abs(s0 - s1) <= 200 and d0 and d1:
        pairs.append((s0, h0, r0, d0, s1, h1, r1, d1))

print("%s: %d byten | %s: %d byten" % (a_name, swaps(a_name), b_name, swaps(b_name)))
print("parade punkter: %d  (senaste steg %s mot %s)\n" % (
    len(pairs), format(pairs[-1][0], ",") if pairs else "-",
    format(pairs[-1][4], ",") if pairs else "-"))

lanes = [k for k in pairs[0][3] if k != "huset-r3"]
print("lane               medelΔ      bättre för %s" % b_name)
rows = []
for ln in sorted(lanes):
    ds = [p[7][ln] - p[3][ln] for p in pairs]
    rows.append((sum(ds) / len(ds), ln, sum(1 for x in ds if x < 0)))
for m, ln, better in sorted(rows):
    print("%-18s %+8.4f     %d/%d" % (ln, m, better, len(pairs)))

d11 = [sum(p[7][k] - p[3][k] for k in lanes) / len(lanes) for p in pairs]
print("\n11 lanes per punkt: medel %+.5f | sd %.5f | spann %+.4f till %+.4f" % (
    sum(d11) / len(d11), st.stdev(d11), min(d11), max(d11)))
print("%s bättre i %d/%d punkter" % (b_name, sum(1 for x in d11 if x < 0), len(d11)))
r0 = [p[2] for p in pairs]
r1 = [p[6] for p in pairs]
print("8-gram: %s %.1f%%  %s %.1f%%  | %s lägre i %d/%d" % (
    a_name, sum(r0) / len(r0), b_name, sum(r1) / len(r1),
    b_name, sum(1 for x, y in zip(r0, r1) if y < x), len(pairs)))
print("\nsenaste punkterna (11-lane Δ):")
for p, d in list(zip(pairs, d11))[-4:]:
    print("  %s vs %s: %+.4f   (8-gram %d%% mot %d%%)" % (
        format(p[0], ","), format(p[4], ","), d, p[2], p[6]))
