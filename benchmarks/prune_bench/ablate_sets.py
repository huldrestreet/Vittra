#!/usr/bin/env python3
"""
ablate_sets.py — Vilken uppsättning om 12 experter kostar minst att ta bort?

Jämför tre set på SAMMA frysta start-checkpoint (base_weights_496), parad mätning
över 11 kompetenslanes x 8 spridda block:

  A. recent_12    : de 12 som Arm 0 faktiskt släppte (recent-regeln)
  B. staleness_12 : de 12 som utvecklarens regel skulle släppa vid F=93 (komprimerad klocka)
  C. none         : baslinje utan borttagning

Alla 12 maskas samtidigt (scores[:, excl] = -inf före softmax), så att samverkan
mellan experterna räknas med — inte summan av enskilda abla­tioner.
"""
import json
import sys
import time

import numpy as np
import torch

BASE = "/opt/mini-agi/r3_prune_bench"
sys.path.insert(0, BASE + "/repo_template")
import os
os.chdir(BASE + "/repo_template")

from train import build_paged
from minagi.precision import set_compute_dtype
from minagi.stream import FolderEvaluator

WDIR = BASE + "/base_weights_496"
VAL = "/opt/mini-agi/runda3_cl_val"
BLOCKS = 8
SURV = 150_000_000 // 2048
F = 93


@torch.no_grad()
def score(ev, pool, data, ln, excl=None):
    pool._exclude_pos = excl
    out = ev.score_block(data, ln)
    pool._exclude_pos = None
    return float(np.mean(out))


def main():
    device = torch.device("cuda")
    set_compute_dtype("bf16")
    model, cfg, pool, man = build_paged(WDIR, device, ram_capacity=512, read_only=True)
    uids = [int(u) for u in man["telemetry"]["uid"]]
    pos = {u: i for i, u in enumerate(uids)}
    step = int(man["step"])
    born = [float(b) for b in man["telemetry"]["born"]]
    idle = [float(man["telemetry"]["segments"]) - float(x) for x in man["telemetry"]["last_seen"]]
    eff = SURV * (len(uids) / 256.0)
    per_step = float(man["telemetry"]["segments"]) / step
    window = eff * per_step / F

    # A: Arm 0:s faktiska 12
    dec = [json.loads(l) for l in open(BASE + "/arm0_recent/repo/runs/prune_decisions.jsonl") if l.strip()]
    recent12 = [int(x) for d in dec for x in (d.get("dropped_uids") or [])][:12]

    # B: staleness vid F=93, beräknad vid start-checkpointen
    ok = sorted([(idle[i], uids[i]) for i in range(len(uids))
                 if (step - born[i]) >= eff / F and idle[i] > window], reverse=True)
    stale12 = [u for _, u in ok[:12]]

    print("A recent_12    :", recent12)
    print("B staleness_12 :", stale12)
    print("överlapp       :", len(set(recent12) & set(stale12)), "av 12")

    sets = {"none": [], "recent_12": [pos[u] for u in recent12 if u in pos],
            "staleness_12": [pos[u] for u in stale12 if u in pos]}

    ev = FolderEvaluator(model, VAL, chunk=2048, context=4096, device=device)
    lanes = sorted(k for k in ev.groups if k != "huset-r3")
    res = {k: {} for k in sets}
    t0 = time.time()
    for ln in lanes:
        texts = ev._texts(ln, BLOCKS)
        per = {k: [] for k in sets}
        for data in texts:
            for k, ex in sets.items():
                per[k].append(score(ev, pool, data, ln, ex if ex else None))
        for k in sets:
            res[k][ln] = float(np.mean(per[k]))
        print("  %-18s none=%.4f recent=%.4f stale=%.4f (%.0fs)" % (
            ln, res["none"][ln], res["recent_12"][ln], res["staleness_12"][ln], time.time() - t0), flush=True)

    def summary(k):
        d = [res[k][ln] - res["none"][ln] for ln in lanes]
        return float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d))), sum(1 for x in d if x < 0)

    out = {"lanes": lanes, "recent_12": recent12, "staleness_12": stale12, "results": res}
    for k in ("recent_12", "staleness_12"):
        m, se, better = summary(k)
        out[k + "_summary"] = {"mean_delta_11": round(m, 6), "sem": round(se, 6), "lanes_better": better}
        print("\n%-14s Δ(11 lanes) = %+.5f ± %.5f | bättre i %d/11 lanes" % (k, m, se, better))
    json.dump(out, open(BASE + "/ablate_sets.json", "w"), indent=2)
    print("\nskrev " + BASE + "/ablate_sets.json")


if __name__ == "__main__":
    main()
