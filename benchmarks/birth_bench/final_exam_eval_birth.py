#!/usr/bin/env python3
"""
final_exam_eval_birth.py — Slutexamen över samtliga 7 armar i Birth-Bench:
  1. Utvärderar slut-checkpointen (weights_after_part2_adult) på 12x12 spridda
     Runda 3 held-out-block på GPU (exkl. huset-r3 i Exam11, plus alla 12 i Exam12).
  2. Sammanställer de 8 nyfödda experternas (uid >= 767) utveckling efter Del 1
     (med prövotid) respektive Del 2 (som 100% vuxna utan prövotid/stödhjul):
     admits, recent %, |gate|, Δuse-andel i Del 2, och överlevnadsgrad (recent >= 0.5%).
"""
import gc, json, os, sys, time
import numpy as np
import torch

BASE = "/opt/mini-agi/r3_birth_bench"
sys.path.insert(0, f"{BASE}/repo_template")
os.chdir(f"{BASE}/repo_template")

from train import build_paged
from minagi.precision import set_compute_dtype
from minagi.stream import FolderEvaluator

ARMS = [
    ("arm0_fork_v14",          "Arm 0 (Baslinje Fork v1.4)"),
    ("arm1_B1_energy_rescale", "Arm 1 (B1: Energi-reskalning)"),
    ("arm2_B2_recomb4",        "Arm 2 (B2: 4 föräldrar / 512 enh)"),
    ("arm3_C1_orth_high085",   "Arm 3 (C1: Högre ortogonal 0.85)"),
    ("arm4_C2_orth_low030",    "Arm 4 (C2: Lägre ortogonal 0.30)"),
    ("arm5_D1_parent_gate015", "Arm 5 (D1: Ärvd gate 0.15)"),
    ("arm6_D2_route_floor",    "Arm 6 (D2: Ärvd gate 0.15 + route_floor 0.1)"),
]

VAL_DIR = "/opt/mini-agi/runda3_cl_val"

def summarize_newborns(man_path, ref_man_path=None):
    if not os.path.exists(man_path):
        return None
    m = json.load(open(man_path))
    t = m.get("telemetry", {})
    uids = t.get("uid", [])
    borns = t.get("born", [])
    recs = [float(x) * 100.0 for x in t.get("recent", [])]
    adms = [int(x) for x in t.get("admits", [])]
    uses = [float(x) for x in t.get("use", [])]
    gates = [float(x) for x in t.get("gate", [])]

    ref_uses = {}
    delta_pool_use = 0.0
    if ref_man_path and os.path.exists(ref_man_path):
        m_ref = json.load(open(ref_man_path))
        t_ref = m_ref.get("telemetry", {})
        ref_uses = dict(zip(t_ref.get("uid", []), [float(x) for x in t_ref.get("use", [])]))
        delta_pool_use = max(1.0, sum(uses) - sum(ref_uses.values()))

    nb = []
    for u, bo, r, ad, us, g in zip(uids, borns, recs, adms, uses, gates):
        if int(bo) > 1431841:
            item = {
                "uid": int(u),
                "born": int(bo),
                "recent_pct": round(r, 3),
                "admits": ad,
                "gate": round(g, 5),
                "abs_gate": round(abs(g), 5),
                "use_total": int(us),
            }
            if delta_pool_use > 0:
                du = us - ref_uses.get(u, 0.0)
                item["part2_use_share_pct"] = round(100.0 * du / delta_pool_use, 4)
            nb.append(item)
    if not nb:
        return {"count": 0, "newborns": []}
    res = {
        "count": len(nb),
        "mean_recent_pct": round(float(np.mean([x["recent_pct"] for x in nb])), 3),
        "min_recent_pct": round(float(np.min([x["recent_pct"] for x in nb])), 3),
        "sum_card_share_pct": round(float(np.sum([x["recent_pct"] for x in nb]) / 32.0), 3),
        "alive_ge_05pct": sum(1 for x in nb if x["recent_pct"] >= 0.5),
        "alive_ge_10pct": sum(1 for x in nb if x["recent_pct"] >= 1.0),
        "mean_admits": round(float(np.mean([x["admits"] for x in nb])), 1),
        "min_admits": int(np.min([x["admits"] for x in nb])),
        "mean_abs_gate": round(float(np.mean([x["abs_gate"] for x in nb])), 5),
        "newborns": nb,
    }
    if delta_pool_use > 0:
        res["part2_cohort_use_share_pct"] = round(float(np.sum([x.get("part2_use_share_pct", 0.0) for x in nb])), 4)
    return res

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_compute_dtype("bf16")
    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}

    for dname, label in ARMS:
        snap1 = f"{BASE}/{dname}/weights_after_part1_8births"
        snap2 = f"{BASE}/{dname}/weights_after_part2_adult"
        if not os.path.exists(f"{snap2}/manifest.json"):
            print(f"[SKIP] {dname}: saknar {snap2}/manifest.json", flush=True)
            continue
        t0 = time.time()
        # Använd ram_capacity=128 under eval och töm tiers.ram explicit efter varje arm för 100% OOM-säkerhet
        model, cfg, pool, man = build_paged(snap2, device, ram_capacity=128, read_only=True)
        ev = FolderEvaluator(model, VAL_DIR, chunk=2048, context=4096, device=device)
        all_lanes = sorted(ev.groups.keys())
        model.eval()
        per_lane = {}
        for ln in all_lanes:
            texts = ev._texts(ln, 12)
            scores = [float(np.mean(ev.score_block(b, ln))) for b in texts]
            per_lane[ln] = round(float(np.mean(scores)), 5)
        comp_lanes = [v for k, v in per_lane.items() if k != "huset-r3"]
        mean_11 = round(float(np.mean(comp_lanes)), 5)
        mean_12 = round(float(np.mean(list(per_lane.values()))), 5)
        nb1 = summarize_newborns(f"{snap1}/manifest.json")
        nb2 = summarize_newborns(f"{snap2}/manifest.json", ref_man_path=f"{snap1}/manifest.json")
        out["arms"][dname] = {
            "label": label,
            "exam_mean_11": mean_11,
            "exam_mean_12": mean_12,
            "per_lane": per_lane,
            "part1_newborns": nb1,
            "part2_adult_newborns": nb2,
            "eval_sec": round(time.time() - t0, 1),
        }
        a05 = nb2["alive_ge_05pct"]
        cnt = nb2["count"]
        mrec = nb2["mean_recent_pct"]
        nrec = nb2["min_recent_pct"]
        ush = nb2.get("part2_cohort_use_share_pct", 0.0)
        elapsed = time.time() - t0
        print(f"{label:44s} | Exam11={mean_11:.4f} (Exam12={mean_12:.4f}) | Del2 vuxna >=0.5%: {a05}/{cnt} (mean rec={mrec:.2f}%, min={nrec:.2f}%, Del2_use={ush:.2f}%) | ({elapsed:.1f}s)", flush=True)

        if hasattr(pool, "tiers") and hasattr(pool.tiers, "ram"):
            pool.tiers.ram.clear()
        pool._sites = []
        del model, pool, ev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_path = f"{BASE}/final_exam_birth_results.json"
    json.dump(out, open(res_path, "w"), indent=2)
    print(f"\nSparade {res_path}", flush=True)

if __name__ == "__main__":
    main()
