import gc
#!/usr/bin/env python3
"""
final_exam_eval.py — Utvärderar frysta armar på ett DISJUNKT provset.

Bakgrund: rank_experts_r3.py valde sina 8 block/lane med ev.spread(). Slututvärderingen
i run_stage1_12swaps.py använder ev._texts(lane, 16) som ligger på andra (men närliggande)
kvantilpositioner. Här väljs i stället exam-block som ligger minst `guard` block bort från
alla rank-block, så att Arm 1/2 inte poängsätts på det de valdes på.
"""
import json, os, sys, time
import numpy as np

BASE = "/opt/mini-agi/r3_prune_bench"
VAL = "/opt/mini-agi/runda3_cl_val"
RANK_BLOCKS = 8
EXAM_WANT = 12
COMPETENCE = 11  # huset-r3 utesluts ur beslut

def exam_indices(L, used, guard, want):
    cand = [int((j + 0.5) * L / want) for j in range(want)]
    ok = [i for i in cand if all(abs(i - u) > guard for u in used)]
    if len(ok) < 4:
        ok = [i for i in range(L) if all(abs(i - u) > 1 for u in used)]
        ok = [ok[int((j + 0.5) * len(ok) / min(want, len(ok)))] for j in range(min(want, len(ok)))] if ok else cand
    seen, out = set(), []
    for i in ok:
        if i not in seen:
            seen.add(i); out.append(i)
    return out

def main():
    sys.path.insert(0, f"{BASE}/repo_template")
    import torch
    from train import build_paged
    from minagi.precision import set_compute_dtype
    from minagi.stream import FolderEvaluator

    device = torch.device("cuda")
    set_compute_dtype("bf16")

    arms = [("base_start_496", f"{BASE}/base_weights_496")]
    for a in ("arm0_recent", "arm1_queue", "arm2_live", "arm3_upstream",
              "arm4_noswap", "arm5_replica", "arm6_staleness_scaled", "arm7_recent_scaled"):
        p = f"{BASE}/{a}/weights_after_12_swaps"
        if os.path.exists(f"{p}/manifest.json"):
            arms.append((a, p))

    results, exam_meta, newborn = {}, {}, {}
    for label, wdir in arms:
        t0 = time.time()
        model, cfg, pool, man = build_paged(wdir, device, ram_capacity=128, read_only=True)
        ev = FolderEvaluator(model, VAL, chunk=2048, context=4096, device=device)
        per_lane, per_block = {}, {}
        for ln in sorted(ev.groups.keys()):
            every = ev.blocks(ln)
            L = len(every)
            used_idx = sorted({int((j + 0.5) * L / RANK_BLOCKS) for j in range(min(RANK_BLOCKS, L))})
            guard = max(2, L // 64)
            idx = exam_indices(L, used_idx, guard, EXAM_WANT)
            data_f, data = None, None
            losses = []
            with torch.no_grad():
                for i in idx:
                    f, s = every[i]
                    if f != data_f:
                        data, data_f = ev._as_stream(f), f
                    blk = data[s:s + ev.block + 1].copy()
                    losses.append(float(np.mean(ev.score_block(blk, ln))))
            per_lane[ln] = round(float(np.mean(losses)), 6)
            per_block[ln] = [round(x, 6) for x in losses]
            exam_meta[ln] = {"blocks": len(every), "rank_blocks_used": len(used_idx),
                             "exam_used": len(idx),
                             "min_distance_to_rank_block": min((abs(i - u) for i in idx for u in used_idx), default=-1)}
        comp = [v for k, v in per_lane.items() if k != "huset-r3"]
        results[label] = {"step": man.get("step"), "n_experts": man.get("n_experts"),
                          "mean_11_exam": round(float(np.mean(comp)), 6),
                          "mean_all_12_exam": round(float(np.mean(list(per_lane.values()))), 6),
                          "per_lane_exam": per_lane, "per_block_exam": per_block,
                          "eval_time_s": round(time.time() - t0, 1)}
        try:
            tel = man["telemetry"]
            born = tel["born"]; uid = tel["uid"]
            start = min(born)
            rows = [(int(uid[i]), int(born[i]), int(tel["admits"][i]),
                     round(float(tel["recent"][i]) * 100, 3))
                    for i in range(len(uid)) if born[i] > start + 1]
            newborn[label] = rows
        except Exception as e:
            newborn[label] = [f"n/a: {e}"]
        m11 = results[label]["mean_11_exam"]
        svm = per_lane.get("sv-matte-r3", 0.0)
        enm = per_lane.get("en-matte-r3", 0.0)
        enr = per_lane.get("en-reasoning-r3", 0.0)
        ets = results[label]["eval_time_s"]
        print(f"{label:22s} exam_11={m11:.5f} | sv-matte={svm:.4f} en-matte={enm:.4f} en-reason={enr:.4f} ({ets}s)", flush=True)
        if hasattr(pool, "tiers") and hasattr(pool.tiers, "ram"):
            pool.tiers.ram.clear()
        pool._sites = []
        del model, pool, ev
        gc.collect()
        torch.cuda.empty_cache()

    paired = {}
    if "arm0_recent" in results:
        b0 = results["arm0_recent"]["per_lane_exam"]
        for label in results:
            if label in ("arm0_recent", "base_start_496"):
                continue
            d = {ln: round(results[label]["per_lane_exam"][ln] - b0[ln], 6) for ln in b0}
            comp_d = {k: v for k, v in d.items() if k != "huset-r3"}
            vals = np.array(list(comp_d.values()))
            paired[label] = {"delta_per_lane": d,
                             "delta_mean_11": round(float(vals.mean()), 6),
                             "n_lanes_better": int((vals < 0).sum()),
                             "sem": round(float(vals.std(ddof=1) / np.sqrt(len(vals))), 6)}
    out = {"exam": exam_meta, "arms": results, "paired_vs_arm0": paired, "newborns": newborn,
           "note": "exam-block är valda bort från de 8 rank-blocken; rör inte 12-swap-körningen"}
    path = f"{BASE}/final_exam_12swaps.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nskrev {path}")
    for k, v in paired.items():
        dm11 = v["delta_mean_11"]
        sem = v["sem"]
        nb = v["n_lanes_better"]
        print(f"  {k:22s} Δ11={dm11:+.5f} ±{sem:.5f} | bättre i {nb}/11 lanes")

if __name__ == "__main__":
    main()
