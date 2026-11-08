#!/usr/bin/env python3
"""
rank_experts_r3.py — Per-Lane Pareto-ablation & Omläggningsanalys för Arm 1 (prune_queue_arm1.json).

Använder Kodares verifierade In-Memory Slot-Exclusion (_exclude_pos före softmax i requested())
samt 15x-optimeringen: för varje block körs baslinjen en gång och loggar exakt vilka 32 experter
som röstades in på kortet (pool.slots). En expert som inte var bland de 32 på kortet i baslinjen
kan omöjligen ändra kortet eller utdata när den exkluderas -> dess Δloss på det blocket är
matematiskt exakt 0.000000! Vi re-evaluerar därför varje block ENDAST för de kandidater som
faktiskt röstades in på kortet i det blocket!
"""
import json, os, sys, time
import numpy as np
import torch

os.chdir("/opt/mini-agi/r3_prune_bench/repo_template")
sys.path.insert(0, "/opt/mini-agi/r3_prune_bench/repo_template")
from train import build_paged
from minagi.precision import set_compute_dtype
from minagi.stream import FolderEvaluator

WDIR = "/opt/mini-agi/r3_prune_bench/base_weights_496"
VAL_DIR = "/opt/mini-agi/runda3_cl_val"
OUT_QUEUE = "/opt/mini-agi/r3_prune_bench/prune_queue_arm1.json"
OUT_FULL = "/opt/mini-agi/r3_prune_bench/rank_experts_r3_full.json"

BLOCKS_PER_LANE = 8  # 8 spridda 4096-block per lane x 11 kompetenslanes = 88 block

@torch.no_grad()
def score_one_block(ev, pool, data, name):
    ev.model.eval()
    got = ev.score_block(data, name)
    card = [int(pool.uid[s]) for s in pool.slots if s >= 0]
    return float(np.mean(got)), card

def main():
    t0 = time.time()
    device = torch.device("cuda")
    set_compute_dtype("bf16")
    print(f"Loading model from {WDIR}...")
    model, cfg, pool, man = build_paged(WDIR, device, ram_capacity=512, read_only=True)
    uids = [int(u) for u in man["telemetry"]["uid"]]
    uid_to_pos = {u: i for i, u in enumerate(uids)}
    step = int(man["step"])
    born = [float(b) for b in man["telemetry"]["born"]]
    recent = [float(r) for r in man["telemetry"]["recent"]]

    surv = 150_000_000 // 2048
    eff_surv = surv * (len(uids) / 256.0)
    adult_rec = [recent[i] for i in range(len(uids)) if (step - born[i]) >= eff_surv]
    med_rec = sorted(adult_rec)[len(adult_rec) // 2]

    # Kandidater: alla vuxna med recent < 0.5 * median (170 st)
    candidates = [uids[i] for i in range(len(uids)) if (step - born[i]) >= eff_surv and recent[i] < 0.5 * med_rec]
    cand_set = set(candidates)
    print(f"Model loaded: {len(uids)} experts, {len(adult_rec)} adults, {len(candidates)} candidates (<0.5*med={0.5*med_rec*100:.3f}%)")

    ev = FolderEvaluator(model, VAL_DIR, chunk=2048, context=4096, device=device)
    lanes = sorted([k for k in ev.groups.keys() if k != "huset-r3"])
    print(f"Evaluating across {len(lanes)} competence lanes ({BLOCKS_PER_LANE} blocks/lane): {lanes}")

    selected_blocks = {}
    base_loss = {}
    det_diff = {}
    base_cards = {}
    cand_deltas = {u: {ln: [] for ln in lanes} for u in candidates}
    cand_relays = {u: [] for u in candidates}

    total_re_evals = 0
    for ln in lanes:
        chosen_meta = ev.spread(ln, BLOCKS_PER_LANE)
        selected_blocks[ln] = [(f, int(s)) for f, s in chosen_meta]
        texts = ev._texts(ln, BLOCKS_PER_LANE)
        base_loss[ln] = []
        base_cards[ln] = []
        diffs = []

        for b_idx, data in enumerate(texts):
            pool._exclude_pos = None
            l1, card1 = score_one_block(ev, pool, data, ln)
            l2, _ = score_one_block(ev, pool, data, ln)
            diffs.append(abs(l1 - l2))
            base_loss[ln].append(l1)
            base_cards[ln].append(card1)

            # Find which of our 170 candidates were actually admitted onto card1!
            active_cands = [u for u in card1 if u in cand_set]
            for u in candidates:
                if u not in active_cands:
                    cand_deltas[u][ln].append(0.0)
                else:
                    pool._exclude_pos = uid_to_pos[u]
                    l_abl, card_abl = score_one_block(ev, pool, data, ln)
                    pool._exclude_pos = None
                    delta = l_abl - l1
                    cand_deltas[u][ln].append(delta)
                    rep_in = [x for x in card_abl if x not in card1]
                    cand_relays[u].append({"lane": ln, "block": b_idx, "delta": round(delta, 6), "in": rep_in})
                    total_re_evals += 1

        det_diff[ln] = float(max(diffs)) if diffs else 0.0
        print(f"  Lane {ln:18s}: {len(texts):2d} blocks | base_loss={np.mean(base_loss[ln]):.4f} | det_floor={det_diff[ln]:.6f} | re_evals so far={total_re_evals} ({time.time()-t0:.1f}s)")

    protected = []
    queue_items = []
    full_stats = {}

    for u in candidates:
        pos = uid_to_pos[u]
        rec_u = recent[pos]
        per_lane = {}
        is_prot = False
        prot_reasons = []
        max_ld = -999.0
        mean_ld_all = []

        for ln in lanes:
            d_arr = np.array(cand_deltas[u][ln], dtype=float)
            m_d = float(np.mean(d_arr))
            sd_d = float(np.std(d_arr, ddof=1)) if len(d_arr) > 1 else 0.0
            se_d = sd_d / np.sqrt(len(d_arr)) if len(d_arr) > 0 else 0.0
            lo_95 = m_d - 1.96 * se_d
            hi_95 = m_d + 1.96 * se_d
            thresh = max(2.0 * det_diff[ln], 0.0005)
            per_lane[ln] = {"mean": round(m_d, 6), "lo95": round(lo_95, 6), "hi95": round(hi_95, 6), "sd": round(sd_d, 6)}
            if m_d > max_ld:
                max_ld = m_d
            mean_ld_all.append(m_d)
            if m_d > thresh and lo_95 > 0.0:
                is_prot = True
                prot_reasons.append(f"{ln}:{m_d:+.5f}(CI>{lo_95:+.5f})")

        active_blocks = len(cand_relays[u])
        full_stats[u] = {
            "uid": u,
            "recent": round(rec_u, 6),
            "born": int(born[pos]),
            "active_blocks": active_blocks,
            "max_lane_delta": round(max_ld, 6),
            "mean_delta": round(float(np.mean(mean_ld_all)), 6),
            "protected": is_prot,
            "prot_reasons": prot_reasons,
            "per_lane": per_lane,
            "relays": cand_relays[u][:10],
        }
        if is_prot:
            protected.append(u)
        else:
            queue_items.append((max_ld, rec_u, u))

    queue_items.sort(key=lambda x: (x[0], x[1]))
    queue_uids = [u for _, _, u in queue_items]

    out_q = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_step": step,
        "n_experts": len(uids),
        "n_candidates": len(candidates),
        "total_re_evals": total_re_evals,
        "elapsed_s": round(time.time() - t0, 1),
        "det_floor_per_lane": det_diff,
        "protected_uids": protected,
        "queue_uids": queue_uids,
        "selected_blocks": selected_blocks,
    }
    json.dump(out_q, open(OUT_QUEUE, "w"), indent=2)
    json.dump(full_stats, open(OUT_FULL, "w"), indent=2)

    print(f"\n=== ARM 1 RANKING COMPLETE in {time.time()-t0:.1f}s (total re-evals: {total_re_evals}) ===")
    print(f"Protected specialists ({len(protected)}): {protected}")
    print(f"Prune queue length: {len(queue_uids)}")
    print("First 25 in Arm 1 Prune Queue (uid, max_lane_delta, recent%, active_blocks):")
    for u in queue_uids[:25]:
        st = full_stats[u]
        print(f"  uid {u:3d} | max_lane_delta={st[max_lane_delta]:+.6f} | recent={st[recent]*100:5.3f}% | active_blocks={st[active_blocks]:2d}")
    print("Protected specialists details:")
    for u in protected:
        st = full_stats[u]
        print(f"  PROTECTED uid {u:3d} | recent={st[recent]*100:5.3f}% | active_blocks={st[active_blocks]:2d} | reasons={st[prot_reasons]}")

if __name__ == "__main__":
    main()
