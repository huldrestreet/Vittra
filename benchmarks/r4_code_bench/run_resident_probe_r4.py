#!/usr/bin/env python3
"""Verified Read-Only Resident & Depth-Divergence Probe on R4 Val Set (Labbet).

Fixes two bugs in the older generic resident_probe.py:
  1. PooledMLP._route() gates p.admit() behind `if p.admitting():`, which is False
     on Passes 2..N once Pass 1 fills the 32 slots — leaving later_passes_measured=0.
     Here we patch `admitting()` to return True while `orig_admit()` still returns 0
     at `free <= 0`, and prove bit-exactness (max_logit_diff == 0.0) on Chunk 0 first.
  2. Encodes .txt validation shards with ByteTokenizer (preserving <think>, <user>,
     <bot>, <|endoftext|> IDs >= 256) instead of raw uint8 bytes.
"""
import gc
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

BENCH_ROOT = "/opt/mini-agi/r4_code_bench"
REPO_DIR = os.path.join(BENCH_ROOT, "repo_v21")
VAL_DIR = os.path.join(BENCH_ROOT, "r4_final64k_val")
CKPT_P1 = os.path.join(BENCH_ROOT, "p1_sublinear_voice", "weights_frozen")
OUT_JSON = os.path.join(BENCH_ROOT, "resident_probe_waveP_p1_2026-11-22.json")

sys.path.insert(0, REPO_DIR)


def load_val_chunks(val_dir, tok, seq=2048, per_lane=4):
    lanes = sorted(
        d for d in os.listdir(val_dir)
        if os.path.isdir(os.path.join(val_dir, d)) and not d.startswith("huset")
    )
    dataset = []
    for lane in lanes:
        lp = os.path.join(val_dir, lane)
        files = sorted(glob.glob(os.path.join(lp, "*.txt")))
        ids_buf = []
        for fp in files:
            txt = open(fp, "r", encoding="utf-8", errors="replace").read()
            ids_buf.extend(tok.encode(txt).ids)
            if len(ids_buf) >= per_lane * (seq + 1) + 512:
                break
        arr = torch.tensor(ids_buf, dtype=torch.long)
        taken = 0
        for c in range(per_lane):
            off = c * seq
            if off + seq + 1 > arr.numel():
                break
            dataset.append((lane, arr[off:off + seq]))
            taken += 1
    return dataset


def stat_dict(xs, ndigits=4):
    if not xs:
        return None
    a = np.array(xs, dtype=np.float64)
    return {
        "n": int(len(a)),
        "min": round(float(a.min()), ndigits),
        "p25": round(float(np.percentile(a, 25)), ndigits),
        "median": round(float(np.median(a)), ndigits),
        "mean": round(float(a.mean()), ndigits),
        "p75": round(float(np.percentile(a, 75)), ndigits),
        "max": round(float(a.max()), ndigits),
    }


def main():
    t0 = time.time()
    from minagi.paged import PagedPool
    from minagi.recur import load_any
    from minagi.tokenizer import ByteTokenizer

    print("=== PRE-REGISTERED THRESHOLDS (resident = 32) ===", flush=True)
    print("  first_pass_asked: 200-400 -> hard clipping | 35-40 -> 32 covers chunk", flush=True)
    print("  missed_ratio:     < 0.05  -> 32 is enough  | 0.05-0.15 -> grey zone (test 64) | > 0.15 -> deep starvation", flush=True)

    tok = ByteTokenizer()
    chunks = load_val_chunks(VAL_DIR, tok, seq=2048, per_lane=4)
    print(f"\nLoaded {len(chunks)} chunks (seq=2048) across {len(set(l for l, _ in chunks))} competence lanes.", flush=True)

    man = json.load(open(os.path.join(CKPT_P1, "manifest.json")))
    born = np.array(man["telemetry"]["born"])
    gates = np.abs(np.array(man["telemetry"]["gate"]))
    recents = np.array(man["telemetry"]["recent"]) * 100.0
    nb_mask = torch.tensor(born > 2690000, dtype=torch.bool)
    class_a_mask = torch.tensor(np.logical_and(recents >= 20.0, gates < 0.03), dtype=torch.bool)

    orig_admit = PagedPool.admit
    orig_admitting = PagedPool.admitting

    def patched_admitting(self):
        return True

    def patched_admit(self, mass, draw=8):
        m = mass.detach().float().cpu()
        if not self._voted:
            self._probe_p1_mass = m.clone()
            self._probe_pass_idx = 1
        else:
            self._probe_pass_idx += 1
            self._probe_later_masses.append((self._probe_pass_idx, m.clone()))
        return orig_admit(self, mass, draw=draw)

    # 1. Bit-exactness verification BEFORE vs AFTER monkey-patch on CPU (avoids CUDA bf16 index_add_ atomicity jitter)
    m_cpu = load_any(CKPT_P1, "cpu", read_only=True)
    m_cpu = m_cpu[0] if isinstance(m_cpu, tuple) else m_cpu
    m_cpu.eval()
    test_x_cpu = chunks[0][1][:128].unsqueeze(0)
    with torch.no_grad():
        logits_ref = m_cpu(test_x_cpu)[0].detach().clone()

    PagedPool.admitting = patched_admitting
    PagedPool.admit = patched_admit
    m_cpu.pool._probe_p1_mass = None
    m_cpu.pool._probe_later_masses = []
    m_cpu.pool._probe_pass_idx = 0
    with torch.no_grad():
        logits_pat = m_cpu(test_x_cpu)[0].detach().clone()

    max_diff = float((logits_ref - logits_pat).abs().max().item())
    n_later_cpu = len(m_cpu.pool._probe_later_masses)
    print(f"\n[Gate 1] CPU bit-exactness check (patched vs unpatched): max_logit_diff = {max_diff:.8f} (later passes captured: {n_later_cpu})", flush=True)
    assert max_diff == 0.0, f"Probe altered forward logits! max_diff={max_diff}"
    assert n_later_cpu > 0, "Probe captured 0 later passes!"
    if hasattr(m_cpu.pool, "tiers") and hasattr(m_cpu.pool.tiers, "ram"):
        m_cpu.pool.tiers.ram.clear()
    m_cpu.pool._sites = []
    del m_cpu
    gc.collect()

    loaded = load_any(CKPT_P1, "cuda", read_only=True)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    model.eval()
    pool = model.pool
    E_tot = pool.router_rows()
    print(f"Loaded CUDA checkpoint: {CKPT_P1}", flush=True)
    print(f"  resident={pool.resident}, E={E_tot}, newborns={int(nb_mask.sum())}, classA_shallow={int(class_a_mask.sum())}", flush=True)

    # 2. Run probe across all 72 chunks in eval() (deterministic halting up to max_steps=24, read-only)
    KS = [32, 48, 64, 96, 128]
    first_asked_list = []
    p1_captured_by_k = {k: [] for k in KS}
    union_top32_across_passes = []
    union_any_across_passes = []

    missed_per_pass_all = []                  # original resident_probe definition (K=32, unweighted per pass)
    missed_by_k_pass = {k: [] for k in KS}    # unweighted per pass for counterfactual K
    missed_mass_num_by_k = {k: 0.0 for k in KS}
    later_mass_den = 0.0

    nb_missed_mass_32 = 0.0
    nb_total_later_mass = 0.0

    per_depth_missed32 = defaultdict(list)
    per_depth_missed64 = defaultdict(list)
    per_depth_jacc32 = defaultdict(list)
    per_depth_active_toks = defaultdict(list)

    per_lane_missed32_weighted_num = defaultdict(float)
    per_lane_missed32_weighted_den = defaultdict(float)
    per_lane_asked = defaultdict(list)

    expert_clipped_mass = torch.zeros(E_tot, dtype=torch.float64)

    with torch.no_grad():
        for idx_c, (lane, seq_ids) in enumerate(chunks):
            x = seq_ids.unsqueeze(0).to("cuda")
            pool._probe_p1_mass = None
            pool._probe_later_masses = []
            pool._probe_pass_idx = 0

            _ = model(x)

            m1 = pool._probe_p1_mass
            if m1 is None:
                continue
            p1_tot = float(m1.sum().clamp_min(1e-9))
            n_asked = int((m1 > 0).sum().item())
            first_asked_list.append(n_asked)
            per_lane_asked[lane].append(n_asked)

            order1 = torch.argsort(m1, descending=True)
            topk_sets = {}
            topk_masks = {}
            for k in KS:
                kk = min(k, int((m1 > 0).sum().item()))
                chosen = order1[:kk]
                mask = torch.zeros_like(m1, dtype=torch.bool)
                if kk > 0:
                    mask[chosen] = True
                topk_masks[k] = mask
                topk_sets[k] = set(chosen.tolist())
                p1_captured_by_k[k].append(float(m1[mask].sum().item()) / p1_tot)

            # Verify topk_sets[32] matches actual pool._admitted!
            actual_adm = set(pool._admitted)
            if idx_c == 0:
                print(f"[Gate 2] Pass-1 top-32 == pool._admitted check: match={topk_sets[32] == actual_adm} (len={len(actual_adm)})", flush=True)

            adm_mask_32 = torch.zeros_like(m1, dtype=torch.bool)
            adm_mask_32[list(actual_adm)] = True
            topk_masks[32] = adm_mask_32
            topk_sets[32] = actual_adm

            union_32 = set(actual_adm)
            any_mask = (m1 > 0).clone()

            for d_pass, md in pool._probe_later_masses:
                md_tot = float(md.sum().item())
                if md_tot <= 1e-9:
                    continue
                # Since each active token's softmax top-k sums to ~its top-k prob (~0.8-1.0),
                # md_tot / (p1_tot / 2048) approximates active tokens at depth d_pass!
                approx_toks = md_tot / max(p1_tot / 2048.0, 1e-6)
                per_depth_active_toks[d_pass].append(approx_toks)

                later_mass_den += md_tot
                per_lane_missed32_weighted_den[lane] += md_tot

                for k in KS:
                    miss_m = float(md[~topk_masks[k]].sum().item())
                    r_miss = miss_m / md_tot
                    missed_by_k_pass[k].append(r_miss)
                    missed_mass_num_by_k[k] += miss_m
                    if k == 32:
                        missed_per_pass_all.append(r_miss)
                        per_depth_missed32[d_pass].append(r_miss)
                        per_lane_missed32_weighted_num[lane] += miss_m
                    elif k == 64:
                        per_depth_missed64[d_pass].append(r_miss)

                # Clipped mass per expert & newborn share
                outside32 = ~adm_mask_32
                expert_clipped_mass += md.double() * outside32.double()
                nb_total_later_mass += float(md[nb_mask].sum().item())
                nb_missed_mass_32 += float(md[nb_mask & outside32].sum().item())

                # Top-32 Jaccard vs Pass 1
                kk_d = min(32, int((md > 0).sum().item()))
                set_d = set(torch.argsort(md, descending=True)[:kk_d].tolist())
                union_32 |= set_d
                any_mask |= (md > 0)
                inter = len(actual_adm & set_d)
                uni = len(actual_adm | set_d)
                if uni > 0:
                    per_depth_jacc32[d_pass].append(inter / uni)

            union_top32_across_passes.append(len(union_32))
            union_any_across_passes.append(int(any_mask.sum().item()))

    # Also run a quick 18-chunk check in model.train() (Poisson depth, still torch.no_grad() so 100% read-only!)
    model.train()
    torch.manual_seed(42)
    train_mode_missed = []
    train_mode_asked = []
    with torch.no_grad():
        for lane, seq_ids in chunks[::4]:
            x = seq_ids.unsqueeze(0).to("cuda")
            pool._probe_p1_mass = None
            pool._probe_later_masses = []
            pool._probe_pass_idx = 0
            _ = model(x)
            m1 = pool._probe_p1_mass
            if m1 is None:
                continue
            train_mode_asked.append(int((m1 > 0).sum().item()))
            adm_mask = torch.zeros_like(m1, dtype=torch.bool)
            adm_mask[list(pool._admitted)] = True
            for _, md in pool._probe_later_masses:
                tot = float(md.sum().item())
                if tot > 1e-9:
                    train_mode_missed.append(float(md[~adm_mask].sum().item()) / tot)

    # Restore class methods & clean RAM/VRAM
    PagedPool.admitting = orig_admitting
    PagedPool.admit = orig_admit
    if hasattr(pool, "tiers") and hasattr(pool.tiers, "ram"):
        pool.tiers.ram.clear()
    pool._sites = []
    del model, pool
    gc.collect()
    torch.cuda.empty_cache()

    elapsed = time.time() - t0

    # Assemble summary
    depth_table = {}
    for d in sorted(per_depth_missed32.keys()):
        depth_table[str(d)] = {
            "n_chunks_active": len(per_depth_missed32[d]),
            "approx_active_tokens": round(float(np.mean(per_depth_active_toks[d])), 1),
            "missed_ratio_k32_mean": round(float(np.mean(per_depth_missed32[d])), 4),
            "missed_ratio_k64_mean": round(float(np.mean(per_depth_missed64[d])), 4),
            "top32_jaccard_vs_pass1": round(float(np.mean(per_depth_jacc32[d])), 4),
        }

    lane_table = {}
    for l in sorted(per_lane_missed32_weighted_den.keys()):
        den = per_lane_missed32_weighted_den[l]
        lane_table[l] = {
            "first_pass_asked_mean": round(float(np.mean(per_lane_asked[l])), 1),
            "missed_ratio_weighted": round(per_lane_missed32_weighted_num[l] / max(den, 1e-9), 4),
        }

    # Top clipped experts
    top_clip_idx = torch.argsort(expert_clipped_mass, descending=True)[:10].tolist()
    top_clipped = []
    for idx_e in top_clip_idx:
        top_clipped.append({
            "pos": int(idx_e),
            "uid": int(man["telemetry"]["uid"][idx_e]),
            "born": int(born[idx_e]),
            "is_r4_newborn": bool(born[idx_e] > 2690000),
            "recent_pct": round(float(recents[idx_e]), 2),
            "abs_gate": round(float(gates[idx_e]), 4),
            "share_of_all_clipped_mass": round(float(expert_clipped_mass[idx_e].item() / max(missed_mass_num_by_k[32], 1e-9)), 4),
        })

    summary = {
        "checkpoint": CKPT_P1,
        "elapsed_s": round(elapsed, 2),
        "n_chunks": len(first_asked_list),
        "seq_len": 2048,
        "total_experts": E_tot,
        "resident": 32,
        "bit_exact_max_logit_diff": max_diff,
        "first_pass_asked": stat_dict(first_asked_list, 1),
        "union_any_asked_all_passes": stat_dict(union_any_across_passes, 1),
        "union_per_pass_top32_all_passes": stat_dict(union_top32_across_passes, 1),
        "pass1_captured_mass_by_K": {str(k): round(float(np.mean(p1_captured_by_k[k])), 4) for k in KS},
        "missed_ratio_unweighted_per_pass_by_K": {str(k): stat_dict(missed_by_k_pass[k], 4) for k in KS},
        "missed_ratio_token_weighted_by_K": {str(k): round(missed_mass_num_by_k[k] / max(later_mass_den, 1e-9), 4) for k in KS},
        "train_mode_check_18chunks": {
            "first_pass_asked_mean": round(float(np.mean(train_mode_asked)), 1),
            "missed_ratio_unweighted_mean": round(float(np.mean(train_mode_missed)), 4),
            "n_later_passes": len(train_mode_missed),
        },
        "newborns_later_pass_starvation": {
            "newborns_share_of_later_mass": round(nb_total_later_mass / max(later_mass_den, 1e-9), 4),
            "newborns_missed_ratio_at_32": round(nb_missed_mass_32 / max(nb_total_later_mass, 1e-9), 4),
        },
        "depth_profile_eval": depth_table,
        "per_lane_missed_weighted_k32": lane_table,
        "top_10_clipped_experts": top_clipped,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== PROBE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
