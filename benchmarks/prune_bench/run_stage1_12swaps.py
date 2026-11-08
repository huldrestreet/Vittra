#!/usr/bin/env python3
"""
run_stage1_12swaps.py — Orkestrerar Etapp 1 (18,000 steg = 36,864,000 tecken = 12 utbyten/arm)
sekventiellt för Arm 0 (recent), Arm 1 (queue) och Arm 2 (live) på labbet (RTX 3060),
fryser kopia av 12-swap-vikterna för varje arm, och kör en parad Per-Lane-utvärdering
över samtliga 12 lanes i det nyrensade runda3_cl_val!
"""
import json, os, shutil, subprocess, sys, time
import numpy as np

BASE = "/opt/mini-agi/r3_prune_bench"
PY = "python3"
TRAIN_DATA = "/opt/mini-agi/runda3_train"
VAL_DATA = "/opt/mini-agi/runda3_cl_val"
LOG = f"{BASE}/stage1_orchestrator.log"

ARMS = [
    ("arm0_recent", "recent"),
    ("arm1_queue", "queue"),
    ("arm2_live", "live"),
    ("arm3_upstream", "staleness"),
]

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def run_arm(arm_name, policy):
    arm_dir = f"{BASE}/{arm_name}"
    repo_dir = f"{arm_dir}/repo"
    w_dir = f"{arm_dir}/weights"
    snap12_dir = f"{arm_dir}/weights_after_12_swaps"

    if os.path.exists(snap12_dir) and os.path.exists(f"{snap12_dir}/manifest.json"):
        log(f"SKIP {arm_name}: {snap12_dir} finns redan!")
        return

    cmd = [
        PY, "-u", "train.py",
        "--device", "cuda",
        "read", TRAIN_DATA,
        "--held-out", VAL_DATA,
        "--weights", w_dir,
        "--ram-capacity", "512",
        "--save",
        "--save-every", "15",
        "--sample-every", "15",
        "--lane-schedule", "equal",
        "--grow-every", "3072000",
        "--ceiling-turn-mod", "1",
        "--max-chars", "36864000",
        "--prune-policy", policy,
        "--prune-queue-file", f"{repo_dir}/prune_queue_arm1.json",
        "--prune-log-file", f"{repo_dir}/runs/prune_decisions.jsonl",
    ]
    log(f"=== STARTAR {arm_name} (policy={policy}, 18,000 steg, 12 swaps, save-every 15m) ===")
    t0 = time.time()
    with open(f"{repo_dir}/runs/train_stage1.log", "w") as out_f:
        p = subprocess.run(cmd, cwd=repo_dir, stdout=out_f, stderr=subprocess.STDOUT)
    el = (time.time() - t0) / 60.0
    log(f"=== KLAR {arm_name} på {el:.1f} min (exit_code={p.returncode}) ===")
    if p.returncode != 0:
        raise RuntimeError(f"{arm_name} failed with exit code {p.returncode}")

    # Skapa fryst kopia av vikterna efter 12 swaps (så vi kan både utvärdera exakt 12 swaps och fortsätta till 24!)
    if os.path.exists(snap12_dir):
        shutil.rmtree(snap12_dir)
    shutil.copytree(w_dir, snap12_dir)
    log(f"Fryst kopia sparad i {snap12_dir}")

def evaluate_all_arms():
    log("=== STARTAR PARAD SLUTUTVÄRDERING (ETAPP 1: 12 SWAPS) ÖVER ALLA 12 R3-LANES ===")
    sys.path.insert(0, f"{BASE}/repo_template")
    import torch
    from train import build_paged
    from minagi.precision import set_compute_dtype
    from minagi.stream import FolderEvaluator

    device = torch.device("cuda")
    set_compute_dtype("bf16")

    models_dirs = [("base_start_496", f"{BASE}/base_weights_496")] + [
        (arm_name, f"{BASE}/{arm_name}/weights_after_12_swaps") for arm_name, _ in ARMS
    ]
    results = {}
    for label, wdir in models_dirs:
        t0 = time.time()
        model, cfg, pool, man = build_paged(wdir, device, ram_capacity=512, read_only=True)
        ev = FolderEvaluator(model, VAL_DATA, chunk=2048, context=4096, device=device)
        per_lane = {}
        per_block_all = {}
        for ln in sorted(ev.groups.keys()):
            # 16 spread blocks per lane (eller alla om färre)
            texts = ev._texts(ln, 16)
            b_losses = []
            with torch.no_grad():
                for bdata in texts:
                    b_losses.append(float(np.mean(ev.score_block(bdata, ln))))
            per_lane[ln] = round(float(np.mean(b_losses)), 6)
            per_block_all[ln] = [round(x, 6) for x in b_losses]

        comp_lanes = [v for k, v in per_lane.items() if k != "huset-r3"]
        results[label] = {
            "step": man.get("step"),
            "n_experts": man.get("n_experts"),
            "mean_11_competence_lanes": round(float(np.mean(comp_lanes)), 6),
            "mean_all_12_lanes": round(float(np.mean(list(per_lane.values()))), 6),
            "per_lane": per_lane,
            "per_block": per_block_all,
            "eval_time_s": round(time.time() - t0, 1),
        }
        log(f"  Utvärderad {label:16s}: mean_11_comp={results[label]['mean_11_competence_lanes']:.5f} | sv-matte={per_lane.get('sv-matte-r3'):.5f} | en-matte={per_lane.get('en-matte-r3'):.5f} | sv-chatt={per_lane.get('sv-chatt-r3'):.5f}")
        del model, pool, ev
        torch.cuda.empty_cache()

    out_path = f"{BASE}/stage1_12swaps_comparison.json"
    json.dump(results, open(out_path, "w"), indent=2)
    log(f"=== SLUTRAPPORT ETAPP 1 SPARAD I {out_path} ===")

def main():
    log("=== STAGE 1 (12 SWAPS / 18,000 STEG PER ARM) ORKESTRERARE STARTAD ===")
    for arm_name, policy in ARMS:
        run_arm(arm_name, policy)
    evaluate_all_arms()
    log("=== HELA STAGE 1 KLAR! ===")

if __name__ == "__main__":
    main()
