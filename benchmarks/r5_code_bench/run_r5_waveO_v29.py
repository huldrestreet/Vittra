#!/usr/bin/env python3
"""Wave O (repo_v29): Complete 2^3 factorial synergy cube on Labb (all arms matched to 704 experts / 16 prunes).
Waits for any active o1_n2c_mat6000 run to finish before starting o2_AB -> o3_AC -> o4_BC -> o5_ABC.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path(os.environ.get("VITTRA_R5_BENCH_DIR", "r5_code_bench"))
REPO = ROOT / "repo_v29"
BASE_W = ROOT / "base_weights_r4_fresh_720"
TRAIN_SHARDS = ROOT / "r5_train_shards"
VAL_DIR = Path(os.environ.get("VITTRA_R5_VAL_DIR", str(ROOT / "runda5_cl_val")))
PY = os.environ.get("VITTRA_PYTHON", sys.executable)
RESULTS_PATH = ROOT / "stageO_waveO_v29_results.json"

ARMS = [
    {
        "name": "o2_AB_pid_chunk4096",
        "desc": "Synergi AB: PID (K_I=0.05) + Chunk4096 (ga=1, mat=6000, ctx=8192)",
        "chunk": 4096, "grad_accum": 1, "context_end": 8192,
        "router_pid_ki": 0.05, "maturation_after_steps": 6000, "birth_trial_steps": 2250,
    },
    {
        "name": "o3_AC_pid_ctx16k",
        "desc": "Synergi AC: PID (K_I=0.05) + Ctx16k (chunk=2048, ga=2, mat=12000)",
        "chunk": 2048, "grad_accum": 2, "context_end": 16384,
        "router_pid_ki": 0.05, "maturation_after_steps": 12000, "birth_trial_steps": 4500,
    },
    {
        "name": "o4_BC_chunk4096_ctx16k",
        "desc": "Synergi BC: Chunk4096 (ga=1, mat=6000) + Ctx16k (12GB VRAM watch)",
        "chunk": 4096, "grad_accum": 1, "context_end": 16384,
        "router_pid_ki": 0.0, "maturation_after_steps": 6000, "birth_trial_steps": 2250,
    },
    {
        "name": "o5_ABC_all3",
        "desc": "Synergi ABC: PID (0.05) + Chunk4096 (ga=1, mat=6000) + Ctx16k",
        "chunk": 4096, "grad_accum": 1, "context_end": 16384,
        "router_pid_ki": 0.05, "maturation_after_steps": 6000, "birth_trial_steps": 2250,
    },
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] {msg}", flush=True)


def parse_metrics(arm_dir: Path) -> dict:
    ltxt = (arm_dir / "train.log").read_text(encoding="utf-8", errors="replace")
    m_after = re.search(r"after:\s+([\d.]+)\s+\+/-([\d.]+)", ltxt)
    m_mean = re.search(r"mean loss over the files:\s+([\d.]+)", ltxt)
    cps_hits = re.findall(r"reading ([\d,]+) char/s", ltxt)
    vrams = [int(x) for x in re.findall(r"vram (\d+)MB", ltxt)]
    man = json.loads((arm_dir / "weights" / "manifest.json").read_text())

    comp19 = all20 = None
    sp = arm_dir / "repo" / "runs" / "samples.txt"
    if sp.exists():
        stxt = sp.read_text(encoding="utf-8", errors="replace")
        ms = list(re.finditer(r"held-out loss [\d.]+[^\n]*\n\s+([^\n]+)", stxt))
        if ms:
            lanes = {k: float(v) for k, v in re.findall(r"([a-z0-9_-]+)\s+([\d.]+)", ms[-1].group(1))}
            if lanes:
                cvals = [v for k, v in lanes.items() if not k.startswith("huset")]
                comp19 = round(sum(cvals) / len(cvals), 5)
                all20 = round(sum(lanes.values()) / len(lanes), 5)

    return {
        "after_ho": float(m_after.group(1)) if m_after else None,
        "after_se": float(m_after.group(2)) if m_after else None,
        "mean_train_loss": float(m_mean.group(1)) if m_mean else None,
        "last_cps": int(cps_hits[-1].replace(",", "")) if cps_hits else None,
        "max_vram_mb": max(vrams) if vrams else None,
        "step": man.get("step"),
        "n_experts": man.get("n_experts"),
        "read_chars": man.get("read_chars"),
        "context_now": man.get("context_now"),
        "r5_comp19": comp19,
        "r5_all20": all20,
    }


def wait_for_o1_n2c() -> None:
    log("Checking for active o1_n2c_mat6000 process...")
    while True:
        p = subprocess.run(["pgrep", "-f", "o1_n2c_mat6000"], capture_output=True, text=True)
        if p.returncode != 0:
            break
        time.sleep(30)
    log("o1_n2c_mat6000 finished (or not running). Proceeding to Wave O queue!")


def main() -> int:
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    wait_for_o1_n2c()

    # Record o1_n2c_mat6000 if finished and not yet in results
    o1_dir = ROOT / "o1_n2c_mat6000"
    if "o1_n2c_mat6000" not in results and (o1_dir / "train.log").exists():
        m = parse_metrics(o1_dir)
        results["o1_n2c_mat6000"] = {"status": "done" if m["after_ho"] else "incomplete", "metrics": m}
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        log(f"Recorded o1_n2c_mat6000: {m}")

    for spec in ARMS:
        name = spec["name"]
        if name in results and results[name].get("status") == "done":
            log(f"[{name}] Already done — skipping.")
            continue

        arm_dir = ROOT / name
        if arm_dir.exists():
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(parents=True)
        log(f"[{name}] Cloning repo_v29 + base_weights_r4_fresh_720...")
        shutil.copytree(REPO, arm_dir / "repo")
        shutil.copytree(BASE_W, arm_dir / "weights")
        subprocess.run(["chmod", "-R", "u+w", str(arm_dir / "weights")], check=True)

        cmd = [
            PY, "-u", "train.py", "--device", "cuda", "read", str(TRAIN_SHARDS),
            "--held-out", str(VAL_DIR),
            "--weights", str(arm_dir / "weights"),
            "--max-chars", "36864000",
            "--chunk", str(spec["chunk"]),
            "--grad-accum", str(spec["grad_accum"]),
            "--ram-capacity", "512",
            "--save", "--save-every", "20", "--sample-every", "20",
            "--lane-schedule", "equal", "--shuffle-seed", "0",
            "--passage", "24576", "--passage-joint", "0", "--plasticity-fresh", "1",
            "--context-end", str(spec["context_end"]),
            "--context-step", "1", "--context-grow-every", "16384", "--context-gain-min", "-1.0",
            "--resident", "32", "--grow-every", "1536000", "--grow-k", "1",
            "--max-experts", "728", "--max-disk-gb", "25.0",
            "--prune-policy", "live", "--ceiling-turn-mod", "1",
            "--maturation-after-steps", str(spec["maturation_after_steps"]),
            "--birth-trial-steps", str(spec["birth_trial_steps"]),
            "--birth-mode", "guild_voice", "--birth-guild-k", "24", "--birth-recombine", "4",
            "--birth-orth-weight", "0.3", "--birth-orphan-guided", "0",
            "--birth-drop-ratio", "0.0", "--birth-drop-protected", "0",
            "--birth-router-jitter", "0.35", "--birth-energy-rescale", "1", "--birth-gate-parents", "0.0",
            "--router-pid-ki", str(spec["router_pid_ki"]),
            "--loop-step-mod", "0",
            "--loop-practice-every", "16", "--loop-practice-lambda", "0.35",
            "--loop-practice-reps", "6", "--loop-practice-adaptive", "1",
            "--skip-train-halt-sync", "1",
        ]
        log(f"[{name}] STARTING: {spec['desc']}")
        t0 = time.time()
        with (arm_dir / "train.log").open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(arm_dir / "repo"), stdout=lf, stderr=subprocess.STDOUT)
        elapsed_min = round((time.time() - t0) / 60.0, 1)

        if proc.returncode == 0:
            m = parse_metrics(arm_dir)
            results[name] = {"status": "done", "elapsed_min": elapsed_min, "spec": spec, "metrics": m}
            log(f"[{name}] DONE in {elapsed_min}m: {m}")
        else:
            tail = (arm_dir / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
            results[name] = {"status": f"failed_rc_{proc.returncode}", "elapsed_min": elapsed_min, "spec": spec, "tail": tail}
            log(f"[{name}] FAILED rc={proc.returncode} after {elapsed_min}m (continuing queue)")

        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    log("=== WAVE O 2^3 CUBE ALL DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
