#!/usr/bin/env python3
"""Wave P (repo_v30): 2x2 Sparrow x Polar Express factorial on locked o4_BC@12k R5 recipe."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("VITTRA_R5_BENCH_DIR", "r5_code_bench"))
ARM_ROOT = ROOT
REPO = ROOT / "repo_v30"
BASE_W = ROOT / "base_weights_r4_fresh_720"
TRAIN_SHARDS = ROOT / "r5_train_shards"
VAL_DIR = Path(os.environ.get("VITTRA_R5_VAL_DIR", str(ROOT / "runda5_cl_val")))
PY = os.environ.get("VITTRA_PYTHON", sys.executable)
RESULTS_PATH = ROOT / "stageP_waveP_v30_results.json"

ARMS = [
    {
        "name": "p0_muon_ns5",
        "desc": "Control (0,0): Muon + NS5 on locked o4_BC@12k",
        "sparrow_gate_value": 0, "muon_polar": "ns5",
    },
    {
        "name": "p1_sparrow_ns5",
        "desc": "Sparrow only (1,0): Sparrow gate_value (w1/w3) + NS5 on o4_BC@12k",
        "sparrow_gate_value": 1, "muon_polar": "ns5",
    },
    {
        "name": "p2_muon_polarexpress",
        "desc": "Polar Express only (0,1): Muon + Polar Express (5 steps) on o4_BC@12k",
        "sparrow_gate_value": 0, "muon_polar": "polarexpress",
    },
    {
        "name": "p3_sparrow_polarexpress",
        "desc": "Synergy (1,1): Sparrow gate_value (w1/w3) + Polar Express on o4_BC@12k",
        "sparrow_gate_value": 1, "muon_polar": "polarexpress",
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


def main() -> int:
    ARM_ROOT.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}

    for spec in ARMS:
        name = spec["name"]
        if name in results and results[name].get("status") == "done":
            log(f"[{name}] Already done — skipping.")
            continue

        arm_dir = ARM_ROOT / name
        if arm_dir.exists():
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(parents=True)
        log(f"[{name}] Cloning repo_v30 + base_weights_r4_fresh_720 into {arm_dir}...")
        shutil.copytree(REPO, arm_dir / "repo")
        shutil.copytree(BASE_W, arm_dir / "weights")
        subprocess.run(["chmod", "-R", "u+w", str(arm_dir / "weights")], check=True)

        cmd = [
            PY, "-u", "train.py", "--device", "cuda", "read", str(TRAIN_SHARDS),
            "--held-out", str(VAL_DIR),
            "--weights", str(arm_dir / "weights"),
            "--max-chars", "36864000",
            "--chunk", "4096",
            "--grad-accum", "1",
            "--ram-capacity", "512",
            "--save", "--save-every", "20", "--sample-every", "20",
            "--lane-schedule", "equal", "--shuffle-seed", "0",
            "--passage", "24576", "--passage-joint", "0", "--plasticity-fresh", "1",
            "--context-end", "12288",
            "--context-step", "1", "--context-grow-every", "16384", "--context-gain-min", "-1.0",
            "--resident", "32", "--grow-every", "1536000", "--grow-k", "1",
            "--max-experts", "728", "--max-disk-gb", "25.0",
            "--prune-policy", "live", "--ceiling-turn-mod", "1",
            "--maturation-after-steps", "6000",
            "--birth-trial-steps", "2250",
            "--birth-mode", "guild_voice", "--birth-guild-k", "24", "--birth-recombine", "4",
            "--birth-orth-weight", "0.3", "--birth-orphan-guided", "0",
            "--birth-drop-ratio", "0.0", "--birth-drop-protected", "0",
            "--birth-router-jitter", "0.35", "--birth-energy-rescale", "1", "--birth-gate-parents", "0.0",
            "--router-pid-ki", "0.0",
            "--loop-step-mod", "0",
            "--loop-practice-every", "16", "--loop-practice-lambda", "0.35",
            "--loop-practice-reps", "6", "--loop-practice-adaptive", "1",
            "--skip-train-halt-sync", "1",
            "--sparrow-gate-value", str(spec["sparrow_gate_value"]),
            "--muon-polar", str(spec["muon_polar"]),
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

    log("=== WAVE P (SPARROW 2x2) ALL DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
