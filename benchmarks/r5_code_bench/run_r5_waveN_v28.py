#!/usr/bin/env python3
"""
Wave N (Runda 5 Code Bench, repo_v28) — Automatisering av Etapp 1 på Labb.
Kör n0_baseline_r5 (m5_router_nullspace35 på färska 720-vikter från Woody + låsta R5-korpusen)
följt automatiskt av n1_pid_balancer, n2_chunk4096, n3_ctx16k och n4_loop_step_mod.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

BASE = os.environ.get("VITTRA_R5_BENCH_DIR", "r5_code_bench")
REPO_SRC = f"{BASE}/repo_v28"
BASE_W = f"{BASE}/base_weights_r4_fresh_720"
R5_TRN = os.environ.get("VITTRA_R5_TRAIN_DIR", f"{BASE}/r5_train_shards")
R5_VAL = os.environ.get("VITTRA_R5_VAL_DIR", f"{BASE}/runda5_cl_val")
PY = os.environ.get("VITTRA_PYTHON", sys.executable)

LOG = f"{BASE}/r5_waveN_v28.log"
RESULTS_JSON = f"{BASE}/stageN_waveN_v28_results.json"
MARKER = f"{BASE}/stageN_waveN_v28_COMPLETE.marker"
LOCK = f"{BASE}/run_r5_waveN_v28.lock"

CHARS_TARGET = 36_864_000  # ~11-12h per arm på Labb (samma budget som Wave M)

_base_man = json.load(open(f"{BASE_W}/manifest.json"))
START_EXP = int(_base_man["n_experts"])
MAX_EXP = START_EXP + 8  # 720 -> 728 (+8 nya R5-experter)

ARMS = [
    {
        "name": "n0_baseline_r5",
        "desc": "Baslinje R5: låsta m5_router_nullspace35 (ctx=8192, chunk=2048, ga=2)",
        "chunk": 2048,
        "grad_accum": 2,
        "context_end": 8192,
        "router_pid_ki": 0.0,
        "loop_step_mod": 0,
    },
    {
        "name": "n1_pid_balancer",
        "desc": "PID-Balancer (arXiv:2611.09252): ren integral-kontroller K_I=0.05 på router-bias",
        "chunk": 2048,
        "grad_accum": 2,
        "context_end": 8192,
        "router_pid_ki": 0.05,
        "loop_step_mod": 0,
    },
    {
        "name": "n2_chunk4096",
        "desc": "Dubbel chunk (4096) med matchad tokenbudget (grad_accum=1)",
        "chunk": 4096,
        "grad_accum": 1,
        "context_end": 8192,
        "router_pid_ki": 0.0,
        "loop_step_mod": 0,
    },
    {
        "name": "n3_ctx16k",
        "desc": "16k kontext-probe (context_end=16384) på R5-korpusen",
        "chunk": 2048,
        "grad_accum": 2,
        "context_end": 16384,
        "router_pid_ki": 0.0,
        "loop_step_mod": 0,
    },
    {
        "name": "n4_loop_step_mod",
        "desc": "LoopFormer-inspirerad noll-initierad stegmodulering i recur",
        "chunk": 2048,
        "grad_accum": 2,
        "context_end": 8192,
        "router_pid_ki": 0.0,
        "loop_step_mod": 1,
    },
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_final_metrics(arm_dir: str) -> dict:
    out = {}
    tlog = os.path.join(arm_dir, "train.log")
    if os.path.exists(tlog):
        txt = open(tlog, encoding="utf-8", errors="replace").read()
        m_after = re.search(r"after:\s+([\d\.]+)\s+\+/-([\d\.]+)", txt)
        if m_after:
            out["after_ho"] = float(m_after.group(1))
            out["after_se"] = float(m_after.group(2))
        m_mean = re.search(r"mean loss over the files:\s+([\d\.]+)", txt)
        if m_mean:
            out["mean_train_loss"] = float(m_mean.group(1))
        m_cps = re.findall(r"reading\s+([\d,]+)\s+char/s", txt)
        if m_cps:
            out["last_cps"] = int(m_cps[-1].replace(",", ""))
    man_p = os.path.join(arm_dir, "weights_frozen", "manifest.json")
    if os.path.exists(man_p):
        m = json.load(open(man_p))
        out["step"] = m.get("step")
        out["n_experts"] = m.get("n_experts")
        out["read_chars"] = m.get("read_chars")
        out["context_now"] = m.get("context_now")
    # Parse last block from samples.txt for comp19 (exkl huset-r5)
    sp = os.path.join(arm_dir, "repo", "runs", "samples.txt")
    if os.path.exists(sp):
        stxt = open(sp, encoding="utf-8", errors="replace").read()
        hdrs = re.findall(r"^={78}\n(step [\d,]+.*?)\n={78}$", stxt, re.M | re.S)
        if hdrs:
            lanes = {}
            for line in hdrs[-1].splitlines():
                if line.startswith("  ") and "-r5" in line:
                    for lm in re.finditer(r"([a-z0-9-]+-r5)\s+([\d\.]+)", line):
                        lanes[lm.group(1)] = float(lm.group(2))
            if lanes:
                comp = [v for k, v in lanes.items() if not k.startswith("huset")]
                out["r5_comp19"] = round(sum(comp) / len(comp), 5) if comp else None
                out["r5_all20"] = round(sum(lanes.values()) / len(lanes), 5)
                out["n_lanes"] = len(lanes)
    # Parse loop_meter summary if present
    lm_json = os.path.join(arm_dir, "loop_meter", "summary.json")
    if os.path.exists(lm_json):
        try:
            lmd = json.load(open(lm_json))
            out["loop_meter"] = lmd
        except Exception:
            pass
    return out


def run_arm(arm: dict, results: dict) -> None:
    name = arm["name"]
    arm_dir = os.path.join(BASE, name)
    r_dir = os.path.join(arm_dir, "repo")
    w_dir = os.path.join(arm_dir, "weights")
    wf_dir = os.path.join(arm_dir, "weights_frozen")

    if name in results and results[name].get("status") == "done":
        log(f"[{name}] Already completed — skipping.")
        return

    os.makedirs(arm_dir, exist_ok=True)
    if not os.path.exists(r_dir):
        log(f"[{name}] Cloning repo_v28 -> {r_dir}")
        shutil.copytree(REPO_SRC, r_dir)
    if not os.path.exists(w_dir):
        log(f"[{name}] Cloning base_weights_r4_fresh_720 -> {w_dir} (+ chmod u+w)")
        shutil.copytree(BASE_W, w_dir)
        for root, dirs, files in os.walk(w_dir):
            os.chmod(root, 0o755)
            for fn in files:
                os.chmod(os.path.join(root, fn), 0o644)

    os.makedirs(os.path.join(r_dir, "runs"), exist_ok=True)
    cmd = [
        PY, "-u", "train.py", "--device", "cuda", "read", R5_TRN,
        "--held-out", R5_VAL,
        "--weights", w_dir,
        "--max-chars", str(CHARS_TARGET),
        "--chunk", str(arm["chunk"]),
        "--grad-accum", str(arm["grad_accum"]),
        "--ram-capacity", "512",
        "--save", "--save-every", "20", "--sample-every", "20",
        "--lane-schedule", "equal",
        "--shuffle-seed", "0",
        "--passage", "24576",
        "--passage-joint", "0",
        "--plasticity-fresh", "1",
        "--context-end", str(arm["context_end"]),
        "--context-step", "1",
        "--context-grow-every", "16384",
        "--context-gain-min", "-1.0",
        "--resident", "32",
        "--grow-every", "1536000",
        "--grow-k", "1",
        "--max-experts", str(MAX_EXP),
        "--max-disk-gb", "25.0",
        "--prune-policy", "live",
        "--ceiling-turn-mod", "1",
        "--maturation-after-steps", "12000",
        "--birth-trial-steps", "4500",
        "--birth-mode", "guild_voice",
        "--birth-guild-k", "24",
        "--birth-recombine", "4",
        "--birth-orth-weight", "0.3",
        "--birth-orphan-guided", "0",
        "--birth-drop-ratio", "0.0",
        "--birth-drop-protected", "0",
        "--birth-router-jitter", "0.35",
        "--birth-energy-rescale", "1",
        "--birth-gate-parents", "0.0",
        "--router-pid-ki", str(arm["router_pid_ki"]),
        "--loop-step-mod", str(arm["loop_step_mod"]),
        "--loop-practice-every", "16",
        "--loop-practice-lambda", "0.35",
        "--loop-practice-reps", "6",
        "--loop-practice-adaptive", "1",
        "--skip-train-halt-sync", "1",
    ]

    log(f"[{name}] STARTING TRAIN ({arm['desc']})")
    t0 = time.time()
    tlog_p = os.path.join(arm_dir, "train.log")
    with open(tlog_p, "w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
    elapsed_m = (time.time() - t0) / 60.0
    log(f"[{name}] Train exited rc={rc} in {elapsed_m:.1f} min ({elapsed_m/60:.2f} h)")

    if rc != 0:
        results[name] = {"status": "failed", "rc": rc, "elapsed_min": round(elapsed_m, 1)}
        json.dump(results, open(RESULTS_JSON, "w"), indent=2)
        return

    # Freeze final weights
    if os.path.exists(wf_dir):
        shutil.rmtree(wf_dir)
    shutil.copytree(w_dir, wf_dir)
    for root, dirs, files in os.walk(wf_dir):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o444)
        os.chmod(root, 0o555)
    log(f"[{name}] Frozen final weights -> {wf_dir}")

    # Run loop_meter if present
    lm_script = os.path.join(r_dir, "tools", "loop_meter.py")
    lm_out = os.path.join(arm_dir, "loop_meter")
    if os.path.exists(lm_script):
        log(f"[{name}] Running tools/loop_meter.py -> {lm_out}")
        t_lm = time.time()
        subprocess.run(
            [PY, "-u", lm_script, "--weights", wf_dir, "--out", lm_out, "--device", "cuda"],
            cwd=r_dir, stdout=open(os.path.join(arm_dir, "loop_meter.log"), "w"), stderr=subprocess.STDOUT
        )
        log(f"[{name}] loop_meter.py finished in {time.time()-t_lm:.1f}s")

    metrics = parse_final_metrics(arm_dir)
    results[name] = {
        "status": "done",
        "elapsed_min": round(elapsed_m, 1),
        "spec": arm,
        "metrics": metrics,
    }
    json.dump(results, open(RESULTS_JSON, "w"), indent=2)
    log(f"[{name}] DONE! metrics={metrics}")


def main() -> None:
    if os.path.exists(LOCK):
        old_pid = open(LOCK).read().strip()
        if old_pid and os.path.exists(f"/proc/{old_pid}"):
            print(f"Already running (PID {old_pid})", file=sys.stderr)
            sys.exit(1)
    open(LOCK, "w").write(str(os.getpid()))

    results = json.load(open(RESULTS_JSON)) if os.path.exists(RESULTS_JSON) else {}
    log("==========================================================================")
    log(f"STARTAR WAVE N (R5 Code Bench, repo_v28) — {len(ARMS)} armar i sekvens")
    log(f"Basvikter: {BASE_W} ({START_EXP} -> {MAX_EXP} exp) | Korpus: {R5_TRN}")
    log("==========================================================================")

    for arm in ARMS:
        try:
            run_arm(arm, results)
        except Exception as e:
            log(f"[{arm['name']}] EXCEPTION: {e}")
            results[arm["name"]] = {"status": "error", "error": str(e)}
            json.dump(results, open(RESULTS_JSON, "w"), indent=2)

    ok = [a["name"] for a in ARMS if results.get(a["name"], {}).get("status") == "done"]
    failed = [a["name"] for a in ARMS if a["name"] not in ok]
    log(f"WAVE N KLAR: ok={ok}, failed={failed}")
    open(MARKER, "w").write(json.dumps({"ok": ok, "failed": failed, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=2))
    try:
        os.remove(LOCK)
    except OSError:
        pass


if __name__ == "__main__":
    main()
