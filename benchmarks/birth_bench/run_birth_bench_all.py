#!/usr/bin/env python3
"""
run_birth_bench_all.py — Väntar in Prune-Bench (PID 1960: arm7 + final_exam_eval.py)
och kör sedan samtliga 7 Fas 1-armar i den tvådelade Birth-Bench (Alternativ B: 12k + 9k steg):
  - Arm 0: arm0_fork_v14          (Baslinje: 16 föräldrar, ej energi-reskalad, orth=0.60, gate_p=0.0, floor=0.0)
  - Arm 1: arm1_B1_energy_rescale (Byggsten B1: + Energi-reskalning av w1/w2)
  - Arm 2: arm2_B2_recomb4        (Byggsten B2: 4 föräldrar / 512 samtränade enheter per förälder)
  - Arm 3: arm3_C1_orth_high085   (Byggsten C1: Högre ortogonal nisch-vinkel 0.85)
  - Arm 4: arm4_C2_orth_low030    (Byggsten C2: Lägre ortogonal nisch-vinkel 0.30)
  - Arm 5: arm5_D1_parent_gate015 (Byggsten D1: Ärvd föräldra-gate 0.15, utan route_floor)
  - Arm 6: arm6_D2_route_floor    (Byggsten D2: Ärvd föräldra-gate 0.15 + route_floor 0.1 under 4,500 steg)
och avslutar med final_exam_eval_birth.py.
"""
import json, os, re, shutil, subprocess, sys, time

BASE = "/opt/mini-agi/r3_birth_bench"
PY = "python3"
WATCH_PID = int(sys.argv[1]) if len(sys.argv) > 1 else 1960
LOG = f"{BASE}/birth_bench.log"

PART1_CHARS = "24576000"   # 12,000 steg -> 8 födslar (481 -> 489)
PART2_CHARS = "18432000"   #  9,000 steg -> 0 födslar, >5,300 steg som 100% vuxna utan stödhjul

ARMS = [
    ("arm0_fork_v14",          ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "0", "--birth-orth-weight", "0.60", "--birth-gate-parents", "0.0",  "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm1_B1_energy_rescale", ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "1", "--birth-orth-weight", "0.60", "--birth-gate-parents", "0.0",  "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm2_B2_recomb4",        ["--birth-mode", "fork_v14", "--birth-recombine", "4",  "--birth-energy-rescale", "0", "--birth-orth-weight", "0.60", "--birth-gate-parents", "0.0",  "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm3_C1_orth_high085",   ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "0", "--birth-orth-weight", "0.85", "--birth-gate-parents", "0.0",  "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm4_C2_orth_low030",    ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "0", "--birth-orth-weight", "0.30", "--birth-gate-parents", "0.0",  "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm5_D1_parent_gate015", ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "0", "--birth-orth-weight", "0.60", "--birth-gate-parents", "0.15", "--route-floor", "0.0", "--route-bias", "0.0"]),
    ("arm6_D2_route_floor",    ["--birth-mode", "fork_v14", "--birth-recombine", "16", "--birth-energy-rescale", "0", "--birth-orth-weight", "0.60", "--birth-gate-parents", "0.15", "--route-floor", "0.1", "--route-bias", "2e-4"]),
]

def log(m):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def ensure_writable(path):
    if os.path.exists(path):
        subprocess.run(["chmod", "-R", "u+w", path], check=False)

def set_config_k(cfg_path, k_val):
    txt = open(cfg_path).read()
    txt = re.sub(r"^(\s*k:\s*)\d+", rf"\g<1>{k_val}", txt, flags=re.M)
    open(cfg_path, "w").write(txt)

def run_two_part_arm(name, extra_flags):
    d = f"{BASE}/{name}"
    wdir = f"{d}/weights"
    snap1 = f"{d}/weights_after_part1_8births"
    snap2 = f"{d}/weights_after_part2_adult"
    cfg_path = f"{d}/repo/config.yaml"

    if os.path.exists(f"{snap2}/manifest.json"):
        log(f"SKIP {name}: redan helt klar ({snap2} finns)!")
        return

    # Om Del 1 inte är klar än, säkerställ färsk kopia av base_weights_481
    if not os.path.exists(f"{snap1}/manifest.json"):
        if not os.path.exists(f"{wdir}/manifest.json") or int(json.load(open(f"{wdir}/manifest.json")).get("step", 0)) != 1431841:
            log(f"Förbereder startvikter (481 exp) för {name} från base_weights_481 ...")
            if os.path.exists(wdir):
                ensure_writable(wdir)
                shutil.rmtree(wdir)
            shutil.copytree(f"{BASE}/base_weights_481", wdir)
        ensure_writable(wdir)
        set_config_k(cfg_path, 1)

        cmd1 = [
            PY, "-u", "train.py", "--device", "cuda", "read", "/opt/mini-agi/runda3_train",
            "--held-out", "/opt/mini-agi/runda3_cl_val", "--weights", wdir,
            "--ram-capacity", "512", "--save", "--save-every", "15", "--sample-every", "15",
            "--lane-schedule", "equal", "--grow-every", "3072000", "--grow-k", "1",
            "--max-disk-gb", "20.0", "--max-chars", PART1_CHARS,
            "--birth-trial-steps", "4500"
        ] + extra_flags

        log(f"=== STARTAR {name} DEL 1 (Födelsefas: 12,000 steg / 8 födslar, flags={extra_flags}) ===")
        t0 = time.time()
        os.makedirs(f"{d}/repo/runs", exist_ok=True)
        with open(f"{d}/repo/runs/train_part1.log", "w") as out:
            p1 = subprocess.run(cmd1, cwd=f"{d}/repo", stdout=out, stderr=subprocess.STDOUT)
        el1 = (time.time() - t0) / 60.0
        log(f"=== KLAR {name} DEL 1 på {el1:.1f} min (exit={p1.returncode}) ===")
        if p1.returncode != 0:
            log(f"FEL i {name} DEL 1 (exit={p1.returncode}) — går vidare till nästa arm.")
            return
        if os.path.exists(snap1):
            ensure_writable(snap1)
            shutil.rmtree(snap1)
        shutil.copytree(wdir, snap1)
        ensure_writable(snap1)
        log(f"Fryst kopia efter Del 1 sparad: {snap1}")

    # Del 2: Inväxnings- & Examensfas (--grow-k 0)
    ensure_writable(wdir)
    set_config_k(cfg_path, 0)
    cmd2 = [
        PY, "-u", "train.py", "--device", "cuda", "read", "/opt/mini-agi/runda3_train",
        "--held-out", "/opt/mini-agi/runda3_cl_val", "--weights", wdir,
        "--ram-capacity", "512", "--save", "--save-every", "15", "--sample-every", "15",
        "--lane-schedule", "equal", "--grow-k", "0",
        "--max-disk-gb", "20.0", "--max-chars", PART2_CHARS,
        "--birth-trial-steps", "4500"
    ] + extra_flags

    log(f"=== STARTAR {name} DEL 2 (Inväxnings- & Examensfas: 9,000 steg, k=0) ===")
    t1 = time.time()
    with open(f"{d}/repo/runs/train_part2.log", "w") as out:
        p2 = subprocess.run(cmd2, cwd=f"{d}/repo", stdout=out, stderr=subprocess.STDOUT)
    el2 = (time.time() - t1) / 60.0
    log(f"=== KLAR {name} DEL 2 på {el2:.1f} min (exit={p2.returncode}) ===")
    if p2.returncode == 0:
        if os.path.exists(snap2):
            ensure_writable(snap2)
            shutil.rmtree(snap2)
        shutil.copytree(wdir, snap2)
        ensure_writable(snap2)
        log(f"Fryst slutkopia efter Del 2 sparad: {snap2}")

def main():
    log(f"run_birth_bench_all.py startad — väntar på Prune-Bench PID {WATCH_PID} ...")
    while alive(WATCH_PID):
        time.sleep(30)
    log(f"PID {WATCH_PID} är i mål! Startar hela 7-armssviten i Birth-Bench (Arm 0..6).")
    for name, flags in ARMS:
        run_two_part_arm(name, flags)
    log("Kör final_exam_eval_birth.py över samtliga 7 Birth-Bench-armar ...")
    with open(f"{BASE}/final_exam_birth.log", "w") as out:
        p = subprocess.run([PY, "-u", f"{BASE}/final_exam_eval_birth.py"], cwd=BASE, stdout=out, stderr=subprocess.STDOUT)
    log(f"final_exam_eval_birth.py klar (exit={p.returncode})! Hela Birth-Bench (7 armar) är i mål.")

if __name__ == "__main__":
    main()
