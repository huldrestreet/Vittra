#!/usr/bin/env python3
"""
run_r4_stage5_wave4.py - Steg 5 (Vag 4) av Runda 4-kodbanken pa Labbet.
Kontrollarmar och lr-matchad omkorning efter granskningen 2026-11-11 (H29).
Startar nar Steg 4 (run_r4_stage4_wave3.py) har slutat och GPU:n ar ledig.

  1. s5_arm0_v18_control           : repo_v18, alla flaggor av, 3 000 steg pa 32 KB-shards  -> formell replik/kontroll for Steg 4
  2. s5_arm1_128k_control          : repo_v18, 128 KB-shards + --passage 65536, utan Titans  -> kontroll for s4_arm7_titans_mag
  3. s5_arm2_lifecycle_ctrl_lr1    : repo_v18, 18 000 steg livscykel, flaggor av, --lr-reset -> lr-matchad livscykelbaslinje
  4. s5_arm3_lifecycle_lp12_lr1    : som 3 + Loop Practice var 12:e, lambda 0.5, reps 6      -> H29-hypotesen (kostnad ~0.01, inte 0.057)
  5. s5_arm4_lifecycle_orphan_lr1  : som 3 + --birth-orphan-guided 1                         -> DynMoE orphan pa lika takt

Alla livscykelarmar kor --lr-reset (rate x1.000 fran start) sa att regulatorns regimregel inte kan ge armarna olika takt.
Ett fel i en arm stoppar inte de foljande; vikterna ligger kvar och utvardering kan koras om.
"""
import json, os, re, sys, time, traceback, subprocess

BASE = "/opt/mini-agi/r4_code_bench"
sys.path.insert(0, BASE)
import run_r4_stage3_wave2 as s3
import run_r4_stage4_wave3 as s4

REPO_V18 = f"{BASE}/repo_v18"
LOG = f"{BASE}/r4_stage5_wave4.log"
OUT = f"{BASE}/stage5_wave4_results.json"
MARKER = f"{BASE}/stage5_wave4_COMPLETE.marker"
PREV_PID = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# styr de ateranvanda funktionerna till var logg och repo_v18
s3.LOG = LOG; s4.LOG = LOG
s3.REPO_V17 = REPO_V18          # s3.run_arm laser globalen vid anrop -> armarna klonas ur repo_v18


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def gpu_busy():
    out = subprocess.run("ps -eo args | grep -E 'train.py|loop_meter.py|build_paged' | grep -v grep | wc -l", shell=True, capture_output=True, text=True).stdout.strip()
    return int(out or 0) > 0


def rate_report(arm):
    p = f"{BASE}/{arm}/train.log"
    if not os.path.exists(p):
        return {}
    txt = open(p, errors="replace").read()
    start = re.search(r"rate x([\d.]+), floor", txt)
    regimes = re.findall(r"new regime, rate ([\d.]+) -> ([\d.]+)", txt)
    after = re.search(r"after:\s+([\d.]+)", txt)
    return {"rate_at_start": float(start.group(1)) if start else None, "regime_events": regimes,
            "after_30blk_all12": float(after.group(1)) if after else None, "lr_reset_logged": "plasticity RESET" in txt}


LIFE = ["--grow-every", "3072000", "--grow-k", "1", "--max-experts", "485", "--max-disk-gb", "25.0",
        "--prune-policy", "live", "--ceiling-turn-mod", "1", "--maturation-after-steps", "12000",
        "--birth-trial-steps", "4500", "--birth-mode", "fork_v14", "--birth-recombine", "8",
        "--birth-energy-rescale", "1", "--birth-orth-weight", "0.85", "--birth-gate-parents", "0.0", "--lr-reset"]
GROW = {"k": 1, "max_experts": 485}

ARMS = [
    ("s5_arm0_v18_control", lambda: s4.run_arm("s5_arm0_v18_control", s4.TRAIN_DIR_32K, s4.VAL_DIR_32K, [])),
    ("s5_arm1_128k_control", lambda: s4.run_arm("s5_arm1_128k_control", s4.TRAIN_DIR_128K, s4.VAL_DIR_64K, ["--passage", "65536"])),
    ("s5_arm2_lifecycle_ctrl_lr1", lambda: s3.run_arm("s5_arm2_lifecycle_ctrl_lr1", s3.TRAIN_DIR_32K, s3.VAL_DIR_32K, "36864000",
                                                      LIFE + ["--loop-practice-every", "0"], grow_cfg=GROW)),
    ("s5_arm3_lifecycle_lp12_lr1", lambda: s3.run_arm("s5_arm3_lifecycle_lp12_lr1", s3.TRAIN_DIR_32K, s3.VAL_DIR_32K, "36864000",
                                                      LIFE + ["--loop-practice-every", "12", "--loop-practice-lambda", "0.5", "--loop-practice-reps", "6"], grow_cfg=GROW)),
    ("s5_arm4_lifecycle_orphan_lr1", lambda: s3.run_arm("s5_arm4_lifecycle_orphan_lr1", s3.TRAIN_DIR_32K, s3.VAL_DIR_32K, "36864000",
                                                        LIFE + ["--birth-orphan-guided", "1", "--loop-practice-every", "0"], grow_cfg=GROW)),
]


def main():
    if PREV_PID and os.path.exists(f"/proc/{PREV_PID}"):
        log(f"[Steg 5] Vantar pa Steg 4 (PID {PREV_PID})...")
        while os.path.exists(f"/proc/{PREV_PID}"):
            time.sleep(20)
    while gpu_busy():
        time.sleep(20)
    time.sleep(15)
    s4_done = os.path.exists(f"{BASE}/s4_arm7_titans_mag/eval_summary.json")
    log(f"[Steg 5] Steg 4 har slutat. s4_arm7 eval_summary finns: {s4_done}")
    log("====================================================================")
    log("STARTAR STEG 5 (VAG 4): KONTROLLER + LR-MATCHAD LIVSCYKEL (H29)")
    log("====================================================================")
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    failed = []
    for name, fn in ARMS:
        try:
            res = fn()
            res["rate_report"] = rate_report(name)
            results[name] = res
            loops = (res.get("loop_meter") or {}).get("openings_all", {}).get("loops_written")
            log(f"Steg 5 [{name}] SUMMARY: comp11={res['exam_comp11']:.4f} | K3={res['cohort3_new_r3']:.4f} | loops={loops}/72 | rate={res['rate_report']}")
        except Exception as e:
            failed.append(name)
            results[name] = {"error": f"{type(e).__name__}: {e}", "rate_report": rate_report(name)}
            log(f"Steg 5 [{name}] MISSLYCKADES: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            while gpu_busy():
                time.sleep(20)
            time.sleep(15)
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2)
    ok = [n for n, _ in ARMS if n not in failed and "exam_comp11" in results.get(n, {})]
    with open(MARKER, "w") as f:
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": ok, "failed": failed}, f, indent=2)
    log(f"STEG 5 KLART: ok={ok} misslyckade={failed}")


if __name__ == "__main__":
    main()
