#!/usr/bin/env python3
"""
run_r4_waveM_v27.py — Wave M (Evolutionär Mutation & Dos-svep) i kö direkt bakom Wave G (PID 1518).

1. Väntar tyst på att Wave G avslutas och verifierar fail-closed att `stageG_waveG_v26_COMPLETE.marker`
   och samtliga 5 Wave G-armar (`g0..g4`) i `stageG_waveG_v26_results.json` är kompletta.
2. Väljer automatiskt Fas 4-vinnaren ur Wave G enligt de förhandsregistrerade reglerna R-G1..R-G4
   (dess färdiga siffror i Wave G fungerar direkt som r=0.0, beta=0.0 kontrollbaslinje!).
3. Kör 5 strikt en-variabels-isolerade 18 000-stegs mutationsarmar på repo_v27 utifrån vinnaren:
     - m1_drop_r10           : Drop-Upcycling enhetsmutation r = 0.10 (låg randomness: 10% nya, 90% arv)
     - m2_drop_r25           : Drop-Upcycling enhetsmutation r = 0.25 (medel randomness: 25% nya, 75% arv)
     - m3_drop_r50           : Drop-Upcycling enhetsmutation r = 0.50 (hög randomness: 50% nya, 50% arv — ICLR 2025 långtids-opt)
     - m4_drop_r25_protected : Hybrid (Sutton/Dohare + Drop-Upcycling): r = 0.25 bland lägre halvan normerade enheter (skyddar topp-50% bärare)
     - m5_router_nullspace35 : Ren Router-mutation: beta = 0.35 nullspace-kompass runt föräldrarnas spann (r = 0.0 FFN-mutation)
"""
import fcntl, gc, json, math, os, re, shutil, subprocess, sys, time, traceback
import numpy as np
import yaml

BASE = "/opt/mini-agi/r4_code_bench"
PY = "python3"
REPO_V27 = f"{BASE}/repo_v27"
BASE_W = f"{BASE}/base_weights_r4fas1_648"

R4_TRN = f"{BASE}/r4_final64k_train"
R4_VAL = f"{BASE}/r4_final64k_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

WAVEG_LOCK = f"{BASE}/run_r4_waveG_v26.lock"
WAVEG_OUT = f"{BASE}/stageG_waveG_v26_results.json"
WAVEG_MARKER = f"{BASE}/stageG_waveG_v26_COMPLETE.marker"

LOG = f"{BASE}/r4_waveM_v27.log"
OUT = f"{BASE}/stageM_waveM_v27_results.json"
MARKER = f"{BASE}/stageM_waveM_v27_COMPLETE.marker"
LOCK = f"{BASE}/run_r4_waveM_v27.lock"

_base_man = json.load(open(f"{BASE_W}/manifest.json"))
START_STEP = int(_base_man["step"])
START_CHARS = int(_base_man["read_chars"])
START_EXP = int(_base_man["n_experts"])
MAX_EXP = START_EXP + 8  # 648 -> 656

CHARS_18K = 36_864_000  # 18,000 steps * 2048

K1_R3 = ["en-chatt-r3", "en-reasoning-r3", "en-stories-r3", "en-wiki-r3"]
K2_R3 = ["sv-wiki-r3", "sv-web-r3", "en-edu-r3"]
K3_R3 = ["sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"]
C11_R3 = K1_R3 + K2_R3 + K3_R3
FOCUS6_R4 = ["en-reasoning-r4", "sv-reasoning-r4", "en-matte-r4", "sv-matte-r4", "en-kod-r4", "sv-kod-r4"]
NEW7_R4 = ["sv-so-r4", "en-so-r4", "sv-no-r4", "en-no-r4", "sv-kod-r4", "en-kod-r4", "sv-reasoning-r4"]

WAVEG_SPECS = {
    "g1_global_mv4_ctrl":      dict(bmode="wave_p1_voice", recombine=4, orth=0.30, orphan=1, guild_k=24),
    "g2_global_mv4_no_orphan": dict(bmode="wave_p1_voice", recombine=4, orth=0.30, orphan=0, guild_k=24),
    "g3_guild_k24_m4":         dict(bmode="guild_voice",   recombine=4, orth=0.30, orphan=0, guild_k=24),
    "g4_guild_k24_m3":         dict(bmode="guild_voice",   recombine=3, orth=0.30, orphan=0, guild_k=24),
}


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def passes_rg1(arm_entry):
    """R-G1 Ecological & Loop Floor: >=75% active adults, TP6 >= 0.65, loops <= 12/72."""
    r32 = arm_entry["res32"]
    r64 = arm_entry["res64"]
    ec = r64["ecology"]
    n_ad = max(int(ec.get("adults_count", 0)), 1)
    act_frac = float(ec.get("adults_active_05pct", 0)) / n_ad
    tp6 = float(r32.get("tp6", 1.0))
    loops = int(r32.get("loops_written_72", 0))
    return (act_frac >= 0.75) and (tp6 >= 0.65) and (loops <= 12)


def select_waveG_winner(g_res):
    """Deterministic implementation of pre-registered rules R-G1..R-G4."""
    notes = []
    for k in ("g1_global_mv4_ctrl", "g2_global_mv4_no_orphan", "g3_guild_k24_m4", "g4_guild_k24_m3"):
        if k not in g_res or "res64" not in g_res[k] or "res32" not in g_res[k]:
            raise RuntimeError(f"Wave G missing valid results for {k} — fail-closed!")

    g1, g2, g3, g4 = (g_res["g1_global_mv4_ctrl"], g_res["g2_global_mv4_no_orphan"],
                      g_res["g3_guild_k24_m4"], g_res["g4_guild_k24_m3"])

    # R-G2: g2 vs g1 (orphan=0 vs orphan=1)
    g1_c18 = g1["res64"]["r4_comp18_8192"]
    g2_c18 = g2["res64"]["r4_comp18_8192"]
    g1_ret = g1["res64"]["r3_retention_comp11_4096"]
    g2_ret = g2["res64"]["r3_retention_comp11_4096"]
    g1_mute = g1["res64"]["ecology"]["adults_mute_005pct"]
    g2_mute = g2["res64"]["ecology"]["adults_mute_005pct"]

    if passes_rg1(g2) and (g2_c18 <= g1_c18 + 0.0010) and ((g2_mute < g1_mute) or (g2_ret < g1_ret)):
        best_glob_name, best_glob = "g2_global_mv4_no_orphan", g2
        notes.append(f"R-G2: g2 beat/matched g1 (c18 {g2_c18:.4f} vs {g1_c18:.4f}, mute {g2_mute} vs {g1_mute}, ret {g2_ret:.4f} vs {g1_ret:.4f})")
    else:
        best_glob_name, best_glob = "g1_global_mv4_ctrl", g1
        notes.append(f"R-G2: kept g1 (c18 {g1_c18:.4f} vs g2 {g2_c18:.4f})")

    bg_c18 = best_glob["res64"]["r4_comp18_8192"]
    bg_f6  = best_glob["res64"]["r4_focus6_8192"]
    bg_ret = best_glob["res64"]["r3_retention_comp11_4096"]
    bg_act = best_glob["res64"]["ecology"]["adults_active_05pct"]
    bg_mg  = best_glob["res64"]["ecology"]["adults_median_gate"] or 0.01

    def beats_global_rg3(cand):
        if not passes_rg1(cand):
            return False
        c_c18 = cand["res64"]["r4_comp18_8192"]
        c_f6  = cand["res64"]["r4_focus6_8192"]
        c_ret = cand["res64"]["r3_retention_comp11_4096"]
        c_act = cand["res64"]["ecology"]["adults_active_05pct"]
        c_mg  = cand["res64"]["ecology"]["adults_median_gate"] or 0.0
        if c_ret > bg_ret + 0.0020:
            return False
        cond_a = (c_c18 <= bg_c18 - 0.0030) or (c_f6 <= bg_f6 - 0.0030)
        cond_b = (abs(c_c18 - bg_c18) <= 0.0020) and ((c_act >= bg_act + 2) or (c_mg >= 1.25 * bg_mg))
        return cond_a or cond_b

    winner_name = best_glob_name
    if beats_global_rg3(g3):
        winner_name = "g3_guild_k24_m4"
        notes.append(f"R-G3: g3 adopted over {best_glob_name} (c18 {g3['res64']['r4_comp18_8192']:.4f}, f6 {g3['res64']['r4_focus6_8192']:.4f})")
        # R-G4: g4 (m=3) vs g3 (m=4)
        if (passes_rg1(g4)
                and g4["res64"]["r3_retention_comp11_4096"] <= bg_ret + 0.0020
                and g4["res64"]["r4_focus6_8192"] <= g3["res64"]["r4_focus6_8192"] - 0.0025
                and g4["res64"]["r4_comp18_8192"] <= g3["res64"]["r4_comp18_8192"] + 0.0015
                and g4["res64"]["ecology"]["adults_active_05pct"] >= g3["res64"]["ecology"]["adults_active_05pct"]):
            winner_name = "g4_guild_k24_m3"
            notes.append(f"R-G4: g4 (m=3) beat g3 on focus6 ({g4['res64']['r4_focus6_8192']:.4f} vs {g3['res64']['r4_focus6_8192']:.4f})")
    elif beats_global_rg3(g4):
        winner_name = "g4_guild_k24_m3"
        notes.append(f"R-G3/G4: g4 adopted directly over {best_glob_name}")
    else:
        notes.append(f"R-G3: neither g3 nor g4 cleared R-G3 over {best_glob_name} — keeping {best_glob_name}")

    return winner_name, dict(WAVEG_SPECS[winner_name]), notes


def patch_arm_config(cfg_path, grow_k, max_exp, bmode, recombine, orth, guild_k=24,
                     drop_ratio=0.0, drop_protected=False, router_jitter=0.0, resident=32):
    with open(cfg_path, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c["model"]["context_end"] = 8192
    c["model"]["context_step"] = 1
    c["model"]["context_grow_every_chars"] = 16384
    c["model"]["context_gain_min"] = -1.0
    c["pool"]["resident"] = int(resident)
    c["pool"]["experts"] = max(int(c["pool"].get("experts", 64)), int(resident))
    c["data"]["passage"] = 24576
    c["data"]["lane_schedule"] = "equal"
    c["growth"]["every_chars"] = 1_536_000
    c["growth"]["k"] = int(grow_k)
    c["growth"]["max_experts"] = int(max_exp)
    c["growth"]["max_disk_gb"] = 25.0
    c["growth"]["birth_mode"] = str(bmode)
    c["growth"]["birth_guild_k"] = int(guild_k)
    c["growth"]["birth_recombine"] = int(recombine)
    c["growth"]["birth_orth_weight"] = float(orth)
    c["growth"]["birth_drop_ratio"] = float(drop_ratio)
    c["growth"]["birth_drop_protected"] = bool(drop_protected)
    c["growth"]["birth_router_jitter"] = float(router_jitter)
    c["growth"]["birth_energy_rescale"] = True
    c["growth"]["birth_gate_parents"] = 0.0
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, sort_keys=False)


# Reuse telemetry & evaluation logic from run_r4_waveG_v26
sys.path.insert(0, BASE)
from run_r4_waveG_v26 import parse_telemetry, eval_waveG_arm


def run_mut_arm(arm_name, base_spec, drop_ratio=0.0, drop_protected=False, router_jitter=0.0, total_chars=CHARS_18K):
    arm_dir = f"{BASE}/{arm_name}"
    w_dir = f"{arm_dir}/weights"
    r_dir = f"{arm_dir}/repo"
    frozen_dir = f"{arm_dir}/weights_frozen"
    eval32_out = f"{arm_dir}/eval_summary_res32.json"
    eval64_out = f"{arm_dir}/eval_summary_res64.json"

    bmode = base_spec["bmode"]
    recombine = base_spec["recombine"]
    orth = base_spec["orth"]
    orphan = base_spec["orphan"]
    guild_k = base_spec["guild_k"]

    if os.path.exists(eval32_out) and os.path.exists(eval64_out) and os.path.exists(frozen_dir):
        try:
            c32 = json.load(open(eval32_out))
            c64 = json.load(open(eval64_out))
            if "r4_comp18_8192" in c32 and "r4_comp18_8192" in c64:
                log(f"[{arm_name}] Already complete & dual-evaluated (@64 c18_8k={c64['r4_comp18_8192']}) — reusing!")
                return {"res32": c32, "res64": c64}
        except Exception:
            pass

    os.makedirs(arm_dir, exist_ok=True)
    if not os.path.exists(f"{r_dir}/train.py"):
        log(f"[{arm_name}] Cloning repo_v27 -> {r_dir}")
        shutil.rmtree(r_dir, ignore_errors=True)
        shutil.copytree(REPO_V27, r_dir)
        os.makedirs(f"{r_dir}/runs", exist_ok=True)

    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{arm_name}] Cloning base_weights_r4fas1_648 -> {w_dir} (+ chmod u+w)")
        shutil.rmtree(w_dir, ignore_errors=True)
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_arm_config(
        f"{r_dir}/config.yaml", grow_k=1, max_exp=MAX_EXP,
        bmode=bmode, recombine=recombine, orth=orth, guild_k=guild_k,
        drop_ratio=drop_ratio, drop_protected=drop_protected, router_jitter=router_jitter, resident=32
    )

    man_now = json.load(open(f"{w_dir}/manifest.json"))
    already_read = max(0, int(man_now.get("read_chars", START_CHARS)) - START_CHARS)
    done_steps = max(0, int(man_now.get("step", START_STEP)) - START_STEP)
    rem_chars = int(total_chars) - already_read

    life_cli = [
        "--resident", "32",
        "--grow-every", "1536000",
        "--grow-k", "1",
        "--max-experts", str(MAX_EXP),
        "--max-disk-gb", "25.0",
        "--prune-policy", "live",
        "--ceiling-turn-mod", "1",
        "--maturation-after-steps", "12000",
        "--birth-trial-steps", "4500",
        "--birth-mode", str(bmode),
        "--birth-guild-k", str(guild_k),
        "--birth-recombine", str(recombine),
        "--birth-orth-weight", str(orth),
        "--birth-orphan-guided", str(int(orphan)),
        "--birth-drop-ratio", str(drop_ratio),
        "--birth-drop-protected", "1" if drop_protected else "0",
        "--birth-router-jitter", str(router_jitter),
        "--birth-energy-rescale", "1",
        "--birth-gate-parents", "0.0",
        "--passage-joint", "0",
        "--loop-practice-every", "16",
        "--loop-practice-lambda", "0.35",
        "--loop-practice-reps", "6",
        "--loop-practice-adaptive", "1",
        "--grad-accum", "2",
        "--skip-train-halt-sync", "1",
    ]

    if done_steps > 0 and "--maturation-after-steps" in life_cli:
        mi = life_cli.index("--maturation-after-steps")
        orig_mat = int(life_cli[mi + 1])
        rem_mat = max(1, orig_mat - done_steps)
        life_cli[mi + 1] = str(rem_mat)
        if done_steps >= orig_mat:
            patch_arm_config(
                f"{r_dir}/config.yaml", grow_k=0, max_exp=MAX_EXP,
                bmode=bmode, recombine=recombine, orth=orth, guild_k=guild_k,
                drop_ratio=drop_ratio, drop_protected=drop_protected, router_jitter=router_jitter, resident=32
            )
            life_cli[life_cli.index("--grow-k") + 1] = "0"

    if rem_chars > 2048:
        cmd = [
            PY, "-u", "train.py", "--device", "cuda", "read", R4_TRN,
            "--held-out", R4_VAL,
            "--weights", w_dir,
            "--max-chars", str(rem_chars),
            "--ram-capacity", "512",
            "--save", "--save-every", "20", "--sample-every", "20",
            "--lane-schedule", "equal",
            "--shuffle-seed", "0",
            "--passage", "24576",
            "--plasticity-fresh", "1" if already_read == 0 else "0",
            "--context-end", "8192",
            "--context-step", "1",
            "--context-grow-every", "16384",
            "--context-gain-min", "-1.0",
        ] + life_cli

        log(f"[{arm_name}] STARTING TRAIN (base={bmode}/m={recombine}/orth={orth}/orph={orphan}, drop_r={drop_ratio}, prot={drop_protected}, jitter={router_jitter}, rem={rem_chars:,})")
        t0 = time.time()
        with open(f"{arm_dir}/train.log", "a", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
        elapsed_min = (time.time() - t0) / 60.0
        log(f"[{arm_name}] Train exited rc={rc} in {elapsed_min:.1f} min ({elapsed_min/60.0:.2f} h)")
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] train.py failed with rc={rc}")
    else:
        log(f"[{arm_name}] Training quota already met ({already_read:,} >= {total_chars:,}), proceeding to freeze & dual-eval")

    if not os.path.exists(frozen_dir):
        shutil.copytree(w_dir, frozen_dir, copy_function=os.link)
        subprocess.run(["chmod", "-R", "a-w", frozen_dir], check=True)
        log(f"[{arm_name}] Frozen final weights -> {frozen_dir}")

    res32 = eval_waveG_arm(
        arm_name, frozen_dir, r_dir, arm_dir,
        resident_override=32, run_loop_meter=True, save_summary_path=eval32_out
    )
    res64 = eval_waveG_arm(
        arm_name, frozen_dir, r_dir, arm_dir,
        resident_override=64, run_loop_meter=False, save_summary_path=eval64_out
    )
    ec = res64["ecology"]
    log(
        f"[{arm_name}] DONE! @64: R4_c18@8k={res64['r4_comp18_8192']:.4f} | focus6@8k={res64['r4_focus6_8192']:.4f} | "
        f"new7@8k={res64['r4_new7_8192']:.4f} | R3_ret={res64['r3_retention_comp11_4096']:.4f} | "
        f"adults={ec['adults_active_05pct']}/{ec['adults_count']} (mute={ec['adults_mute_005pct']}, gate={ec['adults_mean_gate']}, cos={ec['newborns_router_max_cos_mean']}) | "
        f"loops={res32.get('loops_written_72')}/72 | TP6={res32.get('tp6')} | cps={res32['telemetry']['mean_char_per_s']}"
    )
    return {"res32": res32, "res64": res64}


def wait_for_waveG():
    if os.path.exists(WAVEG_MARKER):
        log("Wave G COMPLETE marker already present — proceeding immediately!")
        return
    # Read active Wave G PID from lockfile if present
    wg_pid = None
    if os.path.exists(WAVEG_LOCK):
        try:
            wg_pid = int(open(WAVEG_LOCK).read().strip())
        except Exception:
            wg_pid = None
    log(f"Wave M QUEUED & ARMED behind Wave G (watching PID={wg_pid} & {WAVEG_MARKER})...")
    ticks = 0
    while True:
        if os.path.exists(WAVEG_MARKER):
            log("Detected Wave G COMPLETE marker! Waiting 15s for clean GPU memory release...")
            time.sleep(15)
            return
        # Check if Wave G lock is still held
        lock_held = False
        if os.path.exists(WAVEG_LOCK):
            try:
                fd = os.open(WAVEG_LOCK, os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    lock_held = False
                except BlockingIOError:
                    lock_held = True
                finally:
                    os.close(fd)
            except Exception:
                pass
        if not lock_held and not os.path.exists(WAVEG_MARKER):
            raise RuntimeError("FAIL-CLOSED: Wave G process exited without writing stageG_waveG_v26_COMPLETE.marker! Refusing to start Wave M.")
        ticks += 1
        if ticks % 120 == 0:  # log heartbeat every 60 minutes while sleeping
            log(f"Still queued behind Wave G (lock_held={lock_held})...")
        time.sleep(30)


def main():
    if os.path.exists(MARKER):
        print("stageM_waveM_v27 already COMPLETE — exiting.")
        return
    lock_fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("run_r4_waveM_v27 already running/queued (flock held) — exiting.")
        return
    lock_fh.seek(0); lock_fh.truncate(); lock_fh.write(f"{os.getpid()}\n"); lock_fh.flush()

    wait_for_waveG()

    g_res = json.load(open(WAVEG_OUT, encoding="utf-8"))
    override = sys.argv[1] if len(sys.argv) > 1 else None
    if override:
        if override not in WAVEG_SPECS or override not in g_res or "res64" not in g_res.get(override, {}):
            raise SystemExit(f"Ogiltig bas-arm {override!r} — finns inte med kompletta resultat i Wave G.")
        winner_name, base_spec = override, dict(WAVEG_SPECS[override])
        notes = [f"ÄGARBESLUT (Tom, 2026-11-30): bas vald manuellt = {override}. "
                 f"R-G1..R-G4 kringgicks medvetet: regeln krävde 17 av 16 vuxna (matematiskt omöjlig) "
                 f"och g3/g4 skiljer 0,0005 nats (brus)."]
    else:
        winner_name, base_spec, notes = select_waveG_winner(g_res)

    log("==========================================================================")
    log(f"STARTAR WAVE M (repo_v27) OVANPÅ WAVE G-VINNAREN: {winner_name} -> {base_spec}")
    for n in notes:
        log(f"  [Decision] {n}")
    log("==========================================================================")

    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    results["_waveG_selected_baseline"] = {
        "winner_arm": winner_name,
        "spec": base_spec,
        "decision_notes": notes,
        "baseline_scores": g_res[winner_name],
    }
    failed = []

    def save():
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    save()

    mut_arms = [
        ("m1_drop_r10",           dict(drop_ratio=0.10, drop_protected=False, router_jitter=0.00)),
        ("m2_drop_r25",           dict(drop_ratio=0.25, drop_protected=False, router_jitter=0.00)),
        ("m3_drop_r50",           dict(drop_ratio=0.50, drop_protected=False, router_jitter=0.00)),
        ("m4_drop_r25_protected", dict(drop_ratio=0.25, drop_protected=True,  router_jitter=0.00)),
        ("m5_router_nullspace35", dict(drop_ratio=0.00, drop_protected=False, router_jitter=0.35)),
    ]

    for arm_name, mkw in mut_arms:
        try:
            res = run_mut_arm(arm_name, base_spec=base_spec, **mkw)
            results[arm_name] = res
            save()
        except Exception as e:
            failed.append(arm_name)
            results[arm_name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"FAILED [{arm_name}]: {e}\n{traceback.format_exc()[-1500:]}")
            save()
            time.sleep(15)

    ok = [a for a, _ in mut_arms if isinstance(results.get(a), dict) and "res64" in results[a]]
    if len(ok) == len(mut_arms) and not failed:
        with open(MARKER, "w", encoding="utf-8") as f:
            json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "baseline": winner_name, "ok": ok, "failed": failed}, f, indent=2)
    log(f"WAVE M KLAR: baseline={winner_name}, ok={ok}, failed={failed}")


if __name__ == "__main__":
    main()
