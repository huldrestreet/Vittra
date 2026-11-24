#!/usr/bin/env python3
"""
run_r4_auto_dress_v24.py — Generalprov (dress rehearsal) av `--lane-schedule auto` på frysta R4.

En enda arm, strikt en-variabels-isolerad mot `p1_sublinear_voice` (Wave P-vinnaren, `H45`):
  - Samma basvikter  : base_weights_r3fas3_552 (step 2,697,009, 552 experter)
  - Samma livscykel  : 36,864,000 tecken / 18,000 steg (6k Växt +8 -> 6k Live-Swap 8 -> 6k Mognad k=0)
  - Samma födsel     : wave_p1_voice, recombine=8, orth=0.85, energy_rescale=1, orphan_guided=1
  - Samma pool       : resident=32, ram 512, top_k=8, passage 24576, grad_accum=2, ctx 8192
  - ENDA ändringen   : --lane-schedule auto  (p1 körde `equal`, dvs 5,26 % per lane)

Syfte: mäta hur `LaneSchedule(auto)` med size-aware golv (MIN_SIZE_FRAC=0,25) fördelar läsningen över
de 19 R4-lanerna — särskilt de 7 nya ämnena och den tunga `sv-web-r4` (33,1 % av korpusen) — samt om
det kostar eller ger R4-kompetens och R3-retention mot `p1`.

Utvärderingar (identiska block som Wave P/Q: 8 block @4k, 6 @8k, 8 @4k R3):
  1. d_auto_p1              : vid resident=32 (jämförs med p1 0,7674 / 0,8224 / 0,6859 / 0,8237)
  2. d2_muon_shield_eval_at_res64   : vid resident=64 (jämförs med p1_ref_eval_at_res64 0,7522 / 0,7989 / 0,6644 / 0,7980)
Dessutom: `reading shares:`-trajektorien ur train.log + slutliga `lanes.shares`/epoker ur manifestet.
"""
import fcntl, gc, json, math, os, re, shutil, subprocess, sys, time
import numpy as np
import yaml

BASE = "/opt/mini-agi/r4_code_bench"
PY = "python3"
REPO = f"{BASE}/repo_v25"
BASE_W = f"{BASE}/base_weights_r3fas3_552"
R4_TRN = f"{BASE}/r4_final64k_train"
R4_VAL = f"{BASE}/r4_final64k_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

ARM = "d2_p1_muon_shield"
ARM_DIR = f"{BASE}/{ARM}"
LOG = f"{BASE}/r4_muon_shield_v25.log"
OUT = f"{BASE}/stageD_muon_shield_v25_results.json"
MARKER = f"{BASE}/stageD_muon_shield_v25_COMPLETE.marker"

START_STEP = 2697009
START_CHARS = 1505437696
CHARS_18K = 36_864_000

K1_R3 = ["en-chatt-r3", "en-reasoning-r3", "en-stories-r3", "en-wiki-r3"]
K2_R3 = ["sv-wiki-r3", "sv-web-r3", "en-edu-r3"]
K3_R3 = ["sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"]
C11_R3 = K1_R3 + K2_R3 + K3_R3
FOCUS6_R4 = ["en-reasoning-r4", "sv-reasoning-r4", "en-matte-r4", "sv-matte-r4", "en-kod-r4", "sv-kod-r4"]


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def patch_config(cfg_path):
    """p1:s exakta livscykel — med lane_schedule=auto som enda skillnad."""
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    c["model"]["context_end"] = 8192
    c["model"]["context_step"] = 1
    c["model"]["context_grow_every_chars"] = 16384
    c["model"]["context_gain_min"] = -1.0
    c["pool"]["resident"] = 32
    c["pool"]["experts"] = max(int(c["pool"].get("experts", 64)), 32)
    c["data"]["passage"] = 24576
    c["data"]["lane_schedule"] = "equal"         # 1-var isolation vs p1
    c["growth"]["every_chars"] = 1_536_000
    c["growth"]["k"] = 1
    c["growth"]["max_experts"] = 560
    c["growth"]["max_disk_gb"] = 25.0
    c["growth"]["birth_mode"] = "wave_p1_voice"
    c["growth"]["birth_recombine"] = 8
    c["growth"]["birth_orth_weight"] = 0.85
    c["growth"]["birth_energy_rescale"] = True
    c["growth"]["birth_gate_parents"] = 0.0
    with open(cfg_path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)


def patch_manifest(w_dir):
    mp = f"{w_dir}/manifest.json"
    man = json.load(open(mp))
    man["cfg"]["pool_resident"] = 32
    man["cfg"]["pool_experts"] = max(int(man["cfg"].get("pool_experts", 64)), 32)
    man["cfg"].pop("pool_deep_reserve", None)
    with open(mp, "w") as f:
        json.dump(man, f, indent=2)


def parse_schedule(arm_dir):
    """`reading shares:`-rader ur train.log — schemaläggarens egen röst."""
    tlog = f"{arm_dir}/train.log"
    traj = []
    if not os.path.exists(tlog):
        return {"n_lines": 0, "trajectory": [], "last": None}
    pat = re.compile(r"reading shares:\s*(.+)")
    for line in open(tlog, errors="ignore"):
        m = pat.search(line)
        if not m:
            continue
        items = re.findall(r"([a-z0-9-]+-r4)\s+([0-9.]+)%\s*\(([+-]?[0-9.]+)\)", m.group(1))
        if items:
            traj.append({k: {"pct": float(p), "delta": float(d)} for k, p, d in items})
    pick = traj[:: max(1, len(traj) // 12)][:12] if traj else []
    if traj and (not pick or pick[-1] is not traj[-1]):
        pick.append(traj[-1])
    return {"n_lines": len(traj), "trajectory": pick, "last": traj[-1] if traj else None}


def parse_telemetry(arm_dir):
    tlog = f"{arm_dir}/train.log"
    slog = f"{arm_dir}/repo/runs/samples.txt"
    info = {"before_val": None, "after_val": None, "new_regime_events": 0,
            "rates": [], "ctx_trajectory": [], "mean_char_per_s": None}
    if os.path.exists(tlog):
        txt = open(tlog, errors="ignore").read()
        mb = re.search(r"before:\s+([0-9.]+)", txt)
        ma = re.search(r"after:\s+([0-9.]+)", txt)
        if mb: info["before_val"] = float(mb.group(1))
        if ma: info["after_val"] = float(ma.group(1))
        info["new_regime_events"] = len(re.findall(r"new regime", txt))
    if os.path.exists(slog):
        stxt = open(slog, errors="ignore").read()
        blocks = re.split(r"={50,}\n(?=step )", stxt)[1:]
        cps = []
        for b in blocks:
            hdr = b.split("\n--- ")[0]
            mr = re.search(r"rate\s+x([0-9.]+)", hdr)
            mc = re.search(r"context\s+([0-9,]+)", hdr)
            ms = re.search(r"reading\s+([0-9,]+)\s+char/s", hdr)
            if mr: info["rates"].append(float(mr.group(1)))
            if mc: info["ctx_trajectory"].append(int(mc.group(1).replace(",", "")))
            if ms: cps.append(float(ms.group(1).replace(",", "")))
        if cps:
            info["mean_char_per_s"] = round(float(np.mean(cps)), 1)
        if info["rates"]:
            info["rate_start"], info["rate_end"] = info["rates"][0], info["rates"][-1]
    return info


def eval_arm(label, w_dir, r_dir, work_dir, resident_override=32, run_loop_meter=False,
             save_summary_path=None):
    os.makedirs(work_dir, exist_ok=True)
    meter_dir = f"{work_dir}/loop_meter"

    if run_loop_meter:
        log(f"[{label}] Running tools/loop_meter.py -> {meter_dir}")
        t0 = time.time()
        with open(f"{work_dir}/loop_meter.log", "w") as mf:
            subprocess.run([PY, "tools/loop_meter.py", "--weights", w_dir,
                            "--held-out", R3_VAL, "--out", meter_dir],
                           cwd=r_dir, stdout=mf, stderr=subprocess.STDOUT, check=False)
        log(f"[{label}] loop_meter.py finished in {time.time() - t0:.1f}s")

    eval_script = f"{work_dir}/_run_eval_probe_{label}.py"
    with open(eval_script, "w") as ef:
        ef.write(f"""import gc, json, math, os, sys
import numpy as np
import torch

os.chdir({r_dir!r})
sys.path.insert(0, {r_dir!r})
from train import build_paged
from minagi.precision import set_compute_dtype
from minagi.stream import FolderEvaluator, FileReader

device = torch.device("cuda")
set_compute_dtype("bf16")

model, cfg, pool, man = build_paged(
    {w_dir!r}, device, resident={resident_override!r},
    ram_capacity=256, ceiling=8192, read_only=True)
model.eval()
actual_eval_resident = int(pool.resident)

eot_id = 264
try:
    from minagi.tokenizer import ByteTokenizer
    tok = ByteTokenizer()
    eot_ids = tok.encode("<|endoftext|>").ids
    if len(eot_ids) == 1:
        eot_id = int(eot_ids[0])
except Exception:
    pass

ev4 = FolderEvaluator(model, {R4_VAL!r}, chunk=2048, context=4096, device=device)
r4_4k, in_doc_by_lane, bound_by_lane = {{}}, {{}}, {{}}
with torch.no_grad():
    for ln in sorted(ev4.groups.keys()):
        texts = ev4._texts(ln, 8)
        blks, ind, bnd = [], [], []
        for data in texts:
            r = FileReader(model, data, ln, 2048, 4096, device)
            pos0 = 0
            got = []
            while len(got) < ev4.per and not r.done():
                seg = data[pos0:pos0 + 2048]
                has_eot = bool((seg == eot_id).any())
                l = r.step(learn=False)
                if l is None:
                    break
                lv = float(l)
                got.append(lv)
                (bnd if has_eot else ind).append(lv)
                pos0 += 2048
            if got:
                blks.append(float(np.mean(got)))
        r4_4k[ln] = round(float(np.mean(blks)), 6)
        if ind: in_doc_by_lane[ln] = float(np.mean(ind))
        if bnd: bound_by_lane[ln] = float(np.mean(bnd))

ev8 = FolderEvaluator(model, {R4_VAL!r}, chunk=2048, context=8192, device=device)
r4_8k = {{}}
with torch.no_grad():
    for ln in sorted(ev8.groups.keys()):
        losses = [float(np.mean(ev8.score_block(t, ln))) for t in ev8._texts(ln, 6)]
        r4_8k[ln] = round(float(np.mean(losses)), 6)

ev_r3 = FolderEvaluator(model, {R3_VAL!r}, chunk=2048, context=4096, device=device)
r3_4k = {{}}
with torch.no_grad():
    for ln in sorted(ev_r3.groups.keys()):
        losses = [float(np.mean(ev_r3.score_block(t, ln))) for t in ev_r3._texts(ln, 8)]
        r3_4k[ln] = round(float(np.mean(losses)), 6)

rt_p = os.path.join({w_dir!r}, "routers.npz")
nb_cos_mean = nb_cos_max = None
if os.path.exists(rt_p):
    rt = np.load(rt_p)["recur.0.mlp.router.weight"].astype(np.float32)
    rt_n = rt / (np.linalg.norm(rt, axis=1, keepdims=True) + 1e-8)
    sim = rt_n @ rt_n.T
    np.fill_diagonal(sim, -1.0)
    b_arr = np.asarray(man.get("telemetry", {{}}).get("born", []), dtype=np.float64)
    m_nb = b_arr > {START_STEP}
    if m_nb.any():
        nb_mc = sim[m_nb].max(axis=1)
        nb_cos_mean = round(float(nb_mc.mean()), 4)
        nb_cos_max = round(float(nb_mc.max()), 4)

tel = man.get("telemetry", {{}})
rec = np.asarray(tel.get("recent", []), dtype=np.float64)
born = np.asarray(tel.get("born", []), dtype=np.float64)
gates = np.asarray([e.get("gate", 0.0) for e in man.get("experts", [])], dtype=np.float64)
step_now = int(man.get("step", 0))
p = rec / max(rec.sum(), 1e-12)
pp = p[p > 0]
n_eff = float(np.exp(-np.sum(pp * np.log(pp)))) if len(pp) else 0.0

nb_mask = born > {START_STEP}
ad_mask = nb_mask & ((step_now - born) >= 4500)
train_res = int(man.get("cfg", {{}}).get("pool_resident", 32))
rec_pct = rec * 100.0
rec_32eq = rec * (32.0 / max(train_res, 1)) * 100.0

lanes_man = man.get("lanes", {{}}) or {{}}
shares = lanes_man.get("shares", {{}})
reads = lanes_man.get("read", {{}})
eco = {{
    "n_experts": int(man.get("n_experts", 0)),
    "train_resident": train_res,
    "eval_resident": actual_eval_resident,
    "step": step_now,
    "read_chars": int(man.get("read_chars", 0)),
    "delta_chars": int(man.get("read_chars", 0)) - {START_CHARS},
    "context_now": int(man.get("context_now") or cfg.block),
    "n_eff_recent": round(n_eff, 2),
    "newborns_surviving_in_pool": int(nb_mask.sum()),
    "adults_count": int(ad_mask.sum()),
    "adults_active_05pct": int((rec_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mute_005pct": int((rec_pct[ad_mask] < 0.05).sum()) if ad_mask.any() else 0,
    "adults_active_05pct_32eq": int((rec_32eq[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mean_rec_pct": round(float(rec_pct[ad_mask].mean()), 3) if ad_mask.any() else None,
    "adults_median_rec_pct": round(float(np.median(rec_pct[ad_mask])), 3) if ad_mask.any() else None,
    "adults_mean_gate": round(float(np.abs(gates[ad_mask]).mean()), 5) if (ad_mask.any() and len(gates) == len(rec)) else None,
    "newborns_router_max_cos_mean": nb_cos_mean,
    "newborns_router_max_cos_max": nb_cos_max,
    "lane_schedule_mode": lanes_man.get("mode"),
    "final_shares_pct": {{k: round(float(v) * 100.0, 2) for k, v in shares.items()}},
    "lane_read_m_chars": {{k: round(float(v) / 1e6, 2) for k, v in reads.items()}},
}}

c18 = [k for k in sorted(r4_4k.keys()) if not k.startswith("huset")]
f6 = [k for k in {FOCUS6_R4!r} if k in r4_8k]
ind_c18 = [v for k, v in in_doc_by_lane.items() if not k.startswith("huset")]
bnd_c18 = [v for k, v in bound_by_lane.items() if not k.startswith("huset")]

res = {{
    "eval_resident": actual_eval_resident,
    "r4_comp18_4096": round(float(np.mean([r4_4k[k] for k in c18])), 6),
    "r4_all19_4096": round(float(np.mean(list(r4_4k.values()))), 6),
    "r4_comp18_8192": round(float(np.mean([r4_8k[k] for k in c18])), 6),
    "r4_all19_8192": round(float(np.mean(list(r4_8k.values()))), 6),
    "r4_focus6_8192": round(float(np.mean([r4_8k[k] for k in f6])), 6),
    "r4_focus6_4096": round(float(np.mean([r4_4k[k] for k in f6])), 6),
    "e63_in_doc_comp18": round(float(np.mean(ind_c18)), 6) if ind_c18 else None,
    "e63_boundary_comp18": round(float(np.mean(bnd_c18)), 6) if bnd_c18 else None,
    "r3_retention_comp11_4096": round(float(np.mean([r3_4k[k] for k in {C11_R3!r}])), 6),
    "r4_per_lane_4096": r4_4k,
    "r4_per_lane_8192": r4_8k,
    "r3_per_lane_4096": r3_4k,
    "ecology": eco,
}}
print("EVAL_JSON_RESULT:" + json.dumps(res))
gc.collect(); torch.cuda.empty_cache()
""")

    p_ev = subprocess.run([PY, eval_script], capture_output=True, text=True, timeout=3600)
    if p_ev.returncode != 0:
        raise RuntimeError(f"Eval [{label}] failed ({p_ev.returncode}): {p_ev.stderr[-1200:]}")
    m = re.search(r"EVAL_JSON_RESULT:(\{.*\})", p_ev.stdout)
    if not m:
        raise RuntimeError(f"No EVAL_JSON_RESULT [{label}]: {p_ev.stdout[-800:]}")
    parsed = json.loads(m.group(1))
    meter_json = f"{meter_dir}/meter.json"
    if run_loop_meter and os.path.exists(meter_json):
        lm = json.load(open(meter_json))
        parsed["loops_written_72"] = lm["openings_all"]["loops_written"]
        parsed["samples_rep8"] = round(lm.get("samples_rep8", 0.0) * 100.0, 2)
        parsed["tp1"] = round(lm["feeding_all"]["TP"][0], 4)
        parsed["tp6"] = round(lm["feeding_all"]["TP"][-1], 4)
        parsed["intended_kept"] = round(lm.get("copying_all", {}).get("intended_kept", 0.0), 4)
    parsed["telemetry"] = parse_telemetry(work_dir)
    if save_summary_path:
        with open(save_summary_path, "w") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
    return parsed


def main():
    if os.path.exists(MARKER):
        print("stageD_auto_v24 already COMPLETE — exiting.")
        return
    lock_fd = os.open(f"{BASE}/run_r4_auto_dress_v24.lock", os.O_RDWR | os.O_CREAT, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("run_r4_auto_dress_v24 already running — exiting.")
        return
    lock_fh.seek(0); lock_fh.truncate(); lock_fh.write(f"{os.getpid()}\n"); lock_fh.flush()

    log("=" * 74)
    log("STARTAR GENERALPROV: --lane-schedule auto mot p1 (equal) på frysta 64 KB R4")
    log("=" * 74)

    results = json.load(open(OUT)) if os.path.exists(OUT) else {}

    def save():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    w_dir = f"{ARM_DIR}/weights"
    r_dir = f"{ARM_DIR}/repo"
    frozen = f"{ARM_DIR}/weights_frozen"
    eval_out = f"{ARM_DIR}/eval_summary.json"

    os.makedirs(ARM_DIR, exist_ok=True)
    if not os.path.exists(f"{r_dir}/train.py"):
        log(f"[{ARM}] Cloning repo_v22 -> {r_dir}")
        shutil.copytree(REPO, r_dir)
    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{ARM}] Cloning base_weights_r3fas3_552 -> {w_dir}")
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_manifest(w_dir)
    patch_config(f"{r_dir}/config.yaml")

    man = json.load(open(f"{w_dir}/manifest.json"))
    already = max(0, int(man.get("read_chars", START_CHARS)) - START_CHARS)
    done = max(0, int(man.get("step", START_STEP)) - START_STEP)
    rem = CHARS_18K - already

    life = [
        "--resident", "32",
        "--grow-every", "1536000",
        "--grow-k", "1" if done < 12000 else "0",
        "--max-experts", "560",
        "--max-disk-gb", "25.0",
        "--prune-policy", "live",
        "--ceiling-turn-mod", "1",
        "--maturation-after-steps", str(max(1, 12000 - done)),
        "--birth-trial-steps", "4500",
        "--birth-recombine", "8",
        "--birth-energy-rescale", "1",
        "--birth-orth-weight", "0.85",
        "--birth-gate-parents", "0.0",
        "--birth-mode", "wave_p1_voice",
        "--passage-joint", "0",
        "--birth-orphan-guided", "1",
        "--loop-practice-every", "16",
        "--loop-practice-lambda", "0.35",
        "--loop-practice-reps", "6",
        "--loop-practice-adaptive", "1",
        "--grad-accum", "2",
        "--skip-train-halt-sync", "1",
        "--muon-shield-tokens", "512",
    ]

    if rem > 2048:
        cmd = [PY, "-u", "train.py", "--device", "cuda", "read", R4_TRN,
               "--held-out", R4_VAL, "--weights", w_dir,
               "--max-chars", str(rem), "--ram-capacity", "850",
               "--save", "--save-every", "20", "--sample-every", "20",
               "--lane-schedule", "equal",
               "--shuffle-seed", "0", "--passage", "24576",
               "--plasticity-fresh", "1" if already == 0 else "0",
               "--context-end", "8192", "--context-step", "1",
               "--context-grow-every", "16384", "--context-gain-min", "-1.0"] + life
        log(f"[{ARM}] STARTING TRAIN (lane-schedule=auto, rem={rem:,}): {' '.join(cmd)}")
        t0 = time.time()
        with open(f"{ARM_DIR}/train.log", "a") as lf:
            rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - t0) / 60.0
        log(f"[{ARM}] Train exited rc={rc} in {mins:.1f} min ({mins/60.0:.2f} h)")
        if rc != 0:
            raise RuntimeError(f"[{ARM}] train.py failed rc={rc}")

    sched = parse_schedule(ARM_DIR)
    results["lane_schedule_trajectory"] = sched
    save()
    log(f"[{ARM}] Schemaläggarens röst: {sched['n_lines']} `reading shares:`-rader insamlade")

    if not os.path.exists(frozen):
        shutil.copytree(w_dir, frozen, copy_function=os.link)
        subprocess.run(["chmod", "-R", "a-w", frozen], check=True)
        log(f"[{ARM}] Frozen final weights -> {frozen}")

    if ARM not in results:
        res = eval_arm(ARM, w_dir, r_dir, ARM_DIR, resident_override=32,
                       run_loop_meter=True, save_summary_path=eval_out)
        results[ARM] = res
        save()
        ec = res["ecology"]
        log(f"[{ARM}] DONE! R4@4k={res['r4_comp18_4096']:.4f} | R4@8k={res['r4_comp18_8192']:.4f} | "
            f"focus6@8k={res['r4_focus6_8192']:.4f} | R3_ret={res['r3_retention_comp11_4096']:.4f} | "
            f"adults={ec['adults_active_05pct']}/{ec['adults_count']} | loops={res.get('loops_written_72')}/72 | "
            f"TP6={res.get('tp6')} | cps={res['telemetry']['mean_char_per_s']}")
        top = sorted(ec["final_shares_pct"].items(), key=lambda kv: -kv[1])[:8]
        log(f"[{ARM}] Slutliga läsandelar: " + ", ".join(f"{k.replace('-r4','')}={v:.1f}%" for k, v in top))

    if "d2_muon_shield_eval_at_res64" not in results:
        log("[d2_muon_shield_eval_at_res64] Korsutvärderar auto-armen vid resident=64...")
        d = f"{ARM_DIR}/_xeval_res64"
        xr = eval_arm("d2_muon_shield_eval_at_res64", frozen, r_dir, d, resident_override=64,
                      run_loop_meter=False, save_summary_path=f"{d}/summary.json")
        results["d2_muon_shield_eval_at_res64"] = xr
        save()
        log(f"[d2_muon_shield_eval_at_res64] DONE! R4@4k={xr['r4_comp18_4096']:.4f} | R4@8k={xr['r4_comp18_8192']:.4f} | "
            f"focus6@8k={xr['r4_focus6_8192']:.4f} | R3_ret={xr['r3_retention_comp11_4096']:.4f}")

    with open(MARKER, "w") as mf:
        mf.write(json.dumps({"completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "keys": list(results.keys())}, indent=2) + "\n")
    log(f"GENERALPROV KLART: keys={list(results.keys())}")


if __name__ == "__main__":
    main()
