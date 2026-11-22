#!/usr/bin/env python3
"""
run_r4_waveQ_v22.py — Våg Q på Labbet (repo_v22 + fryst 64 KB Runda 4-korpus r4_final64k_{train,val})

Referensbas: p1_sublinear_voice ur Våg P (samma base_weights_r3fas3_552, 36.864M tecken, 18 000 steg:
  6k Växt +8 [552->560] -> 6k Live-Swap 8 -> 6k Mognad k=0, --grad-accum 2).

3 strikt en-variabels-isolerade livscykelarmar mot p1_sublinear_voice:
  1. q1_awake_uniform  : --birth-mode wave_q1_uniform (ren likformig slump bland vakna vuxna recent>=0.5%, recomb=8, resident=32)
  2. q2_p1_recomb16    : --birth-mode wave_p1_voice + --birth-recombine 16 (16 föräldrar istf 8 med energy_rescale=1, resident=32)
  3. q3_p1_resident64  : --birth-mode wave_p1_voice + --resident 64 (64 kortplatser istf 32 genom hela livscykeln, recomb=8)

Parade 2x2 resident-utvärderingar inbyggda:
  - p1_ref_eval_at_res64 : utvärderar färdiga p1_sublinear_voice/weights_frozen vid resident=64 (ren läsbreddsvinst)
  - q3_p1_resident64     : utvärderas både vid sin tränade resident=64 OCH korsutvärderas vid resident=32 (q3_eval_at_res32)
"""
import fcntl, gc, json, math, os, re, shutil, subprocess, sys, time, traceback
import numpy as np
import yaml

BASE = "/opt/mini-agi/r4_code_bench"
PY = "python3"
REPO_V22 = f"{BASE}/repo_v22"
BASE_W = f"{BASE}/base_weights_r3fas3_552"
P1_FROZEN = f"{BASE}/p1_sublinear_voice/weights_frozen"

R4_TRN = f"{BASE}/r4_final64k_train"
R4_VAL = f"{BASE}/r4_final64k_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

LOG = f"{BASE}/r4_waveQ_v22.log"
OUT = f"{BASE}/stageQ_waveQ_v22_results.json"
MARKER = f"{BASE}/stageQ_waveQ_v22_COMPLETE.marker"

START_STEP = 2697009
START_CHARS = 1505437696
START_EXP = 552

CHARS_18K = 36_864_000  # 18,000 steps * 2048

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


def patch_arm_config(cfg_path, ctx_end, ctx_grow_every, grow_k, max_exp, bmode="wave_p1_voice", recombine=8, orth=0.85, resident=32):
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    c["model"]["context_end"] = int(ctx_end)
    c["model"]["context_step"] = 1
    c["model"]["context_grow_every_chars"] = int(ctx_grow_every)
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
    c["growth"]["birth_recombine"] = int(recombine)
    c["growth"]["birth_orth_weight"] = float(orth)
    c["growth"]["birth_energy_rescale"] = True
    c["growth"]["birth_gate_parents"] = 0.0
    with open(cfg_path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)


def patch_manifest_resident(w_dir, resident):
    mp = f"{w_dir}/manifest.json"
    man = json.load(open(mp))
    if int(man["cfg"].get("pool_resident", 32)) != int(resident):
        man["cfg"]["pool_resident"] = int(resident)
        man["cfg"]["pool_experts"] = max(int(man["cfg"].get("pool_experts", 64)), int(resident))
        with open(mp, "w") as f:
            json.dump(man, f, indent=2)


def parse_telemetry(arm_dir):
    tlog = f"{arm_dir}/train.log"
    slog = f"{arm_dir}/repo/runs/samples.txt"
    info = {
        "before_val": None, "after_val": None, "new_regime_events": 0,
        "rates": [], "ctx_trajectory": [], "mean_char_per_s": None,
        "sv_think_closed_ok": 0, "sv_think_total": 0,
    }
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
        cps_list = []
        for b in blocks:
            hdr = b.split("\n--- ")[0]
            mr = re.search(r"rate\s+x([0-9.]+)", hdr)
            mc = re.search(r"context\s+([0-9,]+)", hdr)
            ms = re.search(r"reading\s+([0-9,]+)\s+char/s", hdr)
            if mr: info["rates"].append(float(mr.group(1)))
            if mc: info["ctx_trajectory"].append(int(mc.group(1).replace(",", "")))
            if ms: cps_list.append(float(ms.group(1).replace(",", "")))
            for sec in b.split("\n--- ")[1:]:
                nm = sec.splitlines()[0].strip(" -")
                if nm in ("sv-reasoning-r4", "sv-matte-think-r4"):
                    mraw = re.search(r"\[raw\][^\n]*\n(.*?)(?=\n\[adapted\]|\Z)", sec, re.S)
                    if mraw:
                        info["sv_think_total"] += 1
                        if "</think>" in mraw.group(1):
                            info["sv_think_closed_ok"] += 1
        if cps_list:
            info["mean_char_per_s"] = round(float(np.mean(cps_list)), 1)
        if info["rates"]:
            info["rate_start"] = info["rates"][0]
            info["rate_end"] = info["rates"][-1]
            info["rate_min"] = min(info["rates"])
    return info


def eval_waveQ_arm(label, w_dir, r_dir, work_dir, resident_override=None,
                   n_blocks_r4_4k=8, n_blocks_r4_8k=6, n_blocks_r3_4k=8,
                   run_loop_meter=True, save_summary_path=None):
    os.makedirs(work_dir, exist_ok=True)
    meter_dir = f"{work_dir}/loop_meter"

    if run_loop_meter:
        log(f"[{label}] Running tools/loop_meter.py -> {meter_dir}")
        t0 = time.time()
        with open(f"{work_dir}/loop_meter.log", "w") as mf:
            subprocess.run(
                [PY, "tools/loop_meter.py", "--weights", w_dir, "--held-out", R3_VAL, "--out", meter_dir],
                cwd=r_dir, stdout=mf, stderr=subprocess.STDOUT, check=False,
            )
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
    ram_capacity=128, ceiling=8192, read_only=True
)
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
        texts = ev4._texts(ln, {int(n_blocks_r4_4k)})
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
                if has_eot:
                    bnd.append(lv)
                else:
                    ind.append(lv)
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
        texts = ev8._texts(ln, {int(n_blocks_r4_8k)})
        losses = [float(np.mean(ev8.score_block(t, ln))) for t in texts]
        r4_8k[ln] = round(float(np.mean(losses)), 6)

ev_r3 = FolderEvaluator(model, {R3_VAL!r}, chunk=2048, context=4096, device=device)
r3_4k = {{}}
with torch.no_grad():
    for ln in sorted(ev_r3.groups.keys()):
        texts = ev_r3._texts(ln, {int(n_blocks_r3_4k)})
        losses = [float(np.mean(ev_r3.score_block(t, ln))) for t in texts]
        r3_4k[ln] = round(float(np.mean(losses)), 6)

# Router max_cos for newborns
rt_p = os.path.join({w_dir!r}, "routers.npz")
nb_cos_mean, nb_cos_max = None, None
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
p_pos = p[p > 0]
n_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos)))) if len(p_pos) else 0.0

nb_mask = born > {START_STEP}
ad_mask = nb_mask & ((step_now - born) >= 4500)
# Note: rec is scaled to sum(rec) == train_resident. Normalize to share of resident=32 equivalent OR report both raw chunk_pct and slot_share_pct!
train_res = int(man.get("cfg", {{}}).get("pool_resident", 32))
rec_chunk_pct = rec * 100.0
rec_32eq_pct = rec * (32.0 / max(train_res, 1)) * 100.0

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
    "adults_active_05pct": int((rec_chunk_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mute_005pct": int((rec_chunk_pct[ad_mask] < 0.05).sum()) if ad_mask.any() else 0,
    "adults_active_05pct_chunk": int((rec_chunk_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_active_05pct_32eq": int((rec_32eq_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mute_005pct_chunk": int((rec_chunk_pct[ad_mask] < 0.05).sum()) if ad_mask.any() else 0,
    "adults_mean_rec_pct": round(float(rec_chunk_pct[ad_mask].mean()), 3) if ad_mask.any() else None,
    "adults_median_rec_pct": round(float(np.median(rec_chunk_pct[ad_mask])), 3) if ad_mask.any() else None,
    "adults_median_rec_32eq_pct": round(float(np.median(rec_32eq_pct[ad_mask])), 3) if ad_mask.any() else None,
    "adults_mean_gate": round(float(np.abs(gates[ad_mask]).mean()), 5) if (ad_mask.any() and len(gates) == len(rec)) else None,
    "newborns_router_max_cos_mean": nb_cos_mean,
    "newborns_router_max_cos_max": nb_cos_max,
}}

c18_keys = [k for k in sorted(r4_4k.keys()) if not k.startswith("huset")]
f6_keys = [k for k in {FOCUS6_R4!r} if k in r4_8k]
ind_c18 = [v for k, v in in_doc_by_lane.items() if not k.startswith("huset")]
bnd_c18 = [v for k, v in bound_by_lane.items() if not k.startswith("huset")]

res = {{
    "eval_resident": actual_eval_resident,
    "r4_comp18_4096": round(float(np.mean([r4_4k[k] for k in c18_keys])), 6),
    "r4_all19_4096": round(float(np.mean(list(r4_4k.values()))), 6),
    "r4_comp18_8192": round(float(np.mean([r4_8k[k] for k in c18_keys])), 6),
    "r4_all19_8192": round(float(np.mean(list(r4_8k.values()))), 6),
    "r4_focus6_8192": round(float(np.mean([r4_8k[k] for k in f6_keys])), 6),
    "r4_focus6_4096": round(float(np.mean([r4_4k[k] for k in f6_keys])), 6),
    "e63_in_doc_comp18": round(float(np.mean(ind_c18)), 6) if ind_c18 else None,
    "e63_boundary_comp18": round(float(np.mean(bnd_c18)), 6) if bnd_c18 else None,
    "r3_retention_comp11_4096": round(float(np.mean([r3_4k[k] for k in {C11_R3!r}])), 6),
    "r4_per_lane_4096": r4_4k,
    "r4_per_lane_8192": r4_8k,
    "r3_per_lane_4096": r3_4k,
    "ecology": eco,
}}

if hasattr(pool, "tiers") and hasattr(pool.tiers, "ram"):
    pool.tiers.ram.clear()
pool._sites = []
del model, pool, ev4, ev8, ev_r3
gc.collect()
torch.cuda.empty_cache()
print("EVAL_JSON_RESULT:" + json.dumps(res))
""")

    p_ev = subprocess.run([PY, eval_script], capture_output=True, text=True, timeout=3600)
    if p_ev.returncode != 0:
        raise RuntimeError(f"Eval probe [{label}] failed ({p_ev.returncode}): {p_ev.stderr[-1200:]}")
    m_js = re.search(r"EVAL_JSON_RESULT:(\{.*\})", p_ev.stdout)
    if not m_js:
        raise RuntimeError(f"No EVAL_JSON_RESULT in stdout for [{label}]: {p_ev.stdout[-800:]}")
    parsed = json.loads(m_js.group(1))
    meter_json = f"{meter_dir}/meter.json"
    if run_loop_meter and os.path.exists(meter_json):
        lm = json.load(open(meter_json))
        parsed["loops_written_72"] = lm["openings_all"]["loops_written"]
        parsed["open_rep8_written"] = round(lm["openings_all"]["rep8_written"] * 100.0, 2)
        parsed["samples_rep8"] = round(lm.get("samples_rep8", 0.0) * 100.0, 2)
        parsed["samples_loops_16"] = lm.get("samples_loops")
        parsed["tp1"] = round(lm["feeding_all"]["TP"][0], 4)
        parsed["tp6"] = round(lm["feeding_all"]["TP"][-1], 4)
        parsed["intended_kept"] = round(lm.get("copying_all", {}).get("intended_kept", 0.0), 4)
    if os.path.exists(f"{work_dir}/train.log"):
        parsed["telemetry"] = parse_telemetry(work_dir)
    if save_summary_path:
        with open(save_summary_path, "w") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
    return parsed


SYNERGY_BASE = [
    "--passage-joint", "0",
    "--birth-orphan-guided", "1",
    "--loop-practice-every", "16",
    "--loop-practice-lambda", "0.35",
    "--loop-practice-reps", "6",
    "--loop-practice-adaptive", "1",
    "--grad-accum", "2",
    "--skip-train-halt-sync", "1",
]


def run_arm(arm_name, total_chars, bmode, recombine=8, resident=32):
    arm_dir = f"{BASE}/{arm_name}"
    w_dir = f"{arm_dir}/weights"
    r_dir = f"{arm_dir}/repo"
    frozen_dir = f"{arm_dir}/weights_frozen"
    eval_out = f"{arm_dir}/eval_summary.json"

    if os.path.exists(eval_out) and os.path.exists(frozen_dir):
        try:
            cached = json.load(open(eval_out))
            if "r4_comp18_8192" in cached:
                log(f"[{arm_name}] Already completed & evaluated (r4_c18_8k={cached['r4_comp18_8192']}) — reusing!")
                return cached
        except Exception:
            pass

    os.makedirs(arm_dir, exist_ok=True)
    if not os.path.exists(f"{r_dir}/train.py"):
        log(f"[{arm_name}] Cloning repo_v22 -> {r_dir}")
        shutil.rmtree(r_dir, ignore_errors=True)
        shutil.copytree(REPO_V22, r_dir)
        os.makedirs(f"{r_dir}/runs", exist_ok=True)

    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{arm_name}] Cloning base_weights_r3fas3_552 -> {w_dir} (+ chmod u+w)")
        shutil.rmtree(w_dir, ignore_errors=True)
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_manifest_resident(w_dir, resident=resident)
    patch_arm_config(f"{r_dir}/config.yaml", ctx_end=8192, ctx_grow_every=16384,
                     grow_k=1, max_exp=560, bmode=bmode, recombine=recombine, resident=resident)

    man_now = json.load(open(f"{w_dir}/manifest.json"))
    already_read = max(0, int(man_now.get("read_chars", START_CHARS)) - START_CHARS)
    done_steps = max(0, int(man_now.get("step", START_STEP)) - START_STEP)
    rem_chars = int(total_chars) - already_read

    life_cli = [
        "--resident", str(resident),
        "--grow-every", "1536000",
        "--grow-k", "1",
        "--max-experts", "560",
        "--max-disk-gb", "25.0",
        "--prune-policy", "live",
        "--ceiling-turn-mod", "1",
        "--maturation-after-steps", "12000",
        "--birth-trial-steps", "4500",
        "--birth-recombine", str(recombine),
        "--birth-energy-rescale", "1",
        "--birth-orth-weight", "0.85",
        "--birth-gate-parents", "0.0",
        "--birth-mode", bmode,
    ] + list(SYNERGY_BASE)

    if done_steps > 0 and "--maturation-after-steps" in life_cli:
        mi = life_cli.index("--maturation-after-steps")
        orig_mat = int(life_cli[mi + 1])
        rem_mat = max(1, orig_mat - done_steps)
        life_cli[mi + 1] = str(rem_mat)
        if done_steps >= orig_mat:
            patch_arm_config(f"{r_dir}/config.yaml", ctx_end=8192, ctx_grow_every=16384,
                             grow_k=0, max_exp=560, bmode=bmode, recombine=recombine, resident=resident)
            if "--grow-k" in life_cli:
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

        log(f"[{arm_name}] STARTING TRAIN (bmode={bmode}, recomb={recombine}, resident={resident}, rem={rem_chars:,}): {' '.join(cmd)}")
        t0 = time.time()
        with open(f"{arm_dir}/train.log", "a") as lf:
            rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
        elapsed_min = (time.time() - t0) / 60.0
        log(f"[{arm_name}] Train exited rc={rc} in {elapsed_min:.1f} min ({elapsed_min/60.0:.2f} h)")
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] train.py failed with rc={rc}")
    else:
        log(f"[{arm_name}] Training quota already met ({already_read:,} >= {total_chars:,}), proceeding to freeze & eval")

    if not os.path.exists(frozen_dir):
        shutil.copytree(w_dir, frozen_dir, copy_function=os.link)
        subprocess.run(["chmod", "-R", "a-w", frozen_dir], check=True)
        log(f"[{arm_name}] Frozen final weights -> {frozen_dir}")

    res = eval_waveQ_arm(
        arm_name, w_dir, r_dir, arm_dir,
        resident_override=resident, run_loop_meter=True, save_summary_path=eval_out
    )
    ec = res["ecology"]
    log(
        f"[{arm_name}] DONE! R4_c18@4k={res['r4_comp18_4096']:.4f} | R4_c18@8k={res['r4_comp18_8192']:.4f} | "
        f"focus6@8k={res['r4_focus6_8192']:.4f} | R3_ret={res['r3_retention_comp11_4096']:.4f} | "
        f"adults32eq={ec['adults_active_05pct_32eq']}/{ec['adults_count']} (cos={ec['newborns_router_max_cos_mean']}) | "
        f"loops={res.get('loops_written_72')}/72 | TP6={res.get('tp6')} | cps={res['telemetry']['mean_char_per_s']}"
    )
    return res


def main():
    if os.path.exists(MARKER):
        print("stageQ_waveQ_v22 already COMPLETE — exiting.")
        return
    lock_fd = os.open(f"{BASE}/run_r4_waveQ_v22.lock", os.O_RDWR | os.O_CREAT, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("run_r4_waveQ_v22 already running (flock held) — exiting.")
        return
    lock_fh.seek(0); lock_fh.truncate(); lock_fh.write(f"{os.getpid()}\n"); lock_fh.flush()

    log("==========================================================================")
    log("STARTAR VÅG Q (repo_v22 på frysta 64 KB R4-lanes r4_final64k, 3 x 18k steg + 2x2 resident-par)")
    log("==========================================================================")

    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    failed = []

    def save():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Step 0: Quick paired reference eval of frozen p1_sublinear_voice at eval_resident=64 (~3 min, no loop_meter re-run needed)
    if "p1_ref_eval_at_res64" not in results and os.path.isdir(P1_FROZEN):
        try:
            log("[p1_ref_eval_at_res64] Running paired zero-shot FolderEvaluator on p1_sublinear_voice at resident=64...")
            p1_r64_dir = f"{BASE}/_eval_p1_at_res64"
            r64 = eval_waveQ_arm(
                "p1_ref_eval_at_res64", P1_FROZEN, REPO_V22, p1_r64_dir,
                resident_override=64, run_loop_meter=False,
                save_summary_path=f"{p1_r64_dir}/eval_summary_res64.json"
            )
            results["p1_ref_eval_at_res64"] = r64
            save()
            log(f"[p1_ref_eval_at_res64] DONE! R4_c18@4k={r64['r4_comp18_4096']:.4f} | R4_c18@8k={r64['r4_comp18_8192']:.4f} | focus6@8k={r64['r4_focus6_8192']:.4f} | R3_ret={r64['r3_retention_comp11_4096']:.4f}")
        except Exception as e:
            log(f"WARN [p1_ref_eval_at_res64] failed: {e}\n{traceback.format_exc()[-1000:]}")

    wave_arms = [
        ("q1_awake_uniform", dict(total_chars=CHARS_18K, bmode="wave_q1_uniform", recombine=8,  resident=32)),
        ("q2_p1_recomb16",   dict(total_chars=CHARS_18K, bmode="wave_p1_voice",   recombine=16, resident=32)),
        ("q3_p1_resident64", dict(total_chars=CHARS_18K, bmode="wave_p1_voice",   recombine=8,  resident=64)),
    ]

    for arm_name, kw in wave_arms:
        try:
            res = run_arm(arm_name, **kw)
            results[arm_name] = res
            save()
            if arm_name == "q3_p1_resident64" and "q3_eval_at_res32" not in results:
                log("[q3_eval_at_res32] Running cross-eval of q3_p1_resident64 at resident=32...")
                q3_r32 = eval_waveQ_arm(
                    "q3_eval_at_res32", f"{BASE}/q3_p1_resident64/weights_frozen", REPO_V22,
                    f"{BASE}/q3_p1_resident64/eval_res32", resident_override=32, run_loop_meter=False,
                    save_summary_path=f"{BASE}/q3_p1_resident64/eval_summary_res32.json"
                )
                results["q3_eval_at_res32"] = q3_r32
                save()
                log(f"[q3_eval_at_res32] DONE! R4_c18@4k={q3_r32['r4_comp18_4096']:.4f} | R4_c18@8k={q3_r32['r4_comp18_8192']:.4f} | R3_ret={q3_r32['r3_retention_comp11_4096']:.4f}")
        except Exception as e:
            failed.append(arm_name)
            results[arm_name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"FAILED [{arm_name}]: {e}\n{traceback.format_exc()[-1500:]}")
            save()
            time.sleep(15)

    ok = [a for a, _ in wave_arms if isinstance(results.get(a), dict) and "r4_comp18_8192" in results[a]]
    if len(ok) == len(wave_arms) and not failed:
        with open(MARKER, "w") as f:
            json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": ok, "failed": failed}, f, indent=2)
    log(f"VÅG Q KLAR: ok={ok}, failed={failed}")


if __name__ == "__main__":
    main()
