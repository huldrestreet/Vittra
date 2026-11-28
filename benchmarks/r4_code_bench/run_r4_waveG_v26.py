#!/usr/bin/env python3
"""
run_r4_waveG_v26.py — Wave G på Labbet (Fas 4 Kunskapskoncentration / Gille-rekombination)
Bascheckpoint: base_weights_r4fas1_648 (fångad atomärt från Vittra-R4 @ step 4,193,430, 381.72M B, 648 exp, ctx=8192)
Kod: repo_v26 (repo_v22 + practice.py .detach() + guild_voice med --birth-guild-k)

5 strikt en-variabels-isolerade 18 000-stegs livscykelarmar (6k Växt +8 [648->656] -> 6k Live-Swap 8 -> 6k Mognad k=0):
  0. g0_p1_pioneer_ref       : wave_p1_voice (global), m=8, orth=0.85, orphan=1
  1. g1_global_mv4_ctrl      : wave_p1_voice (global), m=4, orth=0.30, orphan=1  (nuvarande Fas 4-plan i fasvakt)
  2. g2_global_mv4_no_orphan : wave_p1_voice (global), m=4, orth=0.30, orphan=0  (isolerar orphan=0 vid låg vinkel)
  3. g3_guild_k24_m4         : guild_voice (K=24),     m=4, orth=0.30, orphan=0  (isolerar Gille-grannskap vs global)
  4. g4_guild_k24_m3         : guild_voice (K=24),     m=3, orth=0.30, orphan=0  (isolerar m=3 vs m=4 i gillet)

Varje arm utvärderas vid BÅDE eval_resident=32 ( + loop_meter) och eval_resident=64 (primärt produktionsmått enl. H46-H47),
plus noll-skotts baslinje av base_weights_r4fas1_648 vid @32 och @64 i Steg 0.
"""
import fcntl, gc, json, math, os, re, shutil, subprocess, sys, time, traceback
import numpy as np
import yaml

BASE = "/opt/mini-agi/r4_code_bench"
PY = "python3"
REPO_V26 = f"{BASE}/repo_v26"
BASE_W = f"{BASE}/base_weights_r4fas1_648"

R4_TRN = f"{BASE}/r4_final64k_train"
R4_VAL = f"{BASE}/r4_final64k_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

LOG = f"{BASE}/r4_waveG_v26.log"
OUT = f"{BASE}/stageG_waveG_v26_results.json"
MARKER = f"{BASE}/stageG_waveG_v26_COMPLETE.marker"
LOCK = f"{BASE}/run_r4_waveG_v26.lock"

_base_man = json.load(open(f"{BASE_W}/manifest.json"))
START_STEP = int(_base_man["step"])
START_CHARS = int(_base_man["read_chars"])
START_EXP = int(_base_man["n_experts"])
MAX_EXP = START_EXP + 8  # 648 -> 656 (+8 i Del 1, 8 live-swaps i Del 2, k=0 i Del 3)

CHARS_18K = 36_864_000  # 18,000 steps * 2048

K1_R3 = ["en-chatt-r3", "en-reasoning-r3", "en-stories-r3", "en-wiki-r3"]
K2_R3 = ["sv-wiki-r3", "sv-web-r3", "en-edu-r3"]
K3_R3 = ["sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"]
C11_R3 = K1_R3 + K2_R3 + K3_R3
FOCUS6_R4 = ["en-reasoning-r4", "sv-reasoning-r4", "en-matte-r4", "sv-matte-r4", "en-kod-r4", "sv-kod-r4"]
NEW7_R4 = ["sv-so-r4", "en-so-r4", "sv-no-r4", "en-no-r4", "sv-kod-r4", "en-kod-r4", "sv-reasoning-r4"]


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def patch_arm_config(cfg_path, grow_k, max_exp, bmode, recombine, orth, guild_k=24, resident=32):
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
    c["growth"]["birth_energy_rescale"] = True
    c["growth"]["birth_gate_parents"] = 0.0
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, sort_keys=False)


def parse_telemetry(arm_dir):
    tlog = f"{arm_dir}/train.log"
    slog = f"{arm_dir}/repo/runs/samples.txt"
    plog = f"{arm_dir}/repo/runs/prune_decisions.jsonl"
    info = {
        "before_val": None, "after_val": None, "new_regime_events": 0,
        "phase_switch_logged": False, "n_live_swaps": 0,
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
        info["phase_switch_logged"] = ("locking grow_k=0!" in txt)
    if os.path.exists(plog):
        info["n_live_swaps"] = sum(1 for ln in open(plog, errors="ignore") if ln.strip())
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
                if nm in ("sv-reasoning-r4", "sv-matte-r4"):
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


def eval_waveG_arm(label, w_dir, r_dir, work_dir, resident_override=32,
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

    eval_script = f"{work_dir}/_run_eval_probe_{label}_res{resident_override}.py"
    with open(eval_script, "w", encoding="utf-8") as ef:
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
    {w_dir!r}, device, resident={int(resident_override)},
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

rt_p = os.path.join({w_dir!r}, "routers.npz")
nb_cos_mean, nb_cos_max, gates_npz = None, None, None
if os.path.exists(rt_p):
    r_loaded = np.load(rt_p)
    rt = r_loaded["recur.0.mlp.router.weight"].astype(np.float32)
    gates_npz = r_loaded["pool.gate"].astype(np.float64)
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
gates = gates_npz if gates_npz is not None else np.asarray([e.get("gate", 0.0) for e in man.get("experts", [])], dtype=np.float64)
step_now = int(man.get("step", 0))
p = rec / max(rec.sum(), 1e-12)
p_pos = p[p > 0]
n_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos)))) if len(p_pos) else 0.0

nb_mask = born > {START_STEP}
ad_mask = nb_mask & ((step_now - born) >= 4500)
rec_chunk_pct = rec * 100.0

eco = {{
    "n_experts": int(man.get("n_experts", 0)),
    "eval_resident": actual_eval_resident,
    "step": step_now,
    "read_chars": int(man.get("read_chars", 0)),
    "delta_chars": int(man.get("read_chars", 0)) - {START_CHARS},
    "context_now": int(man.get("context_now") or cfg.block),
    "n_eff_recent": round(n_eff, 2),
    "newborns_surviving_in_pool": int(nb_mask.sum()),
    "adults_count": int(ad_mask.sum()),
    "adults_active_05pct": int((rec_chunk_pct[ad_mask] >= 0.50).sum()) if ad_mask.any() else 0,
    "adults_active_10pct": int((rec_chunk_pct[ad_mask] >= 1.00).sum()) if ad_mask.any() else 0,
    "adults_mute_005pct": int((rec_chunk_pct[ad_mask] < 0.05).sum()) if ad_mask.any() else 0,
    "adults_mean_rec_pct": round(float(rec_chunk_pct[ad_mask].mean()), 3) if ad_mask.any() else None,
    "adults_median_rec_pct": round(float(np.median(rec_chunk_pct[ad_mask])), 3) if ad_mask.any() else None,
    "adults_mean_gate": round(float(np.abs(gates[ad_mask]).mean()), 5) if (ad_mask.any() and len(gates) == len(rec)) else None,
    "adults_median_gate": round(float(np.median(np.abs(gates[ad_mask]))), 5) if (ad_mask.any() and len(gates) == len(rec)) else None,
    "newborns_router_max_cos_mean": nb_cos_mean,
    "newborns_router_max_cos_max": nb_cos_max,
}}

c18_keys = [k for k in sorted(r4_4k.keys()) if not k.startswith("huset")]
f6_keys = [k for k in {FOCUS6_R4!r} if k in r4_8k]
n7_keys = [k for k in {NEW7_R4!r} if k in r4_8k]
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
    "r4_new7_8192": round(float(np.mean([r4_8k[k] for k in n7_keys])), 6),
    "r4_new7_4096": round(float(np.mean([r4_4k[k] for k in n7_keys])), 6),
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

    p_ev = subprocess.run([PY, "-u", eval_script], capture_output=True, text=True, timeout=3600)
    if p_ev.returncode != 0:
        raise RuntimeError(f"Eval probe [{label}@res{resident_override}] failed ({p_ev.returncode}): {p_ev.stderr[-1200:]}")
    m_js = re.search(r"EVAL_JSON_RESULT:(\{.*\})", p_ev.stdout)
    if not m_js:
        raise RuntimeError(f"No EVAL_JSON_RESULT in stdout for [{label}]: {p_ev.stdout[-800:]}")
    parsed = json.loads(m_js.group(1))
    meter_json = f"{meter_dir}/meter.json"
    if os.path.exists(meter_json):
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
        with open(save_summary_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
    return parsed


def run_arm(arm_name, bmode, recombine, orth, orphan, guild_k=24, total_chars=CHARS_18K):
    arm_dir = f"{BASE}/{arm_name}"
    w_dir = f"{arm_dir}/weights"
    r_dir = f"{arm_dir}/repo"
    frozen_dir = f"{arm_dir}/weights_frozen"
    eval32_out = f"{arm_dir}/eval_summary_res32.json"
    eval64_out = f"{arm_dir}/eval_summary_res64.json"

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
        log(f"[{arm_name}] Cloning repo_v26 -> {r_dir}")
        shutil.rmtree(r_dir, ignore_errors=True)
        shutil.copytree(REPO_V26, r_dir)
        os.makedirs(f"{r_dir}/runs", exist_ok=True)

    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{arm_name}] Cloning base_weights_r4fas1_648 -> {w_dir} (+ chmod u+w)")
        shutil.rmtree(w_dir, ignore_errors=True)
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_arm_config(f"{r_dir}/config.yaml", grow_k=1, max_exp=MAX_EXP,
                     bmode=bmode, recombine=recombine, orth=orth, guild_k=guild_k, resident=32)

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
            patch_arm_config(f"{r_dir}/config.yaml", grow_k=0, max_exp=MAX_EXP,
                             bmode=bmode, recombine=recombine, orth=orth, guild_k=guild_k, resident=32)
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

        log(f"[{arm_name}] STARTING TRAIN (bmode={bmode}, m={recombine}, orth={orth}, orphan={orphan}, K={guild_k}, rem={rem_chars:,})")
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
        f"new7@8k={res64['r4_new7_8192']:.4f} | R3_ret={res64['r3_retention_comp11_4096']:.4f} "
        f"(@32: c18@8k={res32['r4_comp18_8192']:.4f}, R3_ret={res32['r3_retention_comp11_4096']:.4f}) | "
        f"adults={ec['adults_active_05pct']}/{ec['adults_count']} (mute={ec['adults_mute_005pct']}, gate={ec['adults_mean_gate']}, cos={ec['newborns_router_max_cos_mean']}) | "
        f"loops={res32.get('loops_written_72')}/72 | TP6={res32.get('tp6')} | cps={res32['telemetry']['mean_char_per_s']}"
    )
    return {"res32": res32, "res64": res64}


def main():
    if os.path.exists(MARKER):
        print("stageG_waveG_v26 already COMPLETE — exiting.")
        return
    lock_fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("run_r4_waveG_v26 already running (flock held) — exiting.")
        return
    lock_fh.seek(0); lock_fh.truncate(); lock_fh.write(f"{os.getpid()}\n"); lock_fh.flush()

    log("==========================================================================")
    log(f"STARTAR WAVE G (repo_v26 på base_weights_r4fas1_648 @ step {START_STEP:,}, {START_CHARS/1e6:.2f}M B, 5 x 18k steg)")
    log("==========================================================================")

    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    failed = []

    def save():
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Step 0: Zero-shot dual-width evaluation of base_weights_r4fas1_648 (@32 and @64)
    if "base_648_zeroshot" not in results:
        try:
            log("[base_648_zeroshot] Running dual-width (@32 & @64) zero-shot evaluation on base_weights_r4fas1_648...")
            b_dir = f"{BASE}/_eval_base_648"
            b32 = eval_waveG_arm("base_648_res32", BASE_W, REPO_V26, b_dir, resident_override=32, run_loop_meter=True,
                                 save_summary_path=f"{b_dir}/eval_summary_res32.json")
            b64 = eval_waveG_arm("base_648_res64", BASE_W, REPO_V26, b_dir, resident_override=64, run_loop_meter=False,
                                 save_summary_path=f"{b_dir}/eval_summary_res64.json")
            results["base_648_zeroshot"] = {"res32": b32, "res64": b64}
            save()
            log(f"[base_648_zeroshot] DONE! @32 c18@8k={b32['r4_comp18_8192']:.4f}, R3_ret={b32['r3_retention_comp11_4096']:.4f} -> @64 c18@8k={b64['r4_comp18_8192']:.4f}, focus6@8k={b64['r4_focus6_8192']:.4f}, R3_ret={b64['r3_retention_comp11_4096']:.4f} | loops={b32.get('loops_written_72')}/72, TP6={b32.get('tp6')}")
        except Exception as e:
            log(f"FATAL in [base_648_zeroshot]: {e}\n{traceback.format_exc()[-1500:]}")
            raise

    wave_arms = [
        ("g0_p1_pioneer_ref",       dict(bmode="wave_p1_voice", recombine=8, orth=0.85, orphan=1, guild_k=24)),
        ("g1_global_mv4_ctrl",      dict(bmode="wave_p1_voice", recombine=4, orth=0.30, orphan=1, guild_k=24)),
        ("g2_global_mv4_no_orphan", dict(bmode="wave_p1_voice", recombine=4, orth=0.30, orphan=0, guild_k=24)),
        ("g3_guild_k24_m4",         dict(bmode="guild_voice",   recombine=4, orth=0.30, orphan=0, guild_k=24)),
        ("g4_guild_k24_m3",         dict(bmode="guild_voice",   recombine=3, orth=0.30, orphan=0, guild_k=24)),
    ]

    for arm_name, kw in wave_arms:
        try:
            res = run_arm(arm_name, **kw)
            results[arm_name] = res
            save()
        except Exception as e:
            failed.append(arm_name)
            results[arm_name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"FAILED [{arm_name}]: {e}\n{traceback.format_exc()[-1500:]}")
            save()
            time.sleep(15)

    ok = [a for a, _ in wave_arms if isinstance(results.get(a), dict) and "res64" in results[a]]
    if len(ok) == len(wave_arms) and not failed:
        with open(MARKER, "w", encoding="utf-8") as f:
            json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "ok": ok, "failed": failed}, f, indent=2)
    log(f"WAVE G KLAR: ok={ok}, failed={failed}")


if __name__ == "__main__":
    main()
