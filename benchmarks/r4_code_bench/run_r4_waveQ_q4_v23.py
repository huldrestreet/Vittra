#!/usr/bin/env python3
"""
run_r4_waveQ_q4_v23.py — Nattarm q4_p1_quota_24_8 på Labbet (repo_v23 + frysta 64 KB R4-lanes)

Prövar H47-följdhypotesen ur Våg Q:
  Behåll resident = 32 i träning (100 % hastighet + Muon-plasticitetsskydd för R3-veteranerna),
  men reservera 8 av de 32 kortplatserna i Pass 1 (h=0 -> max 24 platser) åt Pass 2+ (h!=0 -> 8 platser).

Exakt en-variabels-isolerad mot p1_sublinear_voice:
  - Basvikter : base_weights_r3fas3_552 (step 2,697,009, 552 experter)
  - Livscykel : 36,864,000 tecken (18,000 steg: 6k Växt +8 [552->560] -> 6k Swap 8 -> 6k Mognad k=0)
  - Födsel    : wave_p1_voice, recombine=8, orth=0.85, energy_rescale=1, orphan_guided=1
  - Ändrad var: --resident 32 --deep-reserve 8 (kvot 24 + 8 istf 32 + 0)

Inbyggda parade referens- & korsutvärderingar (exakt samma 8/6/8 FolderEvaluator-block som Våg P & Q):
  1. p1_ref_eval_at_res32_q24_8  : fryst p1 utvärderad vid resident=32, deep_reserve=8 (ren nollskottsvinst vid 32)
  2. p1_ref_eval_at_res64_q48_16 : fryst p1 utvärderad vid resident=64, deep_reserve=16 (ren nollskottsvinst vid 64)
  3. q4_p1_quota_24_8            : tränad q4 utvärderad vid resident=32, deep_reserve=8 (+ loop_meter.py)
  4. q4_eval_at_res64_q48_16     : tränad q4 utvärderad vid resident=64, deep_reserve=16
  5. q4_eval_at_res64_flat       : tränad q4 utvärderad vid resident=64, deep_reserve=0 (rakt mot p1_ref_eval_at_res64)
"""
import fcntl, gc, json, math, os, re, shutil, subprocess, sys, time, traceback
import numpy as np
import yaml

BASE = "/opt/mini-agi/r4_code_bench"
PY = "python3"
REPO_V23 = f"{BASE}/repo_v23"
BASE_W = f"{BASE}/base_weights_r3fas3_552"
P1_FROZEN = f"{BASE}/p1_sublinear_voice/weights_frozen"

R4_TRN = f"{BASE}/r4_final64k_train"
R4_VAL = f"{BASE}/r4_final64k_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

LOG = f"{BASE}/r4_waveQ_q4_v23.log"
OUT = f"{BASE}/stageQ_q4_quota24_8_v23_results.json"
MARKER = f"{BASE}/stageQ_q4_quota24_8_v23_COMPLETE.marker"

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


def patch_arm_config(cfg_path, ctx_end, ctx_grow_every, grow_k, max_exp,
                     bmode="wave_p1_voice", recombine=8, orth=0.85, resident=32, deep_reserve=8):
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    c["model"]["context_end"] = int(ctx_end)
    c["model"]["context_step"] = 1
    c["model"]["context_grow_every_chars"] = int(ctx_grow_every)
    c["model"]["context_gain_min"] = -1.0
    c["pool"]["resident"] = int(resident)
    c["pool"]["deep_reserve"] = int(deep_reserve)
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


def patch_manifest_quota(w_dir, resident=32, deep_reserve=8):
    mp = f"{w_dir}/manifest.json"
    man = json.load(open(mp))
    man["cfg"]["pool_resident"] = int(resident)
    man["cfg"]["pool_deep_reserve"] = int(deep_reserve)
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


def eval_arm_v23(label, w_dir, r_dir, work_dir, resident_override=32, deep_reserve_override=8,
                 n_blocks_r4_4k=8, n_blocks_r4_8k=6, n_blocks_r3_4k=8,
                 run_loop_meter=False, save_summary_path=None):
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
    ram_capacity=256, ceiling=8192, read_only=True,
    deep_reserve={deep_reserve_override!r}
)
model.eval()
actual_eval_resident = int(pool.resident)
actual_deep_reserve = int(getattr(pool, "deep_reserve", 0) or 0)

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
train_res = int(man.get("cfg", {{}}).get("pool_resident", 32))
train_dr = int(man.get("cfg", {{}}).get("pool_deep_reserve", 0))
rec_chunk_pct = rec * 100.0
rec_32eq_pct = rec * (32.0 / max(train_res, 1)) * 100.0

eco = {{
    "n_experts": int(man.get("n_experts", 0)),
    "train_resident": train_res,
    "train_deep_reserve": train_dr,
    "eval_resident": actual_eval_resident,
    "eval_deep_reserve": actual_deep_reserve,
    "step": step_now,
    "read_chars": int(man.get("read_chars", 0)),
    "delta_chars": int(man.get("read_chars", 0)) - {START_CHARS},
    "context_now": int(man.get("context_now") or cfg.block),
    "n_eff_recent": round(n_eff, 2),
    "newborns_surviving_in_pool": int(nb_mask.sum()),
    "adults_count": int(ad_mask.sum()),
    "adults_active_05pct": int((rec_chunk_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mute_005pct": int((rec_chunk_pct[ad_mask] < 0.05).sum()) if ad_mask.any() else 0,
    "adults_active_05pct_32eq": int((rec_32eq_pct[ad_mask] >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mean_rec_pct": round(float(rec_chunk_pct[ad_mask].mean()), 3) if ad_mask.any() else None,
    "adults_median_rec_pct": round(float(np.median(rec_chunk_pct[ad_mask])), 3) if ad_mask.any() else None,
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
    "eval_deep_reserve": actual_deep_reserve,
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


def main():
    if os.path.exists(MARKER):
        print("stageQ_q4_quota24_8_v23 already COMPLETE — exiting.")
        return
    lock_fd = os.open(f"{BASE}/run_r4_waveQ_q4_v23.lock", os.O_RDWR | os.O_CREAT, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("run_r4_waveQ_q4_v23 already running (flock held) — exiting.")
        return
    lock_fh.seek(0); lock_fh.truncate(); lock_fh.write(f"{os.getpid()}\n"); lock_fh.flush()

    log("==========================================================================")
    log("STARTAR NATTARM q4_p1_quota_24_8 (repo_v23: resident=32, deep_reserve=8 => 24+8)")
    log("==========================================================================")

    results = json.load(open(OUT)) if os.path.exists(OUT) else {}

    def save():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Step 0a: Paired zero-shot evals of frozen p1 at (32, dr=8) and (64, dr=16) (~6 min total)
    for ref_key, res_ov, dr_ov in [
        ("p1_ref_eval_at_res32_q24_8", 32, 8),
        ("p1_ref_eval_at_res64_q48_16", 64, 16),
    ]:
        if ref_key not in results and os.path.isdir(P1_FROZEN):
            log(f"[{ref_key}] Running paired zero-shot FolderEvaluator on p1 (res={res_ov}, dr={dr_ov})...")
            r_dir_tmp = f"{BASE}/_eval_{ref_key}"
            ev_res = eval_arm_v23(
                ref_key, P1_FROZEN, REPO_V23, r_dir_tmp,
                resident_override=res_ov, deep_reserve_override=dr_ov,
                run_loop_meter=False, save_summary_path=f"{r_dir_tmp}/summary.json"
            )
            results[ref_key] = ev_res
            save()
            log(f"[{ref_key}] DONE! R4_c18@4k={ev_res['r4_comp18_4096']:.4f} | R4_c18@8k={ev_res['r4_comp18_8192']:.4f} | focus6@8k={ev_res['r4_focus6_8192']:.4f} | R3_ret={ev_res['r3_retention_comp11_4096']:.4f}")

    # Step 1: Full 18,000-step lifecycle training of q4_p1_quota_24_8
    arm_name = "q4_p1_quota_24_8"
    arm_dir = f"{BASE}/{arm_name}"
    w_dir = f"{arm_dir}/weights"
    r_dir = f"{arm_dir}/repo"
    frozen_dir = f"{arm_dir}/weights_frozen"
    eval_out = f"{arm_dir}/eval_summary.json"

    os.makedirs(arm_dir, exist_ok=True)
    if not os.path.exists(f"{r_dir}/train.py"):
        log(f"[{arm_name}] Cloning repo_v23 -> {r_dir}")
        shutil.copytree(REPO_V23, r_dir)
        os.makedirs(f"{r_dir}/runs", exist_ok=True)

    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{arm_name}] Cloning base_weights_r3fas3_552 -> {w_dir} (+ chmod u+w)")
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_manifest_quota(w_dir, resident=32, deep_reserve=8)
    patch_arm_config(f"{r_dir}/config.yaml", ctx_end=8192, ctx_grow_every=16384,
                     grow_k=1, max_exp=560, bmode="wave_p1_voice", recombine=8, resident=32, deep_reserve=8)

    man_now = json.load(open(f"{w_dir}/manifest.json"))
    already_read = max(0, int(man_now.get("read_chars", START_CHARS)) - START_CHARS)
    done_steps = max(0, int(man_now.get("step", START_STEP)) - START_STEP)
    rem_chars = CHARS_18K - already_read

    life_cli = [
        "--resident", "32",
        "--deep-reserve", "8",
        "--grow-every", "1536000",
        "--grow-k", "1" if done_steps < 12000 else "0",
        "--max-experts", "560",
        "--max-disk-gb", "25.0",
        "--prune-policy", "live",
        "--ceiling-turn-mod", "1",
        "--maturation-after-steps", str(max(1, 12000 - done_steps)),
        "--birth-trial-steps", "4500",
        "--birth-recombine", "8",
        "--birth-energy-rescale", "1",
        "--birth-orth-weight", "0.85",
        "--birth-gate-parents", "0.0",
        "--birth-mode", "wave_p1_voice",
    ] + list(SYNERGY_BASE)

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

        log(f"[{arm_name}] STARTING TRAIN (quota 24+8, rem={rem_chars:,}): {' '.join(cmd)}")
        t0 = time.time()
        with open(f"{arm_dir}/train.log", "a") as lf:
            rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
        elapsed_min = (time.time() - t0) / 60.0
        log(f"[{arm_name}] Train exited rc={rc} in {elapsed_min:.1f} min ({elapsed_min/60.0:.2f} h)")
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] train.py failed with rc={rc}")

    if not os.path.exists(frozen_dir):
        shutil.copytree(w_dir, frozen_dir, copy_function=os.link)
        subprocess.run(["chmod", "-R", "a-w", frozen_dir], check=True)
        log(f"[{arm_name}] Frozen final weights -> {frozen_dir}")

    # Evaluate q4 at (32, dr=8) + loop_meter, and cross-eval at (64, dr=16) and (64, dr=0)
    if arm_name not in results:
        res_q4 = eval_arm_v23(
            arm_name, w_dir, r_dir, arm_dir,
            resident_override=32, deep_reserve_override=8,
            run_loop_meter=True, save_summary_path=eval_out
        )
        results[arm_name] = res_q4
        save()
        ec = res_q4["ecology"]
        log(
            f"[{arm_name}] DONE! R4_c18@4k={res_q4['r4_comp18_4096']:.4f} | R4_c18@8k={res_q4['r4_comp18_8192']:.4f} | "
            f"focus6@8k={res_q4['r4_focus6_8192']:.4f} | R3_ret={res_q4['r3_retention_comp11_4096']:.4f} | "
            f"adults={ec['adults_active_05pct']}/{ec['adults_count']} (gate={ec['adults_mean_gate']}, cos={ec['newborns_router_max_cos_mean']}) | "
            f"loops={res_q4.get('loops_written_72')}/72 | TP6={res_q4.get('tp6')} | cps={res_q4['telemetry']['mean_char_per_s']}"
        )

    for xkey, xres, xdr in [
        ("q4_eval_at_res64_q48_16", 64, 16),
        ("q4_eval_at_res64_flat", 64, 0),
    ]:
        if xkey not in results:
            log(f"[{xkey}] Running cross-eval of q4 at resident={xres}, deep_reserve={xdr}...")
            xd = f"{arm_dir}/_xeval_{xkey}"
            xr = eval_arm_v23(xkey, frozen_dir, r_dir, xd, resident_override=xres, deep_reserve_override=xdr,
                              run_loop_meter=False, save_summary_path=f"{xd}/summary.json")
            results[xkey] = xr
            save()
            log(f"[{xkey}] DONE! R4_c18@4k={xr['r4_comp18_4096']:.4f} | R4_c18@8k={xr['r4_comp18_8192']:.4f} | focus6@8k={xr['r4_focus6_8192']:.4f} | R3_ret={xr['r3_retention_comp11_4096']:.4f}")

    with open(MARKER, "w") as mf:
        mf.write(json.dumps({"completed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "keys": list(results.keys())}, indent=2) + "\n")
    log(f"NATTARM q4 KLAR: keys={list(results.keys())}")


if __name__ == "__main__":
    main()
