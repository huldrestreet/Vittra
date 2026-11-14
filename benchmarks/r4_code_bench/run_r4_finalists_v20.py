#!/usr/bin/env python3
"""
run_r4_finalists_v20.py — Runda 4 Slutkandidat-svit (24h-armar pa base_weights_r3fas3_552 + repo_v20)

Armstege (strikt EN andrad variabel per steg, alla ovriga parametrar 100% konstanta):
  0a. f0a_r4_unjoined         : 4,500 steg (9.22M) @ ctx=4096, k=0, passage_joint=0
  0b. f0b_r4_passage_joint    : 4,500 steg (9.22M) @ ctx=4096, k=0, passage_joint=1
      -> Regel R-F0 laser PASSAGE_JOINT (1 om in_doc <= f0a + 0.004, annars 0) som konstant for F1..F5!
  1.  f1_ctrl_ctx4096         : 54,000 steg (110.59M, ~21h) 4096-Kontroll (3-fas 552->564, alla tillagg AV)
  2.  f2_ctrl_ctx8192         : 54,000 steg (110.59M, ~24h) 8192-Baslinje (mjuk ctx 4096->8192 via grow_every=16384)
  3.  f3_synergy_ctx8192      : 54,000 steg (110.59M, ~24h) F2 + Orphan + Adaptiv LP16/0.35 + slotsakrad grad_accum=2
  4.  f4_titans_mag_ctx8192   : 54,000 steg (110.59M, ~24.5h) F3 + Titans-MAG (fixad 1x kausal fonsterinlasning!)
  5.  f5_loop_lora_ctx8192    : 54,000 steg (110.59M, ~24h) F3 + OpenFable Loop-LoRA (r=8 per tankevarv!)
"""
import argparse, gc, json, math, os, re, shutil, subprocess, sys, time, traceback
import numpy as np
import yaml

BASE = "/home/tomtom/r4_code_bench"
PY = "/home/tomtom/labb-venv/bin/python"
REPO_V20 = f"{BASE}/repo_v20"
BASE_W = f"{BASE}/base_weights_r3fas3_552"

R4_TRN = f"{BASE}/r4_frozen19_train"
R4_VAL = f"{BASE}/r4_frozen19_val"
R3_VAL = "/opt/mini-agi/runda3_cl_val"

LOG = f"{BASE}/r4_finalists_v20.log"
OUT = f"{BASE}/stageF_finalists_v20_results.json"
MARKER = f"{BASE}/stageF_finalists_v20_COMPLETE.marker"

START_STEP = 2697009
START_CHARS = 1505437696
START_EXP = 552

CHARS_F0 = 9_216_000        # 4,500 steps * 2048
CHARS_24H = 110_592_000     # 54,000 steps * 2048 (18k Grow +12 -> 18k Swap 12 -> 18k Maturation k=0)

K1_R3 = ["en-chatt-r3", "en-reasoning-r3", "en-stories-r3", "en-wiki-r3"]
K2_R3 = ["sv-wiki-r3", "sv-web-r3", "en-edu-r3"]
K3_R3 = ["sv-matte-r3", "en-matte-r3", "sv-chatt-r3", "sv-en-par-r3"]
C11_R3 = K1_R3 + K2_R3 + K3_R3


def log(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def patch_arm_config(cfg_path, ctx_end, ctx_grow_every, grow_k, max_exp, recombine=8, orth=0.85):
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    c["model"]["context_end"] = int(ctx_end)
    c["model"]["context_step"] = 1
    c["model"]["context_grow_every_chars"] = int(ctx_grow_every)
    c["data"]["passage"] = 65536
    c["data"]["lane_schedule"] = "equal"
    c["growth"]["every_chars"] = 3_072_000
    c["growth"]["k"] = int(grow_k)
    c["growth"]["max_experts"] = int(max_exp)
    c["growth"]["max_disk_gb"] = 25.0
    c["growth"]["birth_recombine"] = int(recombine)
    c["growth"]["birth_orth_weight"] = float(orth)
    c["growth"]["birth_energy_rescale"] = True
    c["growth"]["birth_gate_parents"] = 0.0
    with open(cfg_path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)


def parse_telemetry(arm_dir):
    tlog = f"{arm_dir}/train.log"
    slog = f"{arm_dir}/repo/runs/samples.txt"
    info = {
        "before_val": None,
        "after_val": None,
        "new_regime_events": 0,
        "rates": [],
        "ctx_trajectory": [],
        "mean_char_per_s": None,
        "mean_grad_norm": None,
    }
    if os.path.exists(tlog):
        txt = open(tlog, errors="ignore").read()
        mb = re.search(r"before:\s+([0-9.]+)", txt)
        ma = re.search(r"after:\s+([0-9.]+)", txt)
        if mb:
            info["before_val"] = float(mb.group(1))
        if ma:
            info["after_val"] = float(ma.group(1))
        info["new_regime_events"] = len(re.findall(r"new regime", txt))
    if os.path.exists(slog):
        stxt = open(slog, errors="ignore").read()
        blocks = re.split(r"={50,}\n(?=step )", stxt)
        cps_list, gn_list = [], []
        for b in blocks[1:]:
            hdr = b.split("\n--- ")[0]
            mr = re.search(r"rate\s+x([0-9.]+)", hdr)
            mc = re.search(r"window\s+([0-9,]+)", hdr)
            ms = re.search(r"reading\s+([0-9,]+)\s+char/s", hdr)
            mg = re.search(r"grad\s+([0-9.]+)", hdr)
            if mr:
                info["rates"].append(float(mr.group(1)))
            if mc:
                info["ctx_trajectory"].append(int(mc.group(1).replace(",", "")))
            if ms:
                cps_list.append(float(ms.group(1).replace(",", "")))
            if mg:
                gn_list.append(float(mg.group(1)))
        if cps_list:
            info["mean_char_per_s"] = round(float(np.mean(cps_list)), 1)
        if gn_list:
            info["mean_grad_norm"] = round(float(np.mean(gn_list)), 4)
        if info["rates"]:
            info["rate_start"] = info["rates"][0]
            info["rate_end"] = info["rates"][-1]
            info["rate_min"] = min(info["rates"])
    return info


def eval_finalist_arm(arm_name, w_dir, r_dir, n_blocks_r4_4k=8, n_blocks_r4_8k=6, n_blocks_r3_4k=8, run_loop_meter=True):
    """Komplett 5-axlars utvärdering med strikt RAM/VRAM-frigörning."""
    arm_dir = os.path.dirname(w_dir)
    eval_out = f"{arm_dir}/eval_summary.json"
    meter_dir = f"{arm_dir}/loop_meter"

    lm_data = {}
    if run_loop_meter:
        log(f"[{arm_name}] Running tools/loop_meter.py -> {meter_dir}")
        t0 = time.time()
        with open(f"{arm_dir}/loop_meter.log", "w") as mf:
            subprocess.run(
                [PY, "tools/loop_meter.py", "--weights", w_dir, "--held-out", R3_VAL, "--out", meter_dir],
                cwd=r_dir, stdout=mf, stderr=subprocess.STDOUT, check=False,
            )
        log(f"[{arm_name}] loop_meter.py finished in {time.time() - t0:.1f}s")
        rep_json = f"{meter_dir}/report.json"
        if os.path.exists(rep_json):
            lm_data = json.load(open(rep_json))

    eval_script = f"{arm_dir}/_run_eval_probe.py"
    with open(eval_script, "w") as ef:
        ef.write(f"""import gc, json, math, os, sys
import numpy as np
import torch

os.chdir({r_dir!r})
sys.path.insert(0, {r_dir!r})
from train import build_paged
from minagi.precision import set_compute_dtype, amp
from minagi.stream import FolderEvaluator, FileReader

device = torch.device("cuda")
set_compute_dtype("bf16")

model, cfg, pool, man = build_paged({w_dir!r}, device, ram_capacity=128, ceiling=8192, read_only=True)
model.eval()
eot_id = 258  # <|endoftext|> fallback check via tokenizer below
try:
    from minagi.tokenizer import load_tokenizer
    tok = load_tokenizer()
    eot_ids = tok.encode("<|endoftext|>").ids
    if len(eot_ids) == 1:
        eot_id = int(eot_ids[0])
except Exception:
    pass

# 1. R4 @ ctx=4096 + in_doc vs boundary chunk split (E63)
ev4 = FolderEvaluator(model, {R4_VAL!r}, chunk=2048, context=4096, device=device)
r4_4k = {{}}
in_doc_by_lane, bound_by_lane = {{}}, {{}}
with torch.no_grad():
    for ln in sorted(ev4.groups.keys()):
        texts = ev4._texts(ln, {int(n_blocks_r4_4k)})
        blks, ind, bnd = [], [], []
        for data in texts:
            if getattr(model, "titans_mem", None) is not None:
                model.titans_mem.reset_state()
            r = FileReader(model, data, ln, 2048, 4096, device)
            got = []
            while len(got) < ev4.per and not r.done():
                seg = data[r.pos:r.pos + 2049]
                has_eot = bool(np.any(seg == eot_id) or np.any(seg >= 256))
                l = r.step(learn=False)
                if l is None:
                    break
                lv = float(l)
                got.append(lv)
                if has_eot:
                    bnd.append(lv)
                else:
                    ind.append(lv)
            if got:
                blks.append(float(np.mean(got)))
        r4_4k[ln] = round(float(np.mean(blks)), 6)
        if ind:
            in_doc_by_lane[ln] = float(np.mean(ind))
        if bnd:
            bound_by_lane[ln] = float(np.mean(bnd))

# 2. R4 @ ctx=8192
ev8 = FolderEvaluator(model, {R4_VAL!r}, chunk=2048, context=8192, device=device)
r4_8k = {{}}
with torch.no_grad():
    for ln in sorted(ev8.groups.keys()):
        texts = ev8._texts(ln, {int(n_blocks_r4_8k)})
        losses = [float(np.mean(ev8.score_block(t, ln))) for t in texts]
        r4_8k[ln] = round(float(np.mean(losses)), 6)

# 3. R3 Retention @ ctx=4096
ev_r3 = FolderEvaluator(model, {R3_VAL!r}, chunk=2048, context=4096, device=device)
r3_4k = {{}}
with torch.no_grad():
    for ln in sorted(ev_r3.groups.keys()):
        texts = ev_r3._texts(ln, {int(n_blocks_r3_4k)})
        losses = [float(np.mean(ev_r3.score_block(t, ln))) for t in texts]
        r3_4k[ln] = round(float(np.mean(losses)), 6)

# 4. Module-specific diagnostics (Titans cross-8k-window gain & Loop-LoRA per-step rms)
extra_mod = {{}}
if getattr(model, "titans_mem", None) is not None:
    w_rms = float(model.titans_mem.w_out.weight.detach().float().pow(2).mean().sqrt().item())
    carried_l, reset_l = [], []
    with torch.no_grad():
        for ln in sorted(ev8.groups.keys()):
            if ln.startswith("huset"):
                continue
            for fn in ev8.groups[ln][:2]:
                arr = ev8._as_stream(fn)
                if len(arr) >= 12289:
                    # Carried across 8192 boundary into [8192:12288]
                    model.titans_mem.reset_state()
                    rc = FileReader(model, arr[:12289], ln, 2048, 8192, device)
                    for _ in range(4):
                        rc.step(learn=False)
                    lc = [ float(rc.step(learn=False)) for _ in range(2) ]
                    # Reset at 8192 boundary
                    model.titans_mem.reset_state()
                    rr = FileReader(model, arr[8192:12289], ln, 2048, 8192, device)
                    lr_ = [ float(rr.step(learn=False)) for _ in range(2) ]
                    carried_l.append(float(np.mean(lc)))
                    reset_l.append(float(np.mean(lr_)))
                    break
    extra_mod["titans_w_out_rms"] = round(w_rms, 6)
    if carried_l:
        extra_mod["titans_carried_after_8k"] = round(float(np.mean(carried_l)), 6)
        extra_mod["titans_reset_after_8k"] = round(float(np.mean(reset_l)), 6)
        extra_mod["titans_cross_8k_gain_nats"] = round(float(np.mean(carried_l) - np.mean(reset_l)), 6)

if getattr(model, "loop_lora_b", None) is not None:
    b_rms = model.loop_lora_b.detach().float().pow(2).mean(dim=(1, 2)).sqrt().cpu().tolist()
    extra_mod["loop_lora_b_rms_mean"] = round(float(np.mean(b_rms)), 6)
    extra_mod["loop_lora_b_rms_per_pass"] = [round(x, 6) for x in b_rms]

# 5. Ecology & newborn survival from manifest telemetry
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
eco = {{
    "n_experts": int(man.get("n_experts", 0)),
    "step": step_now,
    "read_chars": int(man.get("read_chars", 0)),
    "delta_chars": int(man.get("read_chars", 0)) - {START_CHARS},
    "context_now": int(man.get("context_now") or cfg.block),
    "n_eff_recent": round(n_eff, 2),
    "newborns_surviving_in_pool": int(nb_mask.sum()),
    "adults_count": int(ad_mask.sum()),
    "adults_active_05pct": int((rec[ad_mask] * 100.0 >= 0.5).sum()) if ad_mask.any() else 0,
    "adults_mean_rec_pct": round(float(rec[ad_mask].mean() * 100.0), 3) if ad_mask.any() else None,
    "adults_min_rec_pct": round(float(rec[ad_mask].min() * 100.0), 3) if ad_mask.any() else None,
    "adults_mean_gate": round(float(gates[ad_mask].mean()), 5) if (ad_mask.any() and len(gates) == len(rec)) else None,
}}

c18_keys = [k for k in sorted(r4_4k.keys()) if not k.startswith("huset")]
ind_c18 = [v for k, v in in_doc_by_lane.items() if not k.startswith("huset")]
bnd_c18 = [v for k, v in bound_by_lane.items() if not k.startswith("huset")]

res = {{
    "r4_comp18_4096": round(float(np.mean([r4_4k[k] for k in c18_keys])), 6),
    "r4_all19_4096": round(float(np.mean(list(r4_4k.values()))), 6),
    "r4_comp18_8192": round(float(np.mean([r4_8k[k] for k in c18_keys])), 6),
    "r4_all19_8192": round(float(np.mean(list(r4_8k.values()))), 6),
    "e63_in_doc_comp18": round(float(np.mean(ind_c18)), 6) if ind_c18 else None,
    "e63_boundary_comp18": round(float(np.mean(bnd_c18)), 6) if bnd_c18 else None,
    "r3_retention_comp11_4096": round(float(np.mean([r3_4k[k] for k in {C11_R3!r}])), 6),
    "r3_k1_4096": round(float(np.mean([r3_4k[k] for k in {K1_R3!r}])), 6),
    "r3_k2_4096": round(float(np.mean([r3_4k[k] for k in {K2_R3!r}])), 6),
    "r3_k3_4096": round(float(np.mean([r3_4k[k] for k in {K3_R3!r}])), 6),
    "r4_per_lane_4096": r4_4k,
    "r4_per_lane_8192": r4_8k,
    "r3_per_lane_4096": r3_4k,
    "ecology": eco,
    "module_diagnostics": extra_mod,
}}

if hasattr(pool, "tiers") and hasattr(pool.tiers, "ram"):
    pool.tiers.ram.clear()
pool._sites = []
del model, pool, ev4, ev8, ev_r3
gc.collect()
torch.cuda.empty_cache()

print("FINALIST_JSON:" + json.dumps(res))
""")

    out = subprocess.check_output([PY, "-u", eval_script], cwd=r_dir, text=True)
    os.remove(eval_script)
    parsed = None
    for line in out.splitlines():
        if line.startswith("FINALIST_JSON:"):
            parsed = json.loads(line[len("FINALIST_JSON:"):])
            break
    if parsed is None:
        raise RuntimeError(f"[{arm_name}] Missing FINALIST_JSON in eval output")

    if lm_data:
        parsed["loop_meter"] = lm_data
        op = lm_data.get("openings_all", {})
        fd = lm_data.get("feeding_all", {})
        cp = lm_data.get("copying_all", {})
        parsed["loops_written_72"] = op.get("loops_written")
        parsed["rep8_written"] = op.get("rep8_written")
        parsed["tp1"] = fd.get("TP", [None])[0] if fd.get("TP") else None
        parsed["tp6"] = fd.get("TP", [None])[-1] if fd.get("TP") else None
        parsed["intended_kept"] = cp.get("intended_kept")

    parsed["telemetry"] = parse_telemetry(arm_dir)
    with open(eval_out, "w") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)
    return parsed


def run_arm(arm_name, total_chars, extra_cli, ctx_end=4096, ctx_grow_every=100_000,
            grow_k=1, max_exp=564, run_loop_meter=True):
    arm_dir = f"{BASE}/{arm_name}"
    w_dir = f"{arm_dir}/weights"
    r_dir = f"{arm_dir}/repo"
    frozen_dir = f"{arm_dir}/weights_frozen"
    eval_out = f"{arm_dir}/eval_summary.json"

    # Skip if already completed and evaluated!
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
        log(f"[{arm_name}] Cloning repo_v20 -> {r_dir}")
        shutil.rmtree(r_dir, ignore_errors=True)
        shutil.copytree(REPO_V20, r_dir)
        os.makedirs(f"{r_dir}/runs", exist_ok=True)

    if not os.path.exists(f"{w_dir}/manifest.json"):
        log(f"[{arm_name}] Cloning base_weights_r3fas3_552 -> {w_dir} (+ chmod u+w)")
        shutil.rmtree(w_dir, ignore_errors=True)
        shutil.copytree(BASE_W, w_dir)
        subprocess.run(["chmod", "-R", "u+w", w_dir], check=True)

    patch_arm_config(f"{r_dir}/config.yaml", ctx_end=ctx_end, ctx_grow_every=ctx_grow_every,
                     grow_k=grow_k, max_exp=max_exp)

    man_now = json.load(open(f"{w_dir}/manifest.json"))
    already_read = max(0, int(man_now.get("read_chars", START_CHARS)) - START_CHARS)
    rem_chars = int(total_chars) - already_read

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
            "--passage", "65536",
            "--plasticity-fresh", "1" if already_read == 0 else "0",
            "--context-end", str(ctx_end),
            "--context-step", "1",
            "--context-grow-every", str(ctx_grow_every),
        ] + list(extra_cli)

        log(f"[{arm_name}] STARTING TRAIN (rem_chars={rem_chars:,} / {total_chars:,}): {' '.join(cmd)}")
        t0 = time.time()
        with open(f"{arm_dir}/train.log", "a") as lf:
            rc = subprocess.run(cmd, cwd=r_dir, stdout=lf, stderr=subprocess.STDOUT).returncode
        elapsed_min = (time.time() - t0) / 60.0
        log(f"[{arm_name}] Train exited rc={rc} in {elapsed_min:.1f} min ({elapsed_min/60.0:.2f} h)")
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] train.py failed with rc={rc}")
    else:
        log(f"[{arm_name}] Training quota already met ({already_read:,} >= {total_chars:,}), proceeding to freeze & eval")

    # Freeze finished checkpoint (Invariant 5: hardlink snapshot + read-only)
    if not os.path.exists(frozen_dir):
        shutil.copytree(w_dir, frozen_dir, copy_function=os.link)
        subprocess.run(["chmod", "-R", "a-w", frozen_dir], check=True)
        log(f"[{arm_name}] Frozen final weights -> {frozen_dir}")

    res = eval_finalist_arm(arm_name, w_dir, r_dir, run_loop_meter=run_loop_meter)
    log(
        f"[{arm_name}] DONE! R4_c18@4k={res['r4_comp18_4096']:.4f} | "
        f"R4_c18@8k={res['r4_comp18_8192']:.4f} | R3_ret@4k={res['r3_retention_comp11_4096']:.4f} | "
        f"loops={res.get('loops_written_72')} | TP6={res.get('tp6')} | ctx_end={res['ecology']['context_now']}"
    )
    return res


LIFE_54K = [
    "--grow-every", "3072000",
    "--grow-k", "1",
    "--max-experts", "564",
    "--max-disk-gb", "25.0",
    "--prune-policy", "live",
    "--ceiling-turn-mod", "1",
    "--maturation-after-steps", "36000",
    "--birth-trial-steps", "4500",
    "--birth-mode", "fork_v14",
    "--birth-recombine", "8",
    "--birth-energy-rescale", "1",
    "--birth-orth-weight", "0.85",
    "--birth-gate-parents", "0.0",
]

SYNERGY_FLAGS = [
    "--birth-orphan-guided", "1",
    "--loop-practice-every", "16",
    "--loop-practice-lambda", "0.35",
    "--loop-practice-reps", "6",
    "--loop-practice-adaptive", "1",
    "--grad-accum", "2",
    "--skip-train-halt-sync", "1",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-eval-only", action="store_true",
                    help="Dry-run eval_finalist_arm (1 block/lane) against base_weights_r3fas3_552 and exit")
    args = ap.parse_args()

    if args.smoke_eval_only:
        sb = "/tmp/smoke_eval_v20"
        shutil.rmtree(sb, ignore_errors=True)
        os.makedirs(f"{sb}/repo/runs", exist_ok=True)
        os.symlink(BASE_W, f"{sb}/weights")
        r = eval_finalist_arm("smoke_base_552", f"{sb}/weights", REPO_V20,
                              n_blocks_r4_4k=1, n_blocks_r4_8k=1, n_blocks_r3_4k=1, run_loop_meter=False)
        print("SMOKE_EVAL_OK:", json.dumps({
            "r4_comp18_4096": r["r4_comp18_4096"],
            "r4_comp18_8192": r["r4_comp18_8192"],
            "r3_retention_comp11_4096": r["r3_retention_comp11_4096"],
            "e63_in_doc_comp18": r["e63_in_doc_comp18"],
            "e63_boundary_comp18": r["e63_boundary_comp18"],
            "ecology": r["ecology"],
        }, indent=2))
        shutil.rmtree(sb, ignore_errors=True)
        return

    log("==========================================================================")
    log("STARTAR RUNDA 4 SLUTKANDIDATER (repo_v20 pa base_weights_r3fas3_552, 552 exp)")
    log("==========================================================================")

    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    failed = []

    def save():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Steg 0: E63 Kort forprov pa R4-shards (f0a unjoined vs f0b passage_joint, 2 x 4,500 steg)
    for f0_name, pj in [("f0a_r4_unjoined", 0), ("f0b_r4_passage_joint", 1)]:
        try:
            res = run_arm(
                f0_name, CHARS_F0,
                ["--grow-k", "0", "--max-experts", "552", "--skip-train-halt-sync", "1",
                 "--loop-practice-every", "0", "--passage-joint", str(pj)],
                ctx_end=4096, ctx_grow_every=100_000, grow_k=0, max_exp=552, run_loop_meter=False,
            )
            results[f0_name] = res
            save()
        except Exception as e:
            failed.append(f0_name)
            results[f0_name] = {"error": f"{type(e).__name__}: {e}"}
            log(f"FAILED [{f0_name}]: {e}\n{traceback.format_exc()[-1500:]}")
            save()

    # Beslutsregel R-F0: las PASSAGE_JOINT konstant genom samtliga 24h-armar F1..F5!
    pj_locked = 1
    if ("f0a_r4_unjoined" in results and "f0b_r4_passage_joint" in results
            and "e63_in_doc_comp18" in results["f0a_r4_unjoined"]
            and "e63_in_doc_comp18" in results["f0b_r4_passage_joint"]):
        ind_a = results["f0a_r4_unjoined"]["e63_in_doc_comp18"]
        ind_b = results["f0b_r4_passage_joint"]["e63_in_doc_comp18"]
        bnd_a = results["f0a_r4_unjoined"]["e63_boundary_comp18"]
        bnd_b = results["f0b_r4_passage_joint"]["e63_boundary_comp18"]
        if ind_b <= ind_a + 0.004:
            pj_locked = 1
        else:
            pj_locked = 0
        log(f"[BESLUT R-F0] in_doc: f0a={ind_a:.4f} vs f0b={ind_b:.4f} ({ind_b-ind_a:+.4f}) | "
            f"boundary: f0a={bnd_a:.4f} vs f0b={bnd_b:.4f} -> LASER --passage-joint {pj_locked} FOR F1..F5!")
    results["_locked_passage_joint"] = pj_locked
    save()

    pj_flag = ["--passage-joint", str(pj_locked)]

    # De 5 langa 24-timmars slutkandidaterna (54,000 steg = 110.59M tecken styck)
    finalists = [
        # F1: 4096-Kontroll (alla nya flaggor av, ctx=4096)
        ("f1_ctrl_ctx4096", dict(
            total_chars=CHARS_24H,
            extra_cli=LIFE_54K + pj_flag + ["--loop-practice-every", "0"],
            ctx_end=4096, ctx_grow_every=100_000, grow_k=1, max_exp=564,
        )),
        # F2: Alternativ 2 Baslinje (mjuk kontexttillvaxt 4096 -> 8192, i ovrigt 100% identisk med F1!)
        ("f2_ctrl_ctx8192", dict(
            total_chars=CHARS_24H,
            extra_cli=LIFE_54K + pj_flag + ["--loop-practice-every", "0"],
            ctx_end=8192, ctx_grow_every=16_384, grow_k=1, max_exp=564,
        )),
        # F3: Vinnarsynergi vid 8192 (F2 + Orphan + Adaptiv LP16/0.35 + slotsakrad grad_accum=2)
        ("f3_synergy_ctx8192", dict(
            total_chars=CHARS_24H,
            extra_cli=LIFE_54K + pj_flag + SYNERGY_FLAGS,
            ctx_end=8192, ctx_grow_every=16_384, grow_k=1, max_exp=564,
        )),
        # F4: Titans-MAG vid 8192 (F3 + --use-titans-mem 1, kausal 1x fonsterinlasning!)
        ("f4_titans_mag_ctx8192", dict(
            total_chars=CHARS_24H,
            extra_cli=LIFE_54K + pj_flag + SYNERGY_FLAGS + ["--use-titans-mem", "1"],
            ctx_end=8192, ctx_grow_every=16_384, grow_k=1, max_exp=564,
        )),
        # F5: OpenFable Loop-LoRA vid 8192 (F3 + --use-loop-lora 1)
        ("f5_loop_lora_ctx8192", dict(
            total_chars=CHARS_24H,
            extra_cli=LIFE_54K + pj_flag + SYNERGY_FLAGS + ["--use-loop-lora", "1"],
            ctx_end=8192, ctx_grow_every=16_384, grow_k=1, max_exp=564,
        )),
    ]

    for arm_name, kw in finalists:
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

    ok = [k for k in results if not k.startswith("_") and isinstance(results[k], dict) and "r4_comp18_8192" in results[k]]
    if len(ok) == 7 and not failed:
        with open(MARKER, "w") as f:
            json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": ok, "failed": failed}, f, indent=2)
    log(f"SLUTKANDIDAT-SVIT KLAR: ok={ok}, failed={failed}")


if __name__ == "__main__":
    main()
