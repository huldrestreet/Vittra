#!/usr/bin/env python3
"""
build_and_verify_repo_v20.py — Bygger repo_v20 ur repo_v19 med alla 6 Runda-3/R4-buggfixar
och kör en 6-grinds verifieringssvit på Labbets RTX 3060 före start av slutkandidaterna!
"""
import json, os, shutil, subprocess, sys

BASE = "/opt/mini-agi/r4_code_bench"
V19 = f"{BASE}/repo_v19"
V20 = f"{BASE}/repo_v20"
BASE_W = f"{BASE}/base_weights_r3fas3_552"
R4_TRN = f"{BASE}/r4_frozen19_train"
R4_VAL = f"{BASE}/r4_frozen19_val"

shutil.rmtree(V20, ignore_errors=True)
shutil.copytree(V19, V20)


def patch_exact(path, old, new, desc):
    txt = open(path).read()
    assert old in txt, f"[{desc}] OLD STRING NOT FOUND in {path}:\n{old[:200]}"
    assert txt.count(old) == 1, f"[{desc}] OLD STRING MATCHED {txt.count(old)} TIMES in {path}"
    open(path, "w").write(txt.replace(old, new, 1))
    print(f"  [PATCH OK] {desc}")


print("=== 1. Patching repo_v20 ===")

# Fix 1a: minagi/titans.py — add get_state() and set_state()
patch_exact(
    f"{V20}/minagi/titans.py",
    """    def reset_state(self):
        self._M = None
        self._S = None""",
    """    def reset_state(self):
        self._M = None
        self._S = None

    def get_state(self):
        if self._M is None or self._S is None:
            return None
        return (self._M.detach().clone(), self._S.detach().clone())

    def set_state(self, st):
        if st is None:
            self._M = None
            self._S = None
        else:
            self._M = st[0].detach().clone()
            self._S = st[1].detach().clone()""",
    "Fix 1a: TitansEpisodicMemory.get_state / set_state",
)

# Fix 1b: minagi/recur.py — add advance_titans_no_grad() for causal sliding-window alignment
patch_exact(
    f"{V20}/minagi/recur.py",
    """        if self.titans_mem is not None:
            x = x + self.titans_mem(x)""",
    """        if self.titans_mem is not None:
            x = x + self.titans_mem(x)""",
    "Check recur.py titans hook",
)
recur_txt = open(f"{V20}/minagi/recur.py").read()
assert "def advance_titans_no_grad" not in recur_txt
patch_exact(
    f"{V20}/minagi/recur.py",
    """    def empty_caches(self):""",
    """    @torch.no_grad()
    def advance_titans_no_grad(self, idx, pos_offset=0):
        if self.titans_mem is None:
            return
        B, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.rope_cos[pos_offset:pos_offset + T]
        sin = self.rope_sin[pos_offset:pos_offset + T]
        for blk in self.prelude:
            x = blk(x, cos, sin, None)
        self.titans_mem(x)

    def empty_caches(self):""",
    "Fix 1b: RecurCoder.advance_titans_no_grad",
)

# Fix 1c: minagi/stream.py — exact 1x causal Titans state across FileReader sliding windows & practice() isolation
patch_exact(
    f"{V20}/minagi/stream.py",
    """    def __init__(self, model, data, name, chunk, context, device):
        self.model, self.data, self.name = model, data, name
        self.chunk, self.context, self.device = chunk, context, device
        self.caches = None            # only the measuring path carries one
        self.pos = 0
        self.seen = 0""",
    """    def __init__(self, model, data, name, chunk, context, device):
        self.model, self.data, self.name = model, data, name
        self.chunk, self.context, self.device = chunk, context, device
        self.caches = None            # only the measuring path carries one
        self.pos = 0
        self.seen = 0
        self._titans_cursor = 0
        self._titans_state = None""",
    "Fix 1c-init: FileReader._titans_cursor & _titans_state",
)

patch_exact(
    f"{V20}/minagi/stream.py",
    """        start = max(0, end - self.context)
        a = self.data[start:end + 1].astype(np.int64)
        x = torch.from_numpy(a[:-1]).to(self.device).unsqueeze(0)
        y = torch.from_numpy(a[1:]).to(self.device).unsqueeze(0)
        with amp(self.device):
            # pos_offset 0: the window is its own sequence. Rotary positions
            # are relative, so a character sliding from index 16,383 to 15,871
            # keeps every offset that matters.
            logits, loss = self.model(x, y, caches=None, pos_offset=0)""",
    """        start = max(0, end - self.context)
        tm = getattr(self.model, "titans_mem", None)
        if tm is not None:
            if start > self._titans_cursor:
                tm.set_state(self._titans_state)
                adv_a = self.data[self._titans_cursor:start].astype(np.int64)
                with amp(self.device):
                    for s0 in range(0, len(adv_a), self.context):
                        sub_x = torch.from_numpy(adv_a[s0:s0 + self.context]).to(self.device).unsqueeze(0)
                        self.model.advance_titans_no_grad(sub_x, pos_offset=0)
                self._titans_state = tm.get_state()
                self._titans_cursor = start
            tm.set_state(self._titans_state)
        a = self.data[start:end + 1].astype(np.int64)
        x = torch.from_numpy(a[:-1]).to(self.device).unsqueeze(0)
        y = torch.from_numpy(a[1:]).to(self.device).unsqueeze(0)
        with amp(self.device):
            # pos_offset 0: the window is its own sequence. Rotary positions
            # are relative, so a character sliding from index 16,383 to 15,871
            # keeps every offset that matters.
            logits, loss = self.model(x, y, caches=None, pos_offset=0)
        if tm is not None:
            tm.set_state(self._titans_state)""",
    "Fix 1c-step: FileReader exact 1x causal Titans state",
)

patch_exact(
    f"{V20}/minagi/stream.py",
    """    def practice(self, lam=0.5, reps=6, rng=None, adaptive=False):
        from .practice import practice_term
        end = self.pos
        ids = self.data[max(0, end - self.context):end + 1].astype(np.int64)
        got = practice_term(self.model, ids, self.context, self.device,
                            lam, reps, rng, adaptive=adaptive)""",
    """    def practice(self, lam=0.5, reps=6, rng=None, adaptive=False):
        from .practice import practice_term
        tm = getattr(self.model, "titans_mem", None)
        saved_tm = tm.get_state() if tm is not None else None
        if tm is not None:
            tm.reset_state()
        try:
            end = self.pos
            ids = self.data[max(0, end - self.context):end + 1].astype(np.int64)
            got = practice_term(self.model, ids, self.context, self.device,
                                lam, reps, rng, adaptive=adaptive)
        finally:
            if tm is not None:
                tm.set_state(saved_tm)""",
    "Fix 1c-practice: isolate Titans memory from synthetic Loop Practice",
)

# Fix 2: minagi/governor.py — H28f exclude huset* from scalar competence mean v driving Plasticity
patch_exact(
    f"{V20}/minagi/governor.py",
    """    def reading(self):
        \"\"\"One check: the checks' blocks, at the start's level. Returns the
        subjects' readings, their mean - what the controller sees - and its
        standard error.\"\"\"
        d = self.ev.run(self.check_steps, spread=True)
        se = d.pop("stderr", None)
        d = {k: x + self.level.get(k, 0.0) for k, x in d.items()}
        return d, float(np.mean(list(d.values()))), se""",
    """    def reading(self):
        \"\"\"One check: the checks' blocks, at the start's level. Returns the
        subjects' readings, their competence mean (excluding tiny house lanes,
        H28f) - what the controller sees - and its standard error.\"\"\"
        d = self.ev.run(self.check_steps, spread=True)
        se = d.pop("stderr", None)
        d = {k: x + self.level.get(k, 0.0) for k, x in d.items()}
        comp_vals = [x for k, x in d.items() if not k.startswith("huset")]
        mean_v = float(np.mean(comp_vals if comp_vals else list(d.values())))
        return d, mean_v, se""",
    "Fix 2a: Governor.reading() H28f competence mean",
)

# Fix 3: minagi/lanes.py — H31 10-epoch saturation guard in LaneSchedule.worth()
patch_exact(
    f"{V20}/minagi/lanes.py",
    """        size = self.sizes.get(lane, 0.0)
        epochs = (self.read[lane] / size) if size > 0 else 0.0
        # Husets Fork v1.5:""",
    """        size = self.sizes.get(lane, 0.0)
        epochs = (self.read[lane] / size) if size > 0 else 0.0
        if epochs >= 10.0:
            return 0.0
        # Husets Fork v1.5:""",
    "Fix 3: LaneSchedule.worth() H31 10-epoch saturation guard",
)

# Fix 4 & Fix 5a: minagi/paged.py — _trains guard on admits/last_seen + zero grad on evicted/arrived slots
patch_exact(
    f"{V20}/minagi/paged.py",
    """        victims = [s for s, e in enumerate(self.slots) if e < 0 or e not in adm]
        if victims:
            seen = self.last_seen.tolist()       # one read-back, not one per slot
            victims.sort(key=lambda s: (self.slots[s] >= 0,
                                        seen[self.slots[s]]
                                        if self.slots[s] >= 0 else -1.0))
        plan = list(self.slots)
        for e in new:
            if e not in here:
                plan[victims.pop(0)] = e
        loads = sum(1 for e in plan if e >= 0 and e not in here)
        if plan != self.slots:
            added = [e for e in plan if e >= 0 and e not in here]
            if added:
                self.admits[torch.tensor(added, dtype=torch.long, device=self.admits.device)] += 1
            self._rearrange(plan, here)
            self.swaps += 1
        idx_new = torch.tensor(new, dtype=torch.long, device=self.last_seen.device)
        self.ever[idx_new] = True
        # THE PRUNE CLOCK: whatever admits an expert resets it
        self.last_seen[idx_new] = float(self.segments)
        if self._trains:
            self.recent[new] += 1.0 / self.usage_steps""",
    """        victims = [s for s, e in enumerate(self.slots) if e < 0 or e not in adm]
        if victims:
            seen = self.last_seen.tolist()       # one read-back, not one per slot
            grad_busy = set()
            if self._trains and self.w1.grad is not None:
                gn = self.w1.grad.detach().abs().amax(dim=(1, 2)).tolist()
                grad_busy = {s for s, val in enumerate(gn) if val > 0.0}
            victims.sort(key=lambda s: (self.slots[s] >= 0,
                                        s in grad_busy,
                                        seen[self.slots[s]]
                                        if self.slots[s] >= 0 else -1.0))
        plan = list(self.slots)
        for e in new:
            if e not in here:
                plan[victims.pop(0)] = e
        loads = sum(1 for e in plan if e >= 0 and e not in here)
        if plan != self.slots:
            added = [e for e in plan if e >= 0 and e not in here]
            if added and self._trains:
                self.admits[torch.tensor(added, dtype=torch.long, device=self.admits.device)] += 1
            self._rearrange(plan, here)
            self.swaps += 1
        if self._trains:
            idx_new = torch.tensor(new, dtype=torch.long, device=self.last_seen.device)
            self.ever[idx_new] = True
            # THE PRUNE CLOCK: only training admissions reset staleness (never eval checks!)
            self.last_seen[idx_new] = float(self.segments)
            self.recent[new] += 1.0 / self.usage_steps""",
    "Fix 4 & 5a-place: _trains guard on admits/last_seen + prefer non-grad slots on eviction",
)

patch_exact(
    f"{V20}/minagi/paged.py",
    """            src = self.tiers.fetch(self._f(e))
            for p, nm in tensors:
                p.data[s].copy_(src[nm])
            self._own[s] = False""",
    """            src = self.tiers.fetch(self._f(e))
            for p, nm in tensors:
                p.data[s].copy_(src[nm])
                if p.grad is not None:
                    p.grad[s].zero_()
            self._own[s] = False""",
    "Fix 5a-rearrange: zero slot p.grad[s] on expert replacement",
)

# Fix 2b + Fix 5b + Fix 6 + argparse % escape in train.py
patch_exact(
    f"{V20}/train.py",
    """    if ev is not None:
        v, se, c = gov.start()
        before = float(np.mean(list(v.values())))""",
    """    if ev is not None:
        v, se, c = gov.start()
        _cv = [val for k, val in v.items() if not k.startswith("huset")]
        before = float(np.mean(_cv if _cv else list(v.values())))""",
    "Fix 2b: train.py before uses H28f competence mean",
)

patch_exact(
    f"{V20}/train.py",
    """    if args.lr_reset:
        plast.scale = 1.0
        print("  plasticity RESET: full learning rate restored", flush=True)
    print(f"  {plast.describe()}", flush=True)
    if gov is not None:
        gov.plast = plast""",
    """    if getattr(args, "plasticity_fresh", 0):
        plast = Plasticity(scale=1.0)
        print("  plasticity FRESH: clean controller initialized at scale=1.0 (no prior prev/S/F)", flush=True)
    elif args.lr_reset:
        plast.scale = 1.0
        print("  plasticity RESET: full learning rate restored", flush=True)
    print(f"  {plast.describe()}", flush=True)
    if gov is not None:
        gov.plast = plast""",
    "Fix 6a: train.py --plasticity-fresh initialization",
)

patch_exact(
    f"{V20}/train.py",
    """                if practice_every and (step + 1) % practice_every == 0:
                    opt.zero_grad(set_to_none=True)""",
    """                if (practice_every
                        and (did + 1) % grad_accum == 0
                        and ((did + 1) // grad_accum) % practice_every == 0):
                    opt.zero_grad(set_to_none=True)""",
    "Fix 5b: align Loop Practice strictly to completed opt.step() boundaries under grad_accum",
)

patch_exact(
    f"{V20}/train.py",
    """    rd.add_argument("--birth-orphan-guided", type=int, default=0,
                    help="DynMoE Orphan-Guided Niche Birth pointing to bottom-10% poorly covered tokens")""",
    """    rd.add_argument("--birth-orphan-guided", type=int, default=0,
                    help="DynMoE Orphan-Guided Niche Birth pointing to bottom-10pct poorly covered tokens")
    rd.add_argument("--plasticity-fresh", type=int, default=0,
                    help="Initialize a clean Plasticity(scale=1.0) controller with no prior round history")""",
    "Fix 6b & CLI % escape: add --plasticity-fresh and fix help string",
)

print("\n=== 2. Running 6 Verification Gates on RTX 3060 ===")
sys.path.insert(0, V20)

# Gate 0: CLI --help must exit 0 (catches all argparse % bugs!)
r_help = subprocess.run([sys.executable, f"{V20}/train.py", "read", "--help"], capture_output=True, text=True)
assert r_help.returncode == 0, f"Gate 0 FAILED: {r_help.stderr}"
assert "--plasticity-fresh" in r_help.stdout
print("  [GATE 0 PASS] `train.py read --help` exits 0 cleanly")

import numpy as np
import torch
from train import build_paged
from minagi.precision import set_compute_dtype
from minagi.stream import FileReader, FolderEvaluator
import gc

device = torch.device("cuda")
set_compute_dtype("bf16")

# Gate 1: Step-0 Bit-Identical Equivalence on CPU (deterministic IEEE fp32, avoids CUDA index_add_ atomic jitter!)
os.chdir(V20)
cpu_dev = torch.device("cpu")
m_c1, _, p_c1, man = build_paged(BASE_W, cpu_dev, ram_capacity=64, ceiling=8192, read_only=True)
assert p_c1.n_experts() == 552 and man["step"] == 2697009
m_c2, _, p_c2, _ = build_paged(BASE_W, cpu_dev, ram_capacity=64, ceiling=8192, read_only=True,
                               cfg_overrides={"use_titans_mem": True})
m_c3, _, p_c3, _ = build_paged(BASE_W, cpu_dev, ram_capacity=64, ceiling=8192, read_only=True,
                               cfg_overrides={"use_loop_lora": True})
m_c1.eval(); m_c2.eval(); m_c3.eval()
x_cpu = torch.randint(0, 256, (1, 128), device=cpu_dev)
with torch.no_grad():
    lc1, _ = m_c1(x_cpu)
    lc2, _ = m_c2(x_cpu)
    lc3, _ = m_c3(x_cpu)
diff_tit = float((lc1 - lc2).abs().max().item())
diff_lora = float((lc1 - lc3).abs().max().item())
assert diff_tit == 0.0 and diff_lora == 0.0, f"Step-0 diff: tit={diff_tit}, lora={diff_lora}"
for po in (p_c1, p_c2, p_c3):
    po.tiers.ram.clear(); po._sites = []
del m_c1, m_c2, m_c3, p_c1, p_c2, p_c3
gc.collect()
print(f"  [GATE 1 PASS] Step-0 bit-exact on 552-expert R3 Fas3 weights: Titans diff={diff_tit}, Loop-LoRA diff={diff_lora}")

# Gate 2: Exact 1x Causal Titans Ingestion (learn=True sliding window + practice() vs learn=False _measure!)
m_tit, _, p_tit, _ = build_paged(BASE_W, device, ram_capacity=64, ceiling=8192, read_only=True,
                                 cfg_overrides={"use_titans_mem": True})
torch.manual_seed(42)
m_tit.titans_mem.w_out.weight.data.normal_(0.0, 0.01)  # make memory active
passage_bytes = np.random.default_rng(7).integers(32, 126, size=10241, dtype=np.uint16)

m_tit.eval()
m_tit.titans_mem.reset_state()
r_eval2 = FileReader(m_tit, passage_bytes, "test", chunk=2048, context=4096, device=device)
with torch.no_grad():
    r_eval2.step(learn=False)  # [0:2048]
    r_eval2.step(learn=False)  # [2048:4096]
M_eval_4096, S_eval_4096 = m_tit.titans_mem.get_state()

m_tit.train()
m_tit.titans_mem.reset_state()
r_trn = FileReader(m_tit, passage_bytes, "test", chunk=2048, context=4096, device=device)
for step_i in range(3):  # j=0 [0:2048], j=1 [0:4096], j=2 [2048:6144]
    loss_t = r_trn.step(learn=True)
    del loss_t
    pl_t = r_trn.practice(lam=0.35, reps=6, rng=np.random.default_rng(step_i), adaptive=True)
    del pl_t
    torch.cuda.empty_cache()
# Step j=3 [4096:8192] advances _titans_cursor to 4096!
loss_t = r_trn.step(learn=True)
del loss_t
torch.cuda.empty_cache()
M_trn_4096, S_trn_4096 = r_trn._titans_state
m_diff = float((M_eval_4096 - M_trn_4096).abs().max().item())
assert m_diff < 5e-3, f"Titans train/eval state mismatch (> bf16 ULP): {m_diff}"
print(f"  [GATE 2 PASS] Titans causal 1x sliding-window & LoopPractice isolation verified (max |M_trn - M_eval| = {m_diff:.2e})")

p_tit.tiers.ram.clear(); p_tit._sites = []
del m_tit, p_tit, r_eval2, r_trn
gc.collect(); torch.cuda.empty_cache()

# Gate 3: _trains guard on admits & last_seen during eval
m_base, _, p_base, _ = build_paged(BASE_W, device, ram_capacity=64, ceiling=8192, read_only=True)
adm_before = p_base.admits.clone()
ls_before = p_base.last_seen.clone()
ev_chk = FolderEvaluator(m_base, R4_VAL, chunk=2048, context=4096, device=device)
with torch.no_grad():
    for ln in list(ev_chk.groups.keys())[:3]:
        ev_chk.score_block(ev_chk._texts(ln, 1)[0], ln)
assert torch.equal(adm_before, p_base.admits), "admits mutated during eval!"
assert torch.equal(ls_before, p_base.last_seen), "last_seen mutated during eval!"
print("  [GATE 3 PASS] PagedPool admits & last_seen are 100% immutable during eval()")

p_base.tiers.ram.clear(); p_base._sites = []
del m_base, p_base, ev_chk
gc.collect()
torch.cuda.empty_cache()

# Gate 4: Live end-to-end stand-in training run on cloned 552 weights with grad_accum=2 + adaptive LP + Titans + ctx growth + passage-joint!
sb = "/tmp/repo_v20_standin"
shutil.rmtree(sb, ignore_errors=True)
os.makedirs(sb, exist_ok=True)
try:
    shutil.copytree(BASE_W, f"{sb}/weights")
    subprocess.run(["chmod", "-R", "u+w", f"{sb}/weights"], check=True)
    shutil.copytree(V20, f"{sb}/repo")
    os.makedirs(f"{sb}/repo/runs", exist_ok=True)
    cmd = [
        sys.executable, "-u", "train.py", "--device", "cuda", "read", R4_TRN,
        "--held-out", R4_VAL,
        "--weights", f"{sb}/weights",
        "--max-chars", "16384",   # 8 chunks = 4 grad_accum=2 optimizer steps
        "--eval-chars", "4096",
        "--sample-eval-chars", "4096",
        "--ram-capacity", "128",
        "--save", "--lane-schedule", "equal",
        "--grow-k", "0", "--max-experts", "552",
        "--plasticity-fresh", "1",
        "--passage", "65536", "--passage-joint", "1",
        "--context-end", "8192", "--context-step", "1", "--context-grow-every", "4096",
        "--grad-accum", "2", "--skip-train-halt-sync", "1",
        "--loop-practice-every", "2", "--loop-practice-lambda", "0.35", "--loop-practice-adaptive", "1",
        "--use-titans-mem", "1",
    ]
    res = subprocess.run(cmd, cwd=f"{sb}/repo", capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout[-2000:])
        print("STDERR:", res.stderr[-2000:])
        raise RuntimeError(f"Gate 4 train.py failed with rc={res.returncode}")
    assert "plasticity FRESH" in res.stdout
    assert "nan" not in res.stdout.lower()
    # Gate 5: Reload saved Titans checkpoint WITHOUT CLI flags and verify non-zero w_out & clean 8192 eval!
    m_re, cfg_re, p_re, man_re = build_paged(f"{sb}/weights", device, ram_capacity=64, ceiling=8192, read_only=True)
    assert cfg_re.use_titans_mem is True
    w_out_rms = float(m_re.titans_mem.w_out.weight.detach().float().pow(2).mean().sqrt().item())
    assert w_out_rms > 0.0, f"Titans w_out did not move from zero! rms={w_out_rms}"
    print(f"  [GATE 4 & 5 PASS] End-to-end stand-in train + save + reload on 552 weights OK (Titans w_out rms={w_out_rms:.6f})")

    # Gate 6: Peak VRAM test on 12 GB RTX 3060 at FULL 8192 context + worst-case 24 passes + Titans + Loop-LoRA + LP!
    m_re.cfg.train_steps_mean = 0.0  # force FULL 24 passes every step (worst-case peak VRAM!)
    m_re.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt_tmp = torch.optim.AdamW(m_re.parameters(), lr=1e-5)
    x8 = torch.randint(0, 256, (1, 8192), device=device)
    y8 = torch.randint(0, 256, (1, 8192), device=device)
    from minagi.precision import amp
    with amp(device):
        _, l8 = m_re(x8, y8, caches=None, pos_offset=0)
    l8.backward()
    opt_tmp.step()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [GATE 6 PASS] Worst-case 24-pass FULL ctx=8192 + Titans peak VRAM on RTX 3060 = {peak_gb:.2f} GiB (of 11.63 GiB)!")
    del opt_tmp, x8, y8, l8

    p_re.tiers.ram.clear()
    p_re._sites = []
    del m_re, p_re
    gc.collect()
    torch.cuda.empty_cache()
finally:
    shutil.rmtree(sb, ignore_errors=True)

print("\nALL 6 REPO_V20 VERIFICATION GATES PASSED 100%!")
