# 🔬 Experiments Catalog (`H1–H25`)

Every architectural change, hardware optimization, and lifecycle policy in **Husets mini-AGI** is backed by controlled measurements. We number our house experiments **`H1–H25`** to distinguish them clearly from upstream's `E1–E59`.

---

## Part I — Hardware, Kernel & Stream-Sync Baselines (`H1–H6`)

- **H1 (`B0–B4b`, 2026-10-17 → 10-28): SSD Tier Placement, `ram_cache=512` & Haswell FIVR Thermal Isolation.**
  * Moving `weights/` from SSHD to SATA SSD raised throughput `+62%` (`680 → 1,107 char/s`). Expanding `ram_cache` from `256` to `512` eliminated disk reads during steady state (`RAM hit rate = 1.00`, `1,755 → 2,077 char/s` under `AdamW`). On `i7-4790K`, Override Vcore (`1.140V`) + `42x` all-core multiplier lowered package temperature by `-19 °C` and reduced `forward_moe_route` CPU time from `6.19%` to `4.43%`.
- **H2 (`B5–B6`, 2026-10-29, `step 899,740`): Switch to `Muon` Optimizer (`MuonAdamW`) in Round 2.**
  * Switching 2D/3D weight matrices to 5-step Newton-Schulz `Muon` dropped 4-domain real held-out loss by **`-0.0343 nats` over 98M characters (`0.9373 → 0.9030 nats`)** — a `~10×` steeper learning slope per character than the preceding 747M `AdamW` characters (`-0.0267 nats`). However, `Muon` increased GDDR6 memory-bus utilization from `59.5%` to `79.5%` (`P90 91%`).
- **H3 (`B7a/B7b/B9a/B9b`, 2026-10-29 → 10-30): Multiplicative GPU Core (`+105 MHz`), Power Limit (`187 W`), and GDDR6 (`7,851 MHz`) Tuning under `Muon`.**
  * On `RTX 3060 12GB`, lifting Power Limit to `187 W` (`B9a`) and GDDR6 clock to `7,851 MHz` (`376.8 GB/s`, `B9b`) cut `backward_cpp_autograd` from `46.31%` to `42.31%` (`-4.00 pp`) and `Muon` Newton-Schulz sync time by `-12%`, restoring `Muon` reading throughput to **`2,057 char/s` median (`2,080 char/s` max, `24.3 char/s` writing)**.
- **H4 (`Fork v1.3 & v1.4`, 2026-11-03): Eliminating ~45 Hidden Synchronous GPU→CPU Scalar Transfers per Step (`+75%` Reading Speed on `Woody`).**
  * **Root cause:** Three-layer `py-spy` + ROCm profiling on `Woody` (`Ryzen 9 9900X + AMD RX 9070 16GB`, ROCm 7.2) revealed that `PagedPool._f(self, i)` called `int(self.uid[int(i)])` on a GPU buffer ~30 times per step (`23.71%` of all CPU samples!), `PagedPool.usage_share()` called `float(r.sum())` 14 times per forward, and `float(clip_grad_norm_(...))` forced a stream sync *before* `opt.step()`.
  * **Fix (`minagi/paged.py`, `train.py`):** (1) Cache `_uid_cpu_list` on CPU invalidated only when `(data_ptr, _version, numel)` changes (`23.71% → 0.00%`); (2) replace `float(r.sum())` in `usage_share()` with GPU-native `torch.where(s > 0, r / s.clamp_min(1e-30), ...)`; (3) keep `gnorm_t` on GPU across `opt.step()` and read `float(gnorm_t)` + `float(loss)` in a single end-of-step sync.
  * **Result:** Reading speed jumped to **`3,490–3,552 char/s` (`+75%` vs Labb, `+88%` vs upstream `volotat`)** and writing speed to **`60.3–64.6 char/s` (`2.0×` vs upstream)** at `100%` GPU utilization (`224–236 W`, `51 °C` edge).
- **H5 (`keep_second_moment`, 2026-11-06): Single-Moment Storage for `Muon` Experts.**
  * Dropping the unused second Adam moment (`v`) for `Muon`-optimized expert matrices reduced per-expert disk/RAM footprint by **`-25%` (`25.2 MB → 18.9 MB`)** and lowered active VRAM on `RTX 3060` by **`-450 MB` (`5,058 MB → 4,590 MB`)**.

---

## Part II — Solving the `Muon` Newborn Extinction Problem (`H6–H10`)

- **H6 (2026-10-30, `step 978,259`): Diagnosis of `Muon` Router Collapse & Newborn Starvation (Independent Discovery of Upstream `E52`).**
  * Under `Muon` (`muon_params: all`, `wd=0.1`), 241 rarely visited experts had their router row norms crushed from `0.916` to `0.13–0.19` and were pruned (`496 → 255` without any held-out loss degradation). Simultaneously, newly birthed experts received `0` admissions because: (a) averaging 16 parent router rows shrank newborn router L2 norm by `~1/sqrt(16)` to `0.11–0.19`, and (b) `Muon`'s 5-step Newton-Schulz orthogonalization on `router.weight` suppressed unused rows by five orders of magnitude (the exact phenomenon upstream later reported on 2026-11-04 in `E52` where `22/22` newborns had `0` admissions).
- **H7 (`Lifecycle Fork v1.1 → v1.4`, 2026-10-30 → 11-01): `AdamW(wd=0)` Router with `(young | admitted)` Live Mask, Zero-Centering & Orthogonal Niche Birth.**
  * **The 5 surgical modifications (`1.7%` of codebase across 5 files):**
    1. **Router optimizer (`minagi/muon.py`, `train.py`):** Keep `router.weight` on `AdamW(weight_decay=0.0)` while expert matrices (`w1, w3, w2`) and trunk matrices use `Muon`.
    2. **Selective balance-gradient mask (`minagi/pool.py:489`):** `rw_all = torch.where((young | adm).unsqueeze(1), rw_all, rw_all.detach())` — only currently admitted experts and young experts on trial receive the Switch balance gradient, protecting sleeping adult specialists from drift while actively lifting newborns into the 32 VRAM slots.
    3. **Zero-centered router rows (`minagi/paged.py:1344`):** Subtract pool mean `new_rw.sub_(new_rw.mean(dim=0, keepdim=True))` at birth so no common-mode bias accumulates.
    4. **Orthogonal Niche Birth (`minagi/paged.py:1321–1337`):** Instead of placing a newborn on the flat average `r_avg` of its parents (where it competes head-on with already mature parents), construct the orthogonal difference vector `diff_orth` between its top-2 contributing parents, scale to `r_avg.norm()`, and set `r_dir = w_base * r_avg + w_orth * diff_orth` (`w_base=0.80, w_orth=0.60` in `v1.4`), normalized to the unit-weighted parent L2 norm `target_norm`.
    5. **Healthy parent selection (`dying < dying_at`) & `effective_survival` scaling (`n_experts / 256.0`).**
  * **Empirical Proof in Production (`Woody`, `step 980,055 → 1,883,333`):**
    - During Phase 6 growth (`255 → 496` experts), **241/241 newborns integrated into the pool** and lowered held-out loss by **`-0.0315 nats`** (whereas the pre-fork Phase 2 growth `397 → 496` gave `+0.0028 nats` = zero gain!).
    - During Phase 7 consolidation at the `496` ceiling, **19 out of 19 (`100%`) `Muon`-born replacements (`uid 759..777`) survived past adulthood** with `6,441–12,286` admits and gates up to `+0.1070` (vs `0 / 22` in upstream `E52`!).
    - During Phase 8 (`k: 0` Maturation Phase, `step 1,502,712 → 1,883,333`), held-out dropped another **`-0.0258 nats`** to an all-time record **`0.6945 nats` total / `0.8662 nats` on the 4 real domains** (`sv-wiki 0.772`, `eng-edu 0.848`, `sv-grund-wiki 0.838`, `sv-grund-web 0.991`, `[adapted]` 8-gram repetition **`19.8%`**).

---

## Part III — `Prune-Bench` (8 Arms) & Surgical `Pre-R3 Prune` (`H11–H14`)

- **H11 (`Prune-Bench Arm 0..7`, 2026-11-05 → 11-06, `step 1,431,841 → 1,449,847`): 8-Way Pruning Policy & Survival-Window Benchmark on Round 3 Data.**
  * Tested 8 arms (`18,000` steps = `36.9M` R3 characters each, `12` `+1/-1` swaps at the `496` ceiling):
    - `Arm 0` (`recent`, `150M` youth protection), `Arm 1` (`frozen ablation queue`), `Arm 2` (`live-eval` among 8 coldest), `Arm 3` (`upstream staleness`, `150M`), `Arm 4` (`noswap` control, `k=0`), `Arm 5` (`replica of Arm 0`), `Arm 6` (`staleness`, `1.61M` short protection), `Arm 7` (`recent`, `1.61M` short protection).
  * **Key findings:**
    1. **Reproducibility (`Arm 0` vs `Arm 5 replica`):** `L5 = 0.8556` vs `0.8557` (`0.0001 nats` agreement!).
    2. **All 5 `150M`-protected swap arms beat `Arm 4 (noswap)` in `L3` (`0.8479–0.8489` vs `0.8494`)** and on the disjoint `final_exam_eval.py` (`Arm 0/1 = 0.83086` vs `Arm 4 noswap = 0.83442`, `-0.00356 nats`, with `-0.0144 nats` gain on `en-matte-r3`), while `Arm 2 (live-eval)` won all three Swedish text/dialogue domains (`sv-chatt`, `sv-web`, `sv-wiki`) with `0` false-positive prunes.
    3. **Proof that shortening youth protection (`1.61M` in `Arm 6/7`) is destructive:** Both `Arm 6` and `Arm 7` executed three young Round 2 stars (**`uid 724`**, **`uid 758`**, **`uid 764`**) that grew to `3.5–7.9%` recent in every `150M`-protected arm — and at swap #10, `Arm 7` even executed **its own newborn child (`uid 768`, born `1,434,000`)**!
- **H12 (2026-11-06): Discovery of Hidden Mathematics Brake `uid 45` via 6-Arm Cross-Tabulation & 88-Block Per-Lane Slot-Exclusion.**
  * By cross-tabulating all 496 experts across `Arm 0..5` without a `<2%` pre-filter, we found **`uid 45`** (`born=0`, `gate=+0.5598`): it had `25.36%` recent at the end of Round 2, yet collapsed to `0.00–0.02%` in all 6 Round 3 arms (and later self-decayed to `0.008%` token share on `Woody`).
  * Running 88-block Per-Lane Slot-Exclusion (`8 blocks × 11 competence lanes`) at step 0 proved that excluding `uid 45` improved **`en-matte-r3` by `-0.02590 nats` (8/8 blocks positive)** and **`sv-matte-r3` by `-0.01013 nats`** (`3×` larger than any other brake in the pool).
  * Removing the 15 verified R3 brakes/deadweights (`496 → 481` in `base_weights_481`) lowered step-0 full held-out loss by **`-0.0072 nats` (`1.1889 → 1.1817`)** before a single training step was taken.

---

## Part IV — Two-Part `Birth-Bench` (`Arm 0–6`, `H15–H20`)

- **H15 (Tom's Two-Part `Birth-Bench` Protocol, 2026-11-06):**
  * Each arm starts from the pre-cleaned `base_weights_481` with **zero pruning** and runs:
    - **Part 1 (Birth Phase):** `12,000` steps (`24.58M` chars), **8 births** (`uid 767..774`, `481 → 489`, one every `1,500` steps).
    - **Part 2 (Adult Maturation & Exam Phase):** `9,000` steps (`18.43M` chars) with `--grow-k 0` and `--birth-trial-steps 4500`, so the 8th child finishes trial at `step 1,447,500` and all 8 children live the final **`5,347` steps (`11.0M` chars, `Del 2b`) as 100% unsupported adults**.
- **H16 (`Birth-Arm 0`: `fork_v14` Baseline, 2026-11-07):**
  * Reached **`0.8611 ± 0.0159`** after Part 1 and **`0.8615 ± 0.0162`** after Part 2 (`-0.0123 nats` better than `Prune-Arm 4 noswap` `0.8738`).
  * **Empirical proof of the Training-Wheels Trap:** At the end of Part 1, `uid 773` looked like the #1 superstar (`57.09%` recent while inside its `young` trial mask), while `uid 768` (`0.41%`) and `uid 774` (`gate -0.0004`) looked weak. After `4,689` steps of unsupported adulthood (`Del 2b`), `uid 773` fell to `0.50%` recent (`0.021%` token share), whereas `uid 774` rose to #1 (`7.70%` recent, `0.268%` token share = `131%` of parity, rank `135/489`) and `uid 768` grew `6.7×` to `2.76%` recent!
- **H17 (`Birth-Arm 1`: `B1_energy_rescale`, 2026-11-07):**
  * Reached **`0.8569 ± 0.0162 nats`** after Part 2 (`-0.0046 nats` better than `Arm 0` and **`-0.0169 nats` better than `noswap`**; `11` competence domains = **`0.8373`**; all 6 Swedish domains = **`0.8527`**, `-0.0102 nats` better than `Arm 0`).
  * **100% (`8 / 8`) adult survival (`recent >= 0.64%`, `7/8 >= 1.05%`)**, and the 8 children carried **`2.363%` of all pool `token × pass` compute across Part 2** (`144%` of parity) and **`1.455%` in the pure adult phase `Del 2b` (`+56.8%` over `Arm 0`)**!
- **H18 (`Birth-Arm 2`: `B2_recomb4` — 4 Parents / 512 Co-Trained Units per Parent, 2026-11-07):**
  * Achieved the best Part 1 score of any arm (**`0.8562 ± 0.0159`**, winning 11/12 domains at Part 1 exit) and tied `Arm 1` for **#1 on the 11 competence domains at Part 2 exit (`0.8373`)** while dominating the structured new Round 3 domains:
    - **`sv-matte-r3`: `0.3100 nats`** (`-0.0120 nats` better than `Arm 0/1`, hitting `0.2970` in Block 24!).
    - **`en-matte-r3`: `0.2740 nats`** (`-0.0090 nats` better than `Arm 0/1`).
    - **`sv-en-par-r3`: `0.7820 nats`** (`-0.0050 nats` better than `Arm 0/1`).
  * **+78% Stronger Adult Gates & Zero Trial Bubble:** Because each child inherits **512 co-trained, phase-coherent units per parent** (`--birth-recombine 4`), the 8 children built a mean adult gate of **`+0.0274`** (vs `+0.0154` in `Arm 0` and `+0.0167` in `Arm 1`, with `uid 767` reaching **`+0.0541`** and `0.649%` adult compute share = `3.2×` parity!).
- **H19 (`Birth-Arm 3..6` & Complete 7-Arm Disjoint Final Exam `final_exam_birth_results.json`, 2026-11-08):**
  * All 7 single-variable arms (`Arm 0..6`) completed Part 1 (`step 1,443,844`), Part 2 (`step 1,452,847`), and the disjoint `final_exam_eval_birth.py` evaluation:
    1. **`Arm 4 (C2: orth=0.30)` — #1 on Disjoint Final Exam (`Exam11 = 0.83787`, `Exam12 = 0.85817`) & #1 on Part 2 360-Block Exam (`0.8547 ± 0.0161`, `c11 = 0.8340`):** Lagged in Part 1 on brand-new math (`sv-matte 0.3540`), then dropped `-0.0049 nats` during Part 2 maturation to win overall (`7/8` adult survivors, `1.90%` Part 2 compute share, `#1` on `en-reasoning 0.9636`, `sv-chatt 0.9406`, `sv-en-par 0.7677`, `sv-wiki 1.0065`).
    2. **`Arm 1 (B1: energy_rescale)` — #1 in Adult Survival (`8/8 = 100%`, `min_rec = 0.64%`) & Adult Compute Share (`2.363%`, `+44%`), #2 on `Exam12` (`0.85969`) & Part 2 (`0.8569`):** Won `sv-web` (`0.9514`).
    3. **`Arm 2 (B2: 4 parents / 512 co-trained units)` — #1 in Mathematics (`sv-matte 0.3113` Exam / `0.3100` Part 2, `en-matte 0.2740` Part 2) & `#1` Adult Gate (`+0.0274`, `+78%`):** `Exam11 = 0.84064` (`Exam12 = 0.86256`).
    4. **`Arm 3 (C1: orth=0.85)` — #1 in Part 1 Frontier Exploration (`0.8550 ± 0.0161` / `c11 = 0.8336`), #1 Part 2 Rolling Mean (`0.8376`), #1 `en-matte` on Final Exam (`0.27855`), & Lowest Part 2 `[adapted]` 8-gram (`35.1%`, `-5.3 pp`):** Proved that high `0.85` angle conquers new niches fastest in Part 1 (`K3_Nya = 0.5750` #1), while needing `B1` energy rescaling to prevent unscaled pioneers (`6/8`) from fading after trial.
    5. **`Arm 5 (D1: parent_gate=0.15)` (`Exam11 = 0.84735`) & `Arm 6 (D2: parent_gate=0.15 + route_floor=0.1)` (`Exam11 = 0.84163`, `Del2_use = 0.57%`) — Rejected:** Artificial initial gates (`0.15`) and routing floors (`0.1`) act as crutches during Part 1 and degrade Part 2 maturation once removed.
- **H20 (Completed `Steg 2b`, `Steg 2d`, and All 4 Multi-Variable Arms `mv1..mv4` in `Steg 2c`, 2026-11-08 → 11-09):**
  * **Step 2b (`run_steg2b_equivalence_and_speed.py`, 4 windows × 45 steps + `110,287` stack-samples @ 1,000 Hz):**
    - Verified empirically why `grad_checkpoint=True` is mandatory at `bptt_window=24` (`grad_checkpoint=False` hits `15.92 GiB` OOM as soon as Poisson depth samples `n_steps=24`, whereas `grad_checkpoint=True` holds Peak VRAM rock-solid at `5,005 MB`).
    - Confirmed `Fork v1.5` (`Fix A1+A3`) beats `Fork v1.4` across **4/4 windows (`+1.14%`, `+35.1 char/s`, `-7.47 ms/step`, paging `-6.38 ms/step`)** at identical `5,005 MB` Peak VRAM.
  * **Step 2d (`run_steg2d_ablate_1961k.py` + 360-block `spread` verification on sealed `step 1,961,489`):**
    - Confirmed that the 3 late-blooming stars from the old `1,431k` list (`uid 167` `Δ11 = +0.000067`, `uid 592` `6.02%` rec / `+0.1821` gate, `uid 632` `9.06%` rec / `+0.1509` gate) are helpful on R3 and **spared them**, while locking **`SET_A` (`15` experts: `[45, 48, 64, 397, 474, 520, 521, 548, 553, 554, 579, 582, 587, 649, 706]`)**, which lowered 360-block step-0 R3 loss by **`-0.00110 nats` (`1.16885 → 1.16775`)**.
  * **Step 2c (`mv1..mv4` Complete — All 11 Arms Evaluated in `final_exam_all11_results.json`):**
    - **`mv3_B1_C1_8p_orth085` (`8` parents / `256` units + `B1` energy rescaling + `C1` `orth=0.85`) — Phase 1–2 Winner:** Set the **all-time Part 1 record (`0.8540 ± 0.0160` total / `0.8331` comp11 / `0.5761` #1 on Cohort 3 New R3 Lanes)** and achieved **`8 / 8` (`100%`) adult survivors in Part 2 with `min_rec = 2.13%` (#1 highest floor of all 11 arms!)**, `sum_rec = 26.3%`, `Exam11 = 0.8386` (#3), and `36.2%` `[adapted]` 8-gram repetition (#2 lowest).
    - **`mv4_B1_B2_C2_4p_orth030` (`4` parents / `512` units + `B1` energy rescaling + `C2` `orth=0.30`) — Phase 4–5 Winner:** Tied `Arm 4` for **#1 on the Disjoint Final Exam (`Exam11 = 0.8379`)** while achieving **`8 / 8` (`100%`) adult survivors** and **#1 mean adult gate `+0.0303` (`+97%` over `Arm 0`)**!
    - `mv1` (`16p + B1 + orth=0.85`: Part 1 `0.8595`, `Exam11 = 0.8401`, `7/8` adults, `+0.0183` gate) and `mv2` (`4p + B1 + orth=0.85`: Part 1 `0.8573` #4, `Exam11 = 0.8412`, `7/8` adults, `+0.0268` gate) confirmed that `8` parents (`256` units/parent) is the exact sweet spot at high pioneer angle `0.85`, while `4` parents (`512` units/parent) is optimal at low refinement angle `0.30`.
- **H21 (`Fork v1.5 LaneSchedule` & Round 3 Production Launch on `Woody`, 2026-11-08 → 11-09):**
  * Fixed two upstream bugs in `minagi/lanes.py`: (1) `from_state()` previously initialized new round lanes with `read[k] = total / n` (`335M` inherited R2 chars per lane), immediately triggering `reread()` decay on brand-new small lanes; (2) `reread()` was bypassed whenever `val[k] is not None`, and `worth()` used `abs(al)` even when a small lane was overfitting (`al < 0`).
  * **Fix (`minagi/lanes.py` + `tests/test_lane_schedule_v15.py` `4/4 OK`):** Reset `read[k] = 0.0` for unseen lanes, grant `FREE_EPOCHS = 3.0` free exploration passes (`reread = 1.0`) in Phases 1–2 before applying smooth `1 /sqrt(1 + (epochs - 3)/2)` decay, apply `reread()` to all lanes in `worth()`, and clamp `al = max(0.0, al)` when `epochs >= 2.0`.
  * Added explicit `growth.max_experts` (`--max-experts 552` in Phases 1–2 → `600` in Phases 4–5) and launched Round 3 Phase 1 on `Woody` (`PID 230402`), dropping rolling R3 held-out from `1.1686` to **`0.9276 nats`** in the first 63 minutes (`481 → 483` experts, `3,446 char/s`).
- **H22 (`Mellantest-R2`: Out-of-Distribution Generalization on `PG19 frozen`, `enwik9 frozen` & 12 R3 Lanes at Sealed Round 2 Exit `step 1,961,489`, 2026-11-09):**
  * Evaluated the write-protected Round 2 final checkpoint (`step 1,961,489`, `496` adult experts, `4.017B` R2 chars / `4.721B` total chars) on `Labb` ([`benchmarks/mellantest/mellantest-R2.json`](../benchmarks/mellantest/mellantest-R2.json)):
    1. **`PG19, frozen` (`tools/eval_pg19.py`, `100` books, `41,289,001` bytes, `context 4096`):** **`1.9189 bits/byte` (`1.3301 nats`)** in `36.4 min` — **beating upstream `volotat/mini-AGI`'s published `1.9950 bits/byte` by `-0.0761 bits/byte` (`-3.8%`)**, despite half of our Round 2 diet being Swedish!
    2. **`enwik9, frozen` (`tools/measure_enwik9.py`, `2,000 × 2,048` bytes from `50 MB` held-out slice):** **`2.0714 ± 0.0085 bits/byte`** (`402s`; establishes our clean baseline for `R2 → R3 → R4` on raw XML/MediaWiki markup).
    3. **12 Frozen Round 3 Lanes (`lanes_12_frozen`):** **`comp11 = 1.0546 nats` (`1.5214 BPB`)**, `all12 = 1.1657 nats` (`1.6818 BPB`).
- **H23 (`Husets Fork v1.6` Two-Stage Code Benchmark on `Labb` & Round 3 Phase 1 Live Telemetry at `501` Experts, 2026-11-09):**
  * **Round 3 Phase 1 Live on `Woody` (`PID 233750`, `step 2,026,874`, `133.0M` chars = `26.6%` of Phase 1, `481 → 501` experts):**
    - Cleaned inherited R2 offset (`334.76M` chars/lane) from `manifest["lanes"]["read"]` at `step 1,976,731` (`1.00%` of R3).
    - By `Chk 22` (`129.8M` chars), `18` of `20` newborn `MV3` pioneers had graduated past `4,500` trial steps (`98.29%` combined `recent`, `5.46%` mean), spared specialist `uid 418` rose from `0.37%` in R2 to **`29.39%` recent** (#14 in the pool), and `comp11` set a new all-time record **`0.8409 nats`** (`sv-matte-r3 0.279`, `en-matte-r3 0.250`, `sv-en-par-r3 0.748`, `sv-chatt-r3 0.945`, `en-reasoning-r3 0.921`).
  * **Step-0 Self-Reinforcement Baseline (`tools/loop_meter.py` on `step 1,961,489`, `481` experts across 12 R3 lanes):**
    - Repeating a real phrase/sentence 6 times (`feeding`) raised mean character probability (`TP`) monotonically across repetitions: **`0.625 → 0.727 → 0.836 → 0.894 → 0.920 → 0.933`**, with argmax win rate (`WR`) climbing from **`70.8% → 97.7%`**.
  * **Two-Stage `Fork v1.6` Benchmark (`run_r4_code_bench.py`, `17/17` unit tests PASS incl. Swedish UTF-8 `0xC3` & continuation-byte guard + `_maturation_locked`):**
    - **Stage 1 (`k: 0`, `3,000` steps = `6.14M` chars/arm on frozen `481`-expert pool):**
      * `s1_arm0_baseline_v15` (`loop_practice=0`): `comp11 = 0.8636 nats` (`all12 = 0.8857`, `K3_Nya = 0.6083`), **`openings_all` loops = `29 / 72` (`40.3%`, `rep8_written = 52.8%`)**, `feeding_all` `TP = [0.673, 0.745, 0.844, 0.900, 0.930, 0.943]` (`WR: 74.7% → 98.0%`).
      * `s1_arm1_loop_practice_8` (`every=8, lam=0.5, reps=6`): `comp11 = 0.8746 nats` (`all12 = 0.8987`, `K3_Nya = 0.6129`), **`openings_all` loops = `3 / 72` (`4.2%` — `-90%` fewer loops!, `rep8_written = 36.0%`)**, and **reversed the self-reinforcement slope to `TP = [0.671, 0.667, 0.652, 0.628, 0.610, 0.597]` (`WR: 74.0% → 68.1%`)**!
      * `s1_arm2_loop_practice_12` (`every=12, lam=0.5, reps=6`): **`comp11 = 0.8655 nats` (`K3_Nya = 0.6024` — beating baseline `0.6083` on New R3 Lanes!)**, **`openings_all` loops = `7 / 72` (`-76%`: Swedish `13 → 2` = `-85%`, English `16 → 5` = `-69%`)**, while preserving **`99.5%` / `99.0%`** legitimate variable copying in Swedish/English math! Gradient forensics revealed synthetic practice blocks carry raw `grad_norm ~ 55` (vs `~5` normal), motivating `lambda ∈ {0.25, 0.35}` in Stage 3.
      * `s1_arm3_ctx8192` (`context 4096 → 8192` on `32 KB` shards): `comp11 = 0.8655`, exposed `FolderEvaluator(cfg.block)` vs `ctx_now` initialization bug at `train.py:929` (fixed in `repo_v17` alongside `128 KB` repacked shards).
    - **Stage 2 (`18,000` steps = `36.9M` chars/arm 3-Phase Lifecycle):**
      * `s2_arm0_lifecycle_v15` (`loop_practice=0`, COMPLETE): **`comp11 = 0.8279 nats`**, **`7 / 8` (`87.5%`) adult survivors (`4/4` Phase 2 swap replacements survived!)**, `mean_gate = +0.0223`, `23 / 72` loops.
      * `s2_arm1_lifecycle_v16` (`every=12, lam=0.5`, COMPLETE): **`8 / 8` (`100%`) adult survivors (`min_rec = 1.60%`, `mean_gate = +0.0313` = `+40%` stronger)** and **`2 / 72` hard loops (`-91.3%` vs `23/72` in `s2_arm0`!)**, while `comp11 = 0.8853` (`+0.0574` vs `s2_arm0`) proved empirically why extended `18,000`-step runs are essential: the `~55` raw gradient norm of `lambda=0.50` cost only `+0.0019` at `3,000` steps (`s1_arm2`), but accumulated over `18,000` steps — directly motivating gentler `lambda ∈ {0.25, 0.35}` (or pre-clipped practice gradients) in Stage 3!
- **H24 (5-Generation Pool Forensics & `512D` Router Geometry on `Woody` at `Chk 61` / `534` Experts, 2026-11-10):**
  * Direct analysis of `routers.npz` (`534 × 512`) and `manifest.json` (`step 2,141,055`, `367.1M` R3 chars, record `comp11 = 0.8048–0.8272`, `HO12 = 0.8287`) proved **100% (`50 / 50`) survival of graduated `MV3` pioneers**, **Shannon effective pool breadth `N_eff = exp(H) = 264.5` active experts** (`Top-31` carry only `21.6%` vs `54%` in upstream), orthogonal pioneer niche placement (`mean max_cos = 0.213`, `0` clones `> 0.70`), and two-stage maturation (instant adult router L2 norm `0.582` at birth via `B1`, followed by smooth linear `gate` growth with age).
- **H25 (`repo_v17` & `repo_v18` Single-Variable Research Library Waves — Per-Step Clock, `Titans-MAG`, `MoEUT`, `DynMoE` & `OpenFable`, 2026-11-10):**
  * Source audit of `minagi/recur.py` & `minagi/pool.py` revealed that because `n_recur = 1`, `depth_emb` was a static `(512,)` vector and loop index `n` (`0..23`) was never passed to the recurrent block, router, or `halt` head.
  * Built and verified 14 strictly single-variable isolated arms across Stage 3 (`repo_v17`: `ctx8192_128k`, `lp12_lam025`, `lp16_lam035`, `MoEUT` cross-depth balance, `Trunk Anchor` `1e-5`, `DynMoE` orphan-guided birth) and Stage 4 (`repo_v18`, verified step-0 bit-identical `max_logit_diff = 0.00000000` & `build_paged` reload-identical: Per-Step Clock `[24, 512]`, `OpenFable` Loop-LoRA `r=8`, `DynMoE` Nucleus Routing `0.90`, Value/Prelude Input Anchor, `MoEUT` per-head sigmoid `sel_o`, streaming `grad_accum=2` + train halt-sync fix, and `Titans-MAG` chunkwise episodic memory with `newtonschulz5` surprise across `4k` windows).
