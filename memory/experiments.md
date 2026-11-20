# Controlled Experiments Catalog (`H1–H44`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Complete scientific ledger of house experiments **`H1–H44`** — covering hardware/kernel optimization, solving `Muon` newborn extinction, surgical pruning (`Prune-Bench`), two-speed orthogonal niche birth (`Birth-Bench`), out-of-distribution generalization (`Mellantest-R2`), hidden-state CKA geometry, Round 3 Phase 1–6 forensics (`100.28%` passed), and the 36-arm Round 4 architectural benchmark suite (`F0a–F5`).

We number our controlled experiments **`H1–H44`** to distinguish them unambiguously from upstream `volotat/mini-AGI`'s `E1–E66`. *(Note: Early exploratory sub-runs `H8–H10` and `H13–H14` were consolidated directly into `H7`, `H11–H12`, and [`pre_round_prune.md`](pre_round_prune.md) when building the repository.)*

---

## Quick Index by Research Theme

| Part | Experiments | Focus & Headline Result |
|---|---|---|
| **I. Hardware, Optimizer & Sync Elimination** | `H1–H5` | `Muon` `10×` slope (`H2`), ~45 GPU→CPU syncs removed (`3,552 char/s`, `+88%`, `H4`), `-25%` expert RAM (`18.9 MB`, `H5`). |
| **II. Solving `Muon` Newborn Extinction** | `H6–H7` | `AdamW(wd=0)` router + `(young \| admitted)` live mask + orthogonal niche birth → **`100%` (`19/19`) `Muon` adult survival** (vs `0/22` in `E52`). |
| **III. `Prune-Bench` & Surgical `Pre-Round Prune`** | `H11–H12` | Sacred `150M` youth protection proven (`Arm 6/7`), 15× card-accelerated Slot-Exclusion, math brake `uid 45` (`-0.0259 nats`) excised (`496 → 481`). |
| **IV. Two-Part `Birth-Bench` & `Mellantest-R2`** | `H15–H22` | 11-arm suite locks **`MV3` (`8p + B1 + orth=0.85`)** & **`MV4` (`4p + B1 + orth=0.30`)**; sealed R2 hits **`PG19 frozen = 1.9189 BPB`** (`-0.0761` vs upstream `1.9950`). |
| **V. Round 3 Phases 1–3, CKA Geometry & R4 Stages 1–5 / B / C** | `H23–H35` | `H27` power law, `H28` coverage & governor noise, `H29` LR-confound audit + `±0.004` replica floor, `H30` cross-lineage `CKA = 0.8587`, `H32` empty-slice `NaN` fix, `Sampler(T=0.5)` `0/72` loops. |
| **VI. `repo_v20` 7 Bugfixes, R3 Phases 4–6 (`100.28%`) & `F0a–F5` Finalists** | `H36–H44` | **Woody R3 passes `100%` (`comp11 = 0.7133`, `N_eff = 463.0/600`, `z = -11.33`)**; **Labb 36 arms complete**: `F3` wins `R-F3` `3/3` (`-0.0336` @8k), `F4` `Titans` rejected, **`F5` `Loop-LoRA` #1 on `6/6` loss metrics (`0.7353` @8k)**, `Wave P` launched. |

---

## Part I — Hardware, Optimizer & Stream-Sync Baselines (`H1–H5`)

- **H1 (`B0–B4b`, `2026-10-17 → 10-28`): SSD Tier Placement, `ram_cache=512` & Thermal Isolation.**
  - Moving `weights/` from SSHD to SATA SSD raised throughput `+62%` (`680 → 1,107 char/s`). Expanding `ram_cache` (`256 → 512`) eliminated steady-state disk reads (`RAM hit = 1.00`, `1,755 → 2,077 char/s` under `AdamW`). Fixed `1.140V` Vcore + `42×` multiplier on `i7-4790K` lowered package temperature by `-19 °C` and cut `forward_moe_route` CPU overhead (`6.19% → 4.43%`).
- **H2 (`B5–B6`, `2026-10-29`, `step 899,740`): Switch to `Muon` Optimizer (`MuonAdamW`) in Round 2.**
  - Switching 2D/3D weight matrices to 5-step Newton-Schulz `Muon` dropped 4-domain unmemorized held-out loss by **`-0.0343 nats` in `98M` characters (`0.9373 → 0.9030`)** — a **`~10×` steeper learning slope** per character than the preceding `747M` `AdamW` characters (`-0.0267 nats`), while raising GDDR6 bus utilization from `59.5%` to `79.5%`.
- **H3 (`B7–B9b`, `2026-10-29 → 10-30`): GPU Core (`+105 MHz`), Power (`187 W`) & GDDR6 (`7,851 MHz`) Tuning.**
  - On `RTX 3060 12 GB`, raising power limit (`187 W`) and memory bandwidth (`376.8 GB/s`) cut `backward_cpp_autograd` share by `-4.00 pp` and Newton-Schulz sync time by `-12%`, restoring `Muon` throughput to **`2,057 char/s` median (`24.3 char/s` writing)**.
- **H4 (`Fork v1.3 & v1.4`, `2026-11-03`): Eliminating ~45 Hidden Synchronous GPU→CPU Scalar Transfers per Step (`+88%` vs. Upstream).**
  - **Root cause (`py-spy` + ROCm profiling on `Woody` `Ryzen 9 9900X + RX 9070 16 GB`):** `PagedPool._f()` called `int(self.uid[int(i)])` on a GPU tensor ~30 times/step (`23.71%` of all CPU samples), `usage_share()` called `float(r.sum())` 14 times/forward, and `float(clip_grad_norm_)` forced a stream sync before `opt.step()`.
  - **Fix (`minagi/paged.py`, `train.py`):** Cached `_uid_cpu_list` invalidated only on `(data_ptr, _version, numel)` changes (`23.71% → 0.00%`), replaced `float(r.sum())` with GPU-native `torch.where`, and deferred scalar `gnorm` + `loss` readout to a single end-of-step sync.
  - **Result:** Reading speed jumped to **`3,490–3,552 char/s` (`+75%` vs `Labb`, `+88%` vs upstream)** and writing speed to **`60.3–64.6 char/s` (`2.0×` vs upstream)** at `100%` GPU utilization (`224–236 W`, `51 °C` edge).
- **H5 (`keep_second_moment`, `2026-11-06`): Single-Moment Storage for `Muon` Experts.**
  - Dropping the unused second Adam moment (`v`) on `Muon`-optimized expert matrices reduced per-expert disk/RAM footprint by **`-25%` (`25.2 MB → 18.9 MB`)** and active VRAM on `RTX 3060` by **`-450 MB` (`5,058 → 4,590 MB`)**.

---

## Part II — Solving the `Muon` Newborn Extinction Problem (`H6–H7`)

- **H6 (`2026-10-30`, `step 978,259`): Diagnosis of `Muon` Router Collapse & Newborn Starvation (Independent Discovery of Upstream `E52`).**
  - Under `muon_params: all` (`wd = 0.1`), `241` rarely visited experts had their router row norms crushed (`0.916 → 0.13–0.19`) and were pruned (`496 → 255` with zero held-out loss regression). Newly birthed experts received **`0` admissions** because: (a) averaging 16 parent router rows shrank child L2 norm by `~1/sqrt(16)` to `0.11–0.19`, and (b) 5-step Newton-Schulz orthogonalization + weight decay on `router.weight` suppressed unvisited rows by `10^5` (the exact failure upstream reported days later in `E52` with `0/22` admissions).
- **H7 (`Husets Lifecycle Fork v1.1 → v1.4`, `2026-10-30 → 11-01`): `AdamW(wd=0)` Router, `(young | admitted)` Live Mask, Zero-Centering & Orthogonal Niche Birth.**
  - **Five surgical changes (`1.7%` of codebase):** (1) Keep `router.weight` on `AdamW(wd=0.0)` while trunk and expert `w1, w3, w2` use `Muon`; (2) mask Switch balance gradients via `torch.where((young | adm).unsqueeze(1), rw_all, rw_all.detach())` so sleeping adult specialists never drift while trial newborns are actively lifted into the 32 VRAM slots; (3) zero-center newborn router rows (`sub_(mean)`); (4) place newborns along the **orthogonal difference vector** `diff_orth` between top contributing parents (`r_dir = w_base * r_avg + w_orth * diff_orth`, scaled to parent L2 norm `target_norm`); (5) scale `effective_survival` by `n_experts / 256.0`.
  - **Production Proof (`Woody`, `step 980,055 → 1,883,333`):** All **`241 / 241` regrown experts (`255 → 496`)** integrated (`-0.0315 nats`, vs `+0.0028` pre-fork); **`19 / 19` (`100%`) `Muon`-born consolidation replacements (`uid 759..777`)** thrived into adulthood (`6,441–12,286` admits, gates up to `+0.1070`); and `k: 0` maturation drove Round 2 held-out to **`0.6935 nats` total / `0.8642 nats` across the 4 real domains** (`sv-wiki 0.768`, `eng-edu 0.844`).

---

## Part III — `Prune-Bench` (8 Arms) & Surgical `Pre-R3 Prune` (`H11–H12`)

- **H11 (`Prune-Bench Arm 0..7`, `2026-11-05 → 11-06`, `step 1,431,841 → 1,449,847`): 8-Way Pruning Policy & Youth-Protection Benchmark.**
  - Evaluated 8 arms (`18,000` steps = `36.9M` R3 chars each, `12` `+1/-1` swaps at `496` ceiling) against `noswap` control (`Arm 4`):
    1. **Exact Reproducibility (`Arm 0` vs `Arm 5` replica):** `0.8556` vs `0.8557` (`0.0001 nats`).
    2. **All five `150M`-protected swap arms beat `Arm 4 (noswap)`** on the disjoint final exam (`0.83086` vs `0.83442`, `-0.00356 nats`, `-0.0144` on `en-matte-r3`); **`Arm 2 (live-eval)`** won all three Swedish prose/dialogue domains with **`0` false-positive deletions** against the counterfactual `noswap` mirror.
    3. **Shortening youth protection (`1.61M` in `Arm 6/7`) is destructive:** Executed rising Round 2 math star `uid 724`, `uid 758`, and `uid 764` — and `Arm 7` executed **its own newborn child (`uid 768`)** at swap #10.
- **H12 (`2026-11-06`): Discovery of Hidden Infancy Brake `uid 45` via 15× Accelerated 88-Block Per-Lane Slot-Exclusion.**
  - Cross-tabulating all `496` experts across `Arm 0..5` without a `<2%` pre-filter surfaced **`uid 45`** (`born = 0`, `gate = +0.5598`): `25.36%` `recent` at R2 exit, collapsing to `0.00–0.02%` across all 6 R3 arms. Excluding `uid 45` improved **`en-matte-r3` by `-0.02590 nats` (`8/8` blocks)** and **`sv-matte-r3` by `-0.01013 nats`**. Removing the 15 verified brakes/deadweights (`496 → 481` in `base_weights_481`) lowered 360-block step-0 R3 loss by **`-0.0072 nats` (`1.1889 → 1.1817`)**.

---

## Part IV — Two-Part `Birth-Bench` (11 Arms), `Fork v1.5` & `Mellantest-R2` (`H15–H22`)

- **H15 (`2026-11-06`): Two-Part `Birth-Bench` Protocol.** Part 1 (`12,000` steps = `24.58M` chars) births `+8` pioneers (`481 → 489`) with zero pruning; Part 2 (`9,000` steps = `18.43M` chars, `--grow-k 0`, `--birth-trial-steps 4500`) forces all 8 children to live the final `5,347` steps (`11.0M` chars) as **100% unsupported adults** before taking a disjoint 360-block exam.
- **H16 (`Birth-Arm 0`: `fork_v14` Baseline, `2026-11-07`):** Exposed the **Training-Wheels Trap**: `uid 773` looked like `#1` (`57.09%` `recent`) while inside its trial mask, then dropped to `0.50%` as an unsupported adult while quiet `uid 774` rose to `#1` (`7.70%` `recent`, `131%` parity). Proved birth rules can never be judged before `k=0` maturation.
- **H17 (`Birth-Arm 1`: `B1` Energy Rescaling, `2026-11-07`):** Achieved **`8 / 8` (`100%`) adult survival** (`+56.8%` higher adult compute share over `Arm 0`) and `-0.0102 nats` across all 6 Swedish lanes.
- **H18 (`Birth-Arm 2`: `B2` 4-Parent / 512-Unit Recombination, `2026-11-07`):** Inheriting `512` co-adapted units per parent raised mean adult gate by **`+78%` (`+0.0274` vs `+0.0154`)** and won structured math (`sv-matte 0.3100`, `en-matte 0.2740`).
- **H19 (`Birth-Arm 3..6` Single-Variable Completion, `2026-11-08`):** **`Arm 3 (orth = 0.85)`** won Part 1 frontier colonization on unseen Cohort 3 math/dialogue (`0.5750` #1); **`Arm 4 (orth = 0.30)`** won Part 2 maturation and the Disjoint Final Exam (`Exam11 = 0.83787` #1); **`Arm 5 & Arm 6`** (artificial initial `gate = 0.15` / `route_floor = 0.1`) failed as crutches (`0.84735` / `0.84163`) and were rejected.
- **H20 (`Step 2b`, `Step 2d` `SET_A` & `Step 2c` Multi-Variable Combinations `mv1..mv4`, `2026-11-08 → 11-09`):**
  - **Step 2b (`Fork v1.5` Speed & VRAM Proof):** Proved `grad_checkpoint=True` is mandatory (`5,005 MB` Peak VRAM vs `15.92 GiB` OOM at `n_steps=24`), and `Fix A1+A3` (`_own_moments` zero-temp-alloc) won `4/4` windows (`+35.1 char/s`, `-6.38 ms/step` paging).
  - **Step 2d (`step 1,961,489` `SET_A` Re-Verification):** Spared 3 late-blooming Maturation stars (`uid 167, 592, 632`) and locked `SET_A` (`496 → 481`, `-0.00110 nats` step-0 gain).
  - **Step 2c (`mv1..mv4` Complete, [`final_exam_all11_results.json`](../benchmarks/birth_bench/final_exam_all11_results.json)):** Locked our **Two-Speed Niche Strategy** — **`MV3` (`8p + B1 + orth=0.85`)** won Phase 1–2 (`0.8540` Part 1 #1, `8/8` adults, `min_rec = 2.13%` #1), and **`MV4` (`4p + B1 + orth=0.30`)** won Phase 4–5 (`Exam11 = 0.8379` tied #1, `8/8` adults, `mean_gate = +0.0303` = `+97%`).
- **H21 (`Fork v1.5 LaneSchedule` & Round 3 Launch on `Woody`, `2026-11-08 → 11-09`):** Fixed `from_state()` inherited read-count bug (`read[k] = 0.0` for new lanes), added `FREE_EPOCHS = 3.0` (`reread = 1.0`) + anti-overfitting clamp (`al = max(0.0, al)` past `2.0` epochs) + `growth.max_experts` (`552 → 600`), and launched Round 3 on `Woody`.
- **H22 (`Mellantest-R2`: Frozen Out-of-Distribution Generalization at `step 1,961,489`, `2026-11-09`):**
  - **`PG19, frozen` (`100` books, `41.29M` bytes, `context 4096`):** **`1.9189 bits/byte` (`1.3301 nats`)** — beating upstream `volotat/mini-AGI`'s `1.9950 bits/byte` by **`-0.0761 BPB` (`-3.8%`)** despite a 50% Swedish Round 2 diet!
  - **`enwik9, frozen`:** `2.0714 ± 0.0085 bits/byte`; **12 Frozen R3 Lanes:** `comp11 = 1.0546 nats` (`1.5214 BPB`).

---

## Part V — Round 3 Phases 1–3, Hidden-State Geometry & Round 4 Stages 1–5 / B / C (`H23–H35`)

- **H23 (`Fork v1.6` Stage 1–2 Benchmark & UTF-8 `Loop Practice`, `2026-11-09`):** Adapted upstream `Loop Practice` (`E56–E59`) with UTF-8 multibyte guards (`å/ä/ö` `0xC3`). On `3,000` frozen steps, `every=8` cut hard opening loops by **`-90%` (`29/72 → 3/72`)** and reversed 6-rep self-reinforcement (`0.673 → 0.943` became `0.671 → 0.597`); `every=12` cut loops `-76%` (`7/72`) while preserving `99.5%` legitimate math variable copying. Also caught and fixed `FolderEvaluator(cfg.block)` vs `ctx_now` (`train.py:929`).
- **H24 (5-Generation Router Geometry on `Woody` at `534` Experts, `2026-11-10`):** Proved `50 / 50` (`100%`) graduated `MV3` pioneers active (`mean nearest-neighbor cos = 0.213`, `0` clones `> 0.70`), `N_eff = 264.5`, and `Top-31 = 21.6%` (vs `54%` upstream).
- **H25 (`repo_v17` & `repo_v18` Single-Variable Library Waves, `2026-11-10`):** Implemented 14 isolated candidate arms with verified step-0 `max_logit_diff = 0.0` (Per-Step Clock `[24, 512]`, `OpenFable Loop-LoRA`, `DynMoE` Orphan & Nucleus Routing, `MoEUT` cross-depth balance & `sel_o`, Trunk Anchor, Value Anchor, `--grad-accum 2` + `--skip-train-halt-sync 1`, and `Titans-MAG`).
- **H26 (Round 3 Phase 2 Forensics at `560.6M`, `2026-11-11`):**
  - **`H26a` Cold-start vs. continuation arithmetic:** `sv-matte` missed cold prompt line 1 (`7`) then solved `5/5` self-generated decimal tens-carries (`43,1+29,8=71,9` etc.); mandated separate `first_answer` and `continuation` scoring.
  - **`H26b` Format bleed:** `6.24%` math share briefly colored small neighbor lanes.
  - **`H26c` Primary signal rule:** `2.28M`-byte `huset-r3` pollutes `HO12` — **`comp11` locked as primary metric**.
  - **`H26d` Prune by admissions, never gate:** `Arm 2 live` rightly pruned `uid 118` (`gate +0.3525` #2 highest in pool, `0.000%` `recent`).
- **H27 (Power-Law Trajectory & Self-Correction at `670.8M`, `2026-11-11`):** Withdrew an earlier same-day draft claiming a `600M` plateau. Power law `L = A·D^-0.0462` fitted on `150–600M` predicted `0.7873` vs observed `0.7872` (`z = -0.07`), forecasting `0.771` @ `1,000M`, `0.757` @ `1,500M`, and `0.733` @ `3,033M`.
- **H28 (Unique Coverage, Math Blindness & `Governor` Noise, `2026-11-11 → 11-13`):**
  - **`H28a` Read ≠ Covered:** Sampling with replacement (`1 - exp(-read/size)`) meant `3,033M` read covers `~47–48%` of unique corpus text under `auto` shares (`sv-web ~20–26%` vs `huset ~52` epochs).
  - **`H28c` Math loss blindness:** Answer digits are `2.2%` of math characters (`<= 0.05 nats/char` even if all wrong).
  - **`H28f` `huset-r3` `Plasticity` drag:** `HO12` step-to-step noise was **`2.52×` higher than `comp11`** (`r = 0.9989` with `huset-r3`), decaying `Plasticity` rate to `x0.851` vs `x0.995` on `comp11` (`-14.8%` unnecessary LR drop), while `clip = 1.0` was proven non-throttling under `Muon` momentum normalization.
- **H29 (Forensic Audit of Stages 1–4 & Stage 5 Rate-Matched Confirmation, `2026-11-11 → 11-12`):**
  - **`H29a` LR Regime Confound Caught:** `s2_arm1` and `s3_arm6` crossed `FLOOR_JUMP = 0.25` from inherited R2 `prev = 0.6957` and doubled LR (`x0.504 → x1.000`) while `s2_arm0` stayed at `x0.504`; earlier `+0.0574` LP cost claims were withdrawn.
  - **`H29b–c` Replica Noise Floor (`rms = 0.0019`, `2σ ≈ ±0.004 nats`):** Rejected `cross_depth_balance` (`+0.0239`), `step_clock` (`+0.0086`), `nucleus_routing` (`+0.0086`), and `trunk_anchor` (`+0.0055`).
  - **Stage 5 Confirmation (`5/5` arms at matched `--lr-reset` `x1.000`):** Proved `Loop Practice` has **zero net `comp11` cost** (`+0.0031 nats`, `4/72` loops) while fixed `every=12, lam=0.50` collapses `TP6` (`0.932 → 0.168`, motivating adaptive `LP16/0.35`); proved `Titans` null on `3k` steps (`-0.0008` vs `128 KB` control `s5_arm1`); and reproduced **`DynMoE` Orphan birth (`s5_arm4`: `-0.0093 nats` across `10/11` lanes)**.
- **H30 (Hidden-State Geometric Convergence Across Lineages, Part 1, `2026-11-12 → 11-13`):** Across `12` fixed `4,096`-token blocks (`768 × 512`), two checkpoints branched `536k` steps apart (`r2_slut_1961k` vs `r3_birth_1453k`) started at **`CKA = 0.5418` (`Procrustes R² = 0.3081`)** and converged onto shared R3 geometry once trained on R3 (**`CKA = 0.8587`, `R² = 0.7052`** at `18k`), while four distinct mechanisms clustered at **`CKA = 0.8941–0.9027`**. *(Caveat recorded: shared pre-`1,302k` ancestry.)*
- **H31 (`LaneSchedule` Small-Lane Bandwidth Spike & Self-Resolution, `2026-11-13`):** Traced why `2.28M`-byte `huset-r3` briefly hit a `25%` target (`14.1%` peak actual share) at Phase 3 entry (`worth()` dividing positive noisy slopes by small `read`), verified its self-decay back to the `2.08%` floor at `Chk 191`, and locked `if epochs >= 10.0: return 0.0` for Round 4 (`H36` Bug 3).
- **H32 (Empty-Slice `0.0 * NaN` Trap Under `--skip-train-halt-sync 1`, `2026-11-13`):** When all `2,048` tokens halted before pass 24, `active` selected `0` tokens (`[1, 0, 512]`), turning `w.sum(-1).mean()` into `NaN`; IEEE `0.0 * NaN = NaN` tainted scalar `float(loss)` and silently froze `_may_grow` at `482` experts. Fixed via zero-sync `if B * T == 0: return torch.zeros_like(x)` in `PooledMLP._route` (`0` `NaN`s across all subsequent runs).
- **H33 (Phase 3 Breakthrough `< 0.760` & `13.94%` RLHF Refusal Discovery, `2026-11-13`):** `Woody` hit `comp11 = 0.7594` and `N_eff = 401.6 / 552`; tracing `31%` `"As an AI..."` completions in `en-chatt-r3` uncovered `2,274 / 16,316` (`13.94%`) RLHF-contaminated docs in `en-chatt-r4` (`2,033` scrubbed in Wash Round 3).
- **H34 (Complementary `Orphan × LP16` Geometry & `--grad-accum 2` Slot Audit, `2026-11-13`):** Showed `Orphan` (`mean max_cos = 0.547`) wins broad prose/wiki while `LP16/0.35` (`8/8` adults, `-86%` loops) wins `en-reasoning -0.0220` & `en-stories -0.0291`; caught unstepped-gradient eviction hazard in naive `--grad-accum 2` (fixed in `H36` Bug 5).
- **H35 (Stage B Record `0.8563`, `Sampler(T=0.5)` `0/72` Loops & R4 Math Wash, `2026-11-14`):**
  - **Stage B (`18k` lifecycle @ `x1.000`):** **`b_arm3` (`Orphan + LP16/0.35 + skip-halt-sync + GA2`)** set an all-time `18k` record **`exam_comp11 = 0.8563` (`-0.0268 nats` vs control, `3/72` loops)**.
  - **Stage C (`E62` Decoding Audit):** **`Sampler(temperature=0.5)`** cut opening loops on `s5_arm4` (no LP) from `31/72` to **`0 / 72` (`rep8 = 14.2%`)** while preserving `Stockholm` (`R-C1` adopted).
  - **Woody Phase 3:** Reached `comp11 = 0.7436` (`Chk 225`) and `N_eff = 417.0 / 552`. Repaired all 3 `sv-matte-r4` defects (`M1–M3 → 0`) and hex-verified `67,205` `<think>` blocks (`ID 256/257`).

---

## Part VI — `repo_v20` 7 Bugfixes, Round 3 Phases 4–6 (`100.28%`) & The Complete 36-Arm Round 4 Finalist Suite (`H36–H44`)

- **H36 (`2026-11-15` — `repo_v20`: Seven Source-Level Bugfixes, `Pre-Fas4 Prune 1A` `-0.0060 nats`, and Launch of `54,000`-Step Finalists `F0a–F5`):**
  - **Mid-Round Freeze & `Pre-Fas4 Prune 1A` (`552 → 542` on `Woody` at `step 2,697,009` / `1,505.44M`):** Sealed `archive-runda3-fas3-2697009` across 3 hosts (`comp11 = 0.7587` last-10 mean, `28.44%` unique coverage). Excising 10 verified experts (`4` brakes `[373, 756, 867, 627]` + `6` deadweights) improved 132-block exam loss by **`Δcomp11 = -0.006034 ± 0.000707 nats` across `11 / 11` competence lanes** before launching Phase 4 (`MV4` `542 → 600`).
  - **Seven Critical Fixes in `repo_v20` (All 7 Pre-Flight Gates Green, Peak 24-Pass 8k VRAM `5.60 / 11.63 GiB`):**
    1. *Causal `1×` `Titans-MAG` ingestion:* Prevented `FileReader.step(learn=True)` sliding-window re-forwards from writing chunks `2–4×` in training vs `1×` in `eval()` (`max |M_train − M_eval| = 2.90e-03`).
    2. *Competence-only `Governor`/`Plasticity` (`H28f`):* Excluded `huset*` from scalar LR steering.
    3. *`LaneSchedule.worth() = 0.0` at `epochs >= 10.0` (`H31`).*
    4. *`PagedPool` `eval()` isolation:* Guarded `admits`, `ever`, and `last_seen` under `if self._trains:`.
    5. *Slot-safe `--grad-accum 2` & `opt.step()`-aligned `Loop Practice`:* Eviction prefers clean slots, zeroes `p.grad[s]` on swap, and counts completed optimizer steps rather than micro-steps.
    6. *`--plasticity-fresh 1`:* Clean `Plasticity(scale=1.0)` without inherited R3 `prev`/`S`/`F` history.
    7. *Hardlinked `r4_frozen19_{train,val}` (`0` nested `cl_val/`, `0` shared SHA-256) + unified 16-prompt R3+R4 sample list.*

- **H37 (`2026-11-15` — Parallel Deep Dives: `R-F0` Locked, `R3 → R4` Brain Remodeling in `F1`, `Woody` Phase 4 `0.7356` Breakthrough, and the `u66` `seed_from` Parent Trap):**
  - **`H37a` (`Labb` `F0a/F0b` Complete & `F1` at `66.7%`):** `f0a_r4_unjoined` (`0.7822`) beat `f0b_r4_passage_joint` (`0.7982`), locking `--passage-joint 0` (`R-F0`). In `F1`, Grade 4–6 subjects (`K4`) spontaneously awakened semi-dormant R1/R2 veterans `10–20×` (`u634: 1.31% → 17.85%`, `u572: 0.76% → 14.72%`) while relieving overloaded R3 generalists (`u756: 75.4% → 39.4%`), lifting `N_eff(recent)` to `364.5` (`17/19` active R4 adults) and collapsing `sv-kod` `[raw]` loops `42.4% → 4.4%` (`31/31` valid Python). Traced `0/31` closed Swedish `</think>` in `F1` to `r4_frozen19` having been snapshotted before Wash Round 7 (`0.90 MB` legacy `<|think|>`).
  - **`H37b–c` (`Woody` Phase 4 at `1,728.1M`, `568` Experts & `seed_from` Discovery):** `comp11` broke statistically below the `H27` power law (**`0.7356` record, `z = -2.18`**) with `72.2%` cold `en-matte`. Forensic code inspection explained why `65.2%` (`15/23`) `MV4` children were active vs `91.1%` in `MV3`: `pool.py:983` (`seed_from = pool.use.argmax()`) + `paged.py:1211` (`pick[0] = seed_from`) hardcoded semi-dormant R1 founder **`u66` (`use = 6.58B`, current `recent = 0.26%`)** into `100%` of births, pulling ~5 low-`orth` (`0.30`) children into her dormant R1 valley. Monte Carlo simulation (`20,000 × 4` births) showed sublinear awake meritocracy (`recent^0.40 * sqrt(|gate|)`, `recent >= 0.50%`) eliminates dormant parents (`31.5% → 0.0%`) and lifts `N_eff_parents` from `202.9` to **`448.8`** — motivating **`Wave P`**.

- **H38 (`2026-11-16` — `Woody` Late Phase 4 at `1,910.4M` (`589` Experts, `comp11 = 0.7337`, `z = -3.01`), `Plasticity t = -4.71` Forensics & Secondary Sibling Clustering):**
  - **Self-Corrections to `H37b` (`+182.3M` later):** (1) `"As an AI..."` in unwashed `en-chatt-r3` oscillated back down (`51.4% → 29.0%`) rather than rising linearly; (2) `[raw]` `Stockholm` recovered `13.5% → 38.7%` mid-growth and two `u66`-valley children (`u876 → 2.20%`, `u886 → 1.68%`) woke up while younger siblings kept cohort adult share at `67.4%` (`31/46`); (3) `eff_s = 171,661` steps (`351.6M` bytes) governs Phase 5 swap eligibility.
  - **New Findings:** `comp11` hit **`0.7337`** (`7 / 11` competence lanes at all-time records, `N_eff(Δuse) = 447.9 / 589`, `sv-matte` follow-ups `89.3%`, `en-matte` `96.4%`). Proved `Plasticity`'s `deteriorating: t = -4.71` (`rate x0.581` vs `x0.892` on `comp11`) came 100% from `huset-r3` de-memorizing verbatim lines at `42.7` epochs, and rising `train_loss` (`0.681 → 0.759`) came from high-entropy prose carrying `78%` of chunks (fixed-share held-out actually fell `-0.0276 nats`).

- **H39 (`2026-11-17` — `Woody` Phase 5 at `2,168.5M` (`600` Experts, `6` Live Swaps, `comp11 = 0.7243`, `z = -7.65`) & `protected_live` Rescue of `u66`):**
  - **Refinements to `H38`:** (1) `"As an AI..."` rebounded to `69.0%` in Phase 5a (`sv-chatt 0.0%` across `361/361` checks), confirming R4's RLHF scrub is essential; (2) cold line-1 math dipped (`10.3%`) due to cold 32-slot VRAM paging at the `2.02%` lane floor while **warm follow-up math 2 lines later hit all-time records (`95.8%` `en-matte`, `95.1%` `sv-matte`)**; (3) `Arm 2 live` evicted `4` silent `MV4` valley children (`u873, u874, u894, u891`) + `2` dormant elders (`0 / 6 >= 1.0%` traffic) while **`protected_live` actively spared `u66` (Swap #3), `u815` (Swap #2), and `u830` (Swap #4)**.
  - **Records:** `comp11 = 0.7243` (`Chk 346`; Phase 5 mean `0.7343`, `z = -7.65`), `9 / 11` competence lanes at new Phase 4–5 records (`en-reasoning 0.538`), **`6 / 6` (`100%`) Phase 5 replacements (`u931..u936`) awake `>= 0.50%`**, `[adapted]` loops down to `21.9%`.

- **H40 (`2026-11-17` — `Labb` `f2_ctrl_ctx8192` Approved Under `R-F2` (`-0.345 nats` @8k, `-24%` Fewer Loops Without LP) & Early `F3` `-0.028 nats` Lead):**
  - **Two Technical Findings:** (1) `--maturation-after-steps` counted session-local `did`, causing restarted `F1` to run `24` swaps vs unbroken `F2`'s `12` (`after:` differed by only `0.0014 nats`; rule locked to use global `step - start_step`); (2) `F2@8192 - F2@4096 = +0.0072` came solely from higher-entropy late-file slices in `en-chatt-r4` (`+0.1840`); across the **other 17 competence lanes, `F2@8192` beat `F2@4096` by `-0.0033 nats`** (`sv-reasoning -0.1388`, `sv-so -0.0448`).
  - **`R-F2` Verdict (Approved):** Erased the `@8192` gap (`1.11645 → 0.77115`, **`-0.3453 nats`**), improved R3 retention (`-0.0009`), cut hard loops **`-23.8%` (`21/72 → 16/72`, `samples_rep8` `38.9% → 26.2%`) without `Loop Practice`**, and reproduced cross-round veteran remodeling (`Pearson r(F1, F2) = 0.8359`). At `+24.4M`, `F3` already led `F2` by **`-0.0280 nats`**.

- **H41 (`2026-11-19` — `Woody` Completes Phase 5 (`20 / 20` Swaps Across 4 `pick[0]` Eras) & Reaches `94.23%` in Phase 6 (`2,858.1M`, `comp11 = 0.7158`, `N_eff = 452.5 / 600`):**
  - **Complete Autopsy of All 20 Phase 5 Swaps:** After `u66` retired at Swap #7 (`2,173.6M`), `pick[0] = pool.use.argmax()` traversed four eras: `#1–#6 u66` (`6/6 >= 1.25%`), `#7–#10 u75` (`4/4 >= 0.91%`), `#11–#13 u81` (`1/3 >= 0.50%`, incl. `u943 @ 13.72%`), and **`#14–#20 u8` (`30.88%` active generalist), under whom `7 / 7` (`100%`) replacements (`u944..u950`) thrived (`1.85%–10.40%`, mean `5.47%`)**. All three `H39` falsifiers cleared (`19/20` evicted `< 1.0%` traffic; `fasvakt_runda3.py` locked `k: 0` cleanly at `2,519.50M` / `step 3,192,159`).
  - **Phase 6 Gains (`57` Swap-Free Checks):** `comp11` hit **`0.7158`** (`Chk 476`, last-10 `0.7221`, `z = -5.23`), `N_eff(Δuse)` hit **`452.5 / 600`** (`44/49` Phase 4 survivors & `18/20` Phase 5 replacements `>= 0.50%`), `sv-matte` follow-ups reached **`96.7%` (`88/91`)**, and `[adapted]` loops hit **`21.4%`**.

- **H42 (`2026-11-19` — `Labb` Finalists: `f3_synergy_ctx8192` Wins `R-F3` (`3 / 3` Green) & `f4_titans_mag_ctx8192` Falsified / Rejected Under `R-F4`):**
  - **`F3` Synergy (`ctx 8192 + Orphan + Adaptive LP16/0.35 + GA2 + skip-halt-sync` at `110.59M` chars — LOCKED FOUNDATION):**
    1. *Criterion 1 (`<= F2 - 0.006`):* **`r4_comp18@8192 = 0.73755`** vs `F2` `0.77115` (**`-0.03360 nats` — `5.6×` the required threshold, beating `F2` on `18 / 18` competence lanes + `huset-r4`!**) and `0.72350` @4k (`-0.04049` vs `F2`).
    2. *Criterion 2 (`loops <= 6/72`):* **`6 / 72` hard opening loops** (`-62.5%` vs `F2`, `-71.4%` vs `F1`).
    3. *Criterion 3 (`TP6 >= 0.50`):* Adaptive `Loop Practice` held self-reinforcement **completely flat (`TP1 → TP6 = 0.694 → 0.721`, vs `0.133` un-gated)** with `99.1%` / `98.9%` math variable copying.
    4. *Bonus — Halved R3 Forgetting:* **`r3_retention@4096 = 0.85511`** (`-0.04652 nats` better than `F2` across `11 / 11` R3 lanes, beating even `9.2M` `f0a` `0.86299`).
  - **`F4` `Titans-MAG` (`F3 + --use-titans-mem 1` — REJECTED PER `R-F4`):** Scored `0.73889` @8k (`+0.00135` vs `F3`), doubled loops (`12/72`), and yielded **`titans_cross_8k_gain = +0.00015 nats` (`0.000` cross-boundary effect, required `< -0.0050`)**.

- **H43 (`2026-11-20` — `Woody` Round 3 Passes `100%` (`3,041.70M / 3,033.27M` Bytes = `100.28%`, `Chk 507`), All-Time Records `comp11 = 0.7133` & `N_eff = 463.0 / 600`, and Two Forensic Corrections to `H41`):**
  - **Two Forensic Corrections (`+183.6M` / `31` checks later):**
    1. *RLHF refusal tracks live reading share `1:1`:* In `Fas 6b`, `"as an ai"` in unwashed `en-chatt-r3` rebounded `14.0% → 45.2%` even as `en-chatt-r3` set an all-time loss record (`0.783`), tracking `LaneSchedule`'s `en-chatt` share (`14.8% → 20.6%`) across all seven `90M` bands — while clean **`sv-chatt-r3` stood at `0.0%` across all `507 / 507` Round 3 checkpoints**.
    2. *Greedy 1-word `Stockholm` flips on `argmax` margin at rock-flat loss:* While `sv-wiki` 30-block held-out stayed completely flat (`0.933 → 0.935`, `t = -0.47`, zero forgetting), greedy `argmax` on the 10-word prompt dipped `71.9% → 6.5%` (`48.9%` Phase 6 overall) when `sv-wiki` share eased `8.2% → 5.7%`.
  - **All `H41` Falsifiers & `14:10 CET` ETA Cleared (Crossed `100%` at `Chk #506` `~14:11 CET`):** All-time Round 3 record **`comp11 = 0.7133`** (`Chk 499`; Phase 6 mean `0.7261 ± 0.0067`, **`z = -11.33`** below `H27`; `100%`-crossing last-10 `0.7236`, `z = -3.75`), **4 newly sharpened lane records** (`en-reasoning 0.507`, `en-chatt 0.783`, `sv-chatt 0.760`, `en-edu 0.703`, all still falling with `|t| > 4.2`), **`N_eff(Δuse) = 463.0 / 600` (`77.2%` peak**, `20 / 20` Phase 5 replacements awake incl. **`u950 @ 20.88%`**), `Plasticity = x0.383`, `[raw]` loops at R3 low **`28.8%`**, and **`46.69%` unique coverage** (`H28a`). Continues rolling untouched in `k: 0` through weekend evaluation.

- **H44 (`2026-11-20` — Complete Synthesis of All `36` Round 4 Benchmark Arms (`F0a–F5` 100% Complete), `Loop-LoRA` Multi-Axis Verdict, `Orphan + Wave P` Code Proof & Launch of `Wave P` (`repo_v21`):**
  - **`f5_loop_lora_ctx8192` (`F3 + --use-loop-lora 1`, `r=8`, `196k` params = `0.39 MB` at `110.59M` chars):**
    1. **#1 Across All 6 Aggregate Loss Metrics at `0%` Speed Cost (`1,653` vs `1,637 char/s`):** `r4_comp18@8192 = 0.73533` vs `F3` `0.73755` (**`-0.00222 nats`**, `18/18` negative leave-one-out subsets `[-0.0043, -0.0005]`), `r4_comp18@4096 = 0.72022` (`-0.00328`, `12/18` lanes), `after: = 0.7348`, `e63_in_doc = 0.83934` (`-0.00227`), `e63_boundary = 0.68945` (**`-0.01082 nats`**), and `r3_retention@4096 = 0.85328` (`-0.00183`).
    2. **Focus Domains & Depth Specialization:** Won the 6 reasoning/math/code focus lanes by **`-0.00400 nats` @8k and `-0.00489 nats` @4k** (`en-reasoning = 0.5005` record, `en-matte -0.0146`, cold `en-matte '57'` `38.6% → 57.1%`), hit suite-best **`samples_rep8 = 25.51%` (`0 / 16` sample loops)**, `loops = 8/72` (`TP1 → TP6 = 0.706 → 0.711`, flattest in suite), raised active newborn adults `14/24 → 17/24` (`70.8%`), and grew a bell-shaped `loop_lora_b` curve peaking at **pass 12 `rms = 0.01056` (`> 2.1×` `R-F5`'s `0.0050` floor)**. Because the 18-lane mean (`-0.00222`) landed inside the strict `-0.0050` gate on `r4_frozen19`'s legacy `0.9 MB` `sv-resonemang`, `Loop-LoRA` advances to `Wave P` Arm `p4_loop_lora_real_r4` on the real `24.9 MB` canonical `sv-reasoning-r4` `<think>` corpus.
  - **Three Source-Code Findings Built into `repo_v21` (`Wave P`, Live on `Labb` Since `2026-11-20 16:07 CET`):**
    1. *Why `F3–F5` had `21–25%` silent newborns vs `8%` in `F2`:* `Orphan` (`paged.py:1340`) moved only the *router row* (`max_cos = 0.538`) while `paged.py:1211` still forced dormant `u66` into `pick[0]` of the *FFN weights*. `Wave P` tests `p1_sublinear_voice`, `p2_age_fair_voice`, and `p3_role_quartet` (`0%` dormant parents) directly alongside `Orphan` against `p0_ctrl_seed_u66`.
    2. *`--context-gain-min -1.0` & `--passage 24576`:* Ensures deterministic `8,192` window completion (preventing `wants_more` from stopping at `7,640–7,649`) and `99.9%` randomized shard offsets (`train.py:492`) on the frozen `58,832`-shard `64 KB` Round 4 corpus.
    3. *Size-aware `LaneSchedule` floor (`MIN_SIZE_FRAC = 0.25`) & upstream `_dry_read_dir` (`6/6 PASS`):* Guarantees `sv-web-r4` (`33.1%` of R4) a `>= 8.40%` floor instead of `1.32%`, and protects live weights during dry-read inspections.
