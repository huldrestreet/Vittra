# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-13 04:05 CET*

## 1. Production Model (`Woody` — Round 3 **Phase 3 LIVE** (`k: 0`, maturation 1), `Husets Fork v1.5`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, routed SwiGLU experts `d_ff=2048` growing **`481 → 552` in Phases 1–2 → `600` in Phases 4–5**, `resident=32` VRAM slots, `ram_capacity=640`, `top_k=8`).
- **Round 3 Corpus (`runda3_train` + `runda3_cl_val`):** **`3,033,271,019` characters across `103,605` shards in 12 balanced lanes** (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).
- **Round 3 6-Phase Schedule (`~500M` chars per phase, `~10.5` days total at `~3,445 char/s`):**
  1. **Phase 1 (`0 → 500M` chars, `0–16.5%`, COMPLETE):** Pioneer Growth **`481 → 552` experts (`+71` pioneers)** at `every_chars: 7,000,000`, `max_experts: 552` using **`MV3` (`8` parents / `256` units + `B1` energy rescaling + `C1` `orth = 0.85`)**.
  2. **Phase 2 (`500M → 1,000M` chars, `16.5–33.0%`, COMPLETE):** Consolidation 1 at the `552` ceiling (`24` `+1/-1` swaps with `Arm 2 live` + `MV3`).
  3. **Phase 3 (`1,000M → 1,517M` chars, `33.0–50.0%`, LIVE NOW):** Maturation Phase 1 (`growth.k: 0` over `517M` chars `> 325M` survival so all `552` experts graduate to 100% adulthood before Phase 4; `Phase 3b` analysis at `1,500M`).
  4. **Phase 4 (`1,517M → 2,017M` chars, `50.0–66.5%`):** Directed Growth 2 **`552 → 600` experts (`+48` specialists)** at `every_chars: 10,400,000`, `max_experts: 600` using **`MV4` (`4` parents / `512` units + `B1` energy rescaling + `C2` `orth = 0.30`)**.
  5. **Phase 5 (`2,017M → 2,517M` chars, `66.5–83.0%`):** Consolidation 2 at the `600` ceiling (`~16` `+1/-1` swaps with `Arm 2 live` + `MV4`).
  6. **Phase 6 (`2,517M → 3,033M` chars, `83.0–100.0%`):** Final Maturation (`growth.k: 0` over `516M` chars so all `600 / 600` experts are 100% mature adults at Round 3 exit).
- **Live Telemetry in Round 3 Phase 3 (`Woody` at `step 2,468,339`, `Chk 170`, `1,037.1M` chars = `34.19%` of R3 / `7.25%` of Phase 3, read 2026-11-13 04:01 CET):**
  * **Phase 3 switched at `00:58:27 CET` (step `2,450,664`, `1,000.92M` chars):** `fasvakt_runda3.py` wrote `k: 1 -> 0` atomically (backup `config.yaml.bak-fasvakt-20261113-005827`), verified by **6 consecutive swap-free checks (`Chk 165–170`)**, then exited 0 (only `fas3` was armed). Phase 4/6 remain unarmed by design.
  * Speed: **`~3,346–3,392 char/s` reading** (`11.62M` chars/hour over last 10 checks), `RAM hit rate = 1.00`, `VRAM ~4.8 GB`, GPU `99%`.
  * Held-Out: **all-time best `comp11 = 0.7654` at `Chk 149` (`908.9M`)**; in Phase 3 (`Chk 164–170`), `comp11` reached **`0.7660` (`Chk 167`, `1,019M`)**, `0.7741` (`Chk 168`), `0.7766` (`Chk 169`), `0.7770` (`Chk 170`), with Phase 3 mean `0.7754`. Power-law check (`150–600M` fit): all 71 checks at `600M+` average `0.7802` vs predicted `0.7788` (`z = +1.51`), and the 6 Phase-3 checks (`1,000–1,031M`) average `0.7751` vs predicted `0.7705` (`z = +1.45`; `farska8` `0.9038` vs `0.9033`, `z = +0.12`) — **right on the power law** (`H27`). Forecast `0.7568` at the `1,500M` freeze.
  * Phase 2–3 lane trends (`497M → 1,031.1M`, 88 checks): **8 of 11 competence lanes fall significantly** (`en-stories t -14.3`, `sv-wiki -11.9`, `sv-web -9.2`, `en-chatt -6.8`, `sv-chatt -5.8`, `sv-en-par -5.3`, `en-edu -4.5`, `en-reasoning -2.1`); only the two saturated math lanes drifted up (`en-matte` turned back down `-0.0128/100M`, `t = -2.11` over the last 20 checks).
  * Pool (`k: 0` static maturation): **`552 / 552` experts, all 100% unsupported adults (`min age = 24,945` steps vs `4,500` trial)**. Interval `N_eff(use) = 351.7–360.6` (`N_eff(recent) = 320.7`), cumulative `N_eff(admits) = 430.0`, `Top-31 = 20.5–21.9%`, `zero-recent = 0`. **`91/95` R3-born survive and carry `17.73%` of the work** (`1.08×` parity: `66` Phase-1 pioneers carry `13.46%` = `1.13×`, `25` Phase-2 replacements carry `4.27%` = `0.94×`). In pure `k: 0` Phase 3, **`16/24` Phase-2 replacements sit `>= 0.25×` even share and `6/24` sit `>= 1.0×`**, led by `uid 861` (`4.38×`), `uid 872` (`4.24×`), `uid 871` (`3.02×`), `uid 862` (`2.81×`), `uid 854` (`1.99×`), and `uid 858` (`1.09×`). `30` experts in the full pool sit `< 5%` of an even share (`28` pre-R3, `2` R3-born) — ready for `Pre-Phase 4 Prune` analysis at `1,500M`.
  * **Assessed `H28f` & `H31` at `1,031–1,037M`:**
    1. **Governor `HO12` vs `comp11` (`H28f`):** `huset-r3` inflates step-to-step held-out noise by **`2.52×`** (`0.0169` vs `0.0067`, `r = 0.9989` with `HO12 - comp11`), causing `Plasticity` (`T_MID = 2.2`) to ease `rate` to **`x0.851`** (`lr = 2.55e-4`), whereas `Plasticity` on `comp11` keeps `rate` at **`x0.995`**. Gradient norm `4.1–4.9` vs `clip = 1.0` does **not** throttle `Muon` (`minagi/muon.py` normalises momentum `X / X.norm()` before Newton-Schulz).
    2. **`LaneSchedule` (`H31`):** `huset-r3` (`26.9` epochs) crossed **`10.19% → 10.9%` actual share** at `Chk 169–170` (confirming `H31`'s `>10%` falsifier threshold), while its target moderated from `25.0%` (`CEIL`) to `20.05%` as `en-wiki` (`12.9%`) and `en-chatt` (`10.6%`) gained `abs(al)` weight under the `< 2.0` epoch rule. Simulation to `1,500M` shows `huset` peaks `~12–14%` before `reread` decays it to `6.2%`, giving **`28.0%` unique corpus coverage at the `1,500M` freeze**.
  * **Phase 3 window:** `1,037.1M → 1,500M` chars (`462.9M` left ≈ `39.8 h` pure reading at `11.62M/h`) → freeze **Saturday 2026-11-14 around `19:50 CET`** (plus any Friday afternoon Windows pause), before any growth to 600.
  * **Archived (`Chk 110`, `670.83M`, 2026-11-11):** `comp11 0.7777`, `N_eff 365`, `Top-31 20.4%`, unique coverage `~15%` (`~48%` at `3,033M`).
  * **Diagnostics (`H26–H28`):** `comp11` is the primary signal but cannot see coverage, arithmetic or generation (`H28`); `K1–K3` in the telemetry script are lane groups, not age cohorts; math-lane loss is blind to answer correctness (`H28c`).
  * **Open proposals for Phase 3b (not settled, from `H27–H28`):** (1) judge `comp11` at the freeze against the forecast `0.757` (`> 0.767` regime limit, `< 0.747` Phase 3 gain); (2) keyed arithmetic suite, `≥ 50` unseen items per language, cold prompt; (3) owner's call on coverage (`~30%` seen at the freeze, `~48%` at `3,033M`) before Phase 4 starts as a new process; (4) `huset-r3` passes and a larger held-out set for it; (5) `≥ 20` prompts per lane for language mixing and task-following; (6) rank `Pre-Phase 4 Prune` candidates on `use`-delta share and follow up the ceiling replacements `uid 849–856`; (7) re-run the governor's evidence with and without `huset`, and check the `4.2` gradient norm against the clip of `1`. Full Swedish text: section "Fas 3b — förslag från djupdyket 2026-11-11" in the R3 expert plan.
  * **Archived telemetry (`560.6M`, `Chk 92`):** best `comp11 0.7821` at `Chk 90`, `75/75` R3-born retained, shares then led by `en-wiki 15.40%` / `en-reasoning 14.97%` / `en-edu 14.01%` (`H26`).
  * **Phase 1 archive (for comparison, `Chk 46–61`, `367–378M` chars):** `comp11` fell `0.8409 → 0.8048` (`Chk 46` record at the time), `HO12 = 0.8287`, `en-reasoning-r3 = 0.737`, `sv-en-par-r3 = 0.691`, `en-edu-r3 = 0.839`. **5-generation ecology at `Chk 61` (`534` exp):** `50 / 50` graduated `MV3` pioneers alive, `N_eff = 264.5` active experts (`Top-31` only `21.6%`), pioneer niche `mean max_cos = 0.213`, adult router L2 norm `0.582` at birth with `gate` maturing `0.019 → 0.040+`. Phase 1 reached `552` experts at `~493M` chars and switched automatically into Phase 2 (`--prune-policy live --ceiling-turn-mod 3`).

---

## 2. Sealed Round 2 Archive & `Mellantest-R2` (`step 1,961,489`, `496` Adult Experts, Write-Protected `a-w`)

- **Final Sealed Round 2 Position:** **`step 1,961,489`** | **`4,017,131,520` characters read in Round 2 (`116.73%`)** | **`4,720.5M` (`4.72B`) cumulative characters across Rounds 1 & 2**.
- **All-Time Record Round 2 Held-Out (`22` blocks `< 0.7000`):**
  * **Total Held-Out:** **`0.6935 nats`** (`step 1,944,011`, `1.0005 bits/char`, perplexity `2.00`)
  * **4 Real Domains (excl. `huset`):** **`0.8642 nats`** (`sv-wiki 0.768`, `sv-grund-wiki 0.834`, `eng-edu 0.844`, `sv-grund-web 0.990`)
- **Completed Inter-Round Benchmark (`Mellantest-R2`, [`benchmarks/mellantest/mellantest-R2.json`](../benchmarks/mellantest/mellantest-R2.json)):**
  * **`PG19, frozen` (`100` books, `41.29M` bytes, `context 4096`):** **`1.9189 bits/byte`** (`1.3301 nats`) — **beating upstream `volotat/mini-AGI`'s published `1.9950 bits/byte` by `-0.0761 BPB` (`-3.8%`)**!
  * **`enwik9, frozen` (`2,000 × 2,048` bytes):** **`2.0714 ± 0.0085 bits/byte`** (baseline for `R2 → R3 → R4`).
  * **12 Frozen R3 Lanes (`comp11` / `all12` at R2 exit):** **`1.5214 BPB` (`1.0546 nats`)** / `1.6818 BPB` (`1.1657 nats`).

---

## 3. Completed Pre-Round 3 Benchmarks (`Prune-Bench`, 11-Arm `Birth-Bench` + `Steg 2c`, `Steg 2b` & `Steg 2d`)

- **`Prune-Bench` (`8/8` Arms Complete):** Proved mandatory `150M`-character youth protection (`Arm 6/7`), `Arm 2 (live)` intra-round pruning policy, and step-0 surgical `Pre-R3 Prune`.
- **Two-Part `Birth-Bench` + Multi-Variable Suite (`11/11` Arms Complete — `Arm 0..6` + `mv1..mv4`, [`benchmarks/birth_bench/final_exam_all11_results.json`](../benchmarks/birth_bench/final_exam_all11_results.json)):**
  * **Phase 1–2 Winner (`MV3: 8p + B1 + orth=0.85`):** **#1 Part 1 Record (`0.8540 ± 0.0160` total / `0.8331` comp11 / `0.5761` #1 on Cohort 3 New R3 Lanes)** and **`8/8` (`100%`) adult survivors in Part 2 with `min_rec = 2.13%` (#1 highest floor of all 11 arms!)** and `36.2%` 8-gram repetition (#2 lowest).
  * **Phase 4–5 Winner (`MV4: 4p + B1 + orth=0.30`):** **Tied #1 on the Disjoint Final Exam (`Exam11 = 0.8379`)** with **`8/8` (`100%`) adult survivors** and **#1 mean adult gate `+0.0303` (`+97%` over baseline!)**.
- **`Steg 2b` (`Fork v1.5` Speed & Equivalence Test):** Verified `grad_checkpoint=True` is required to prevent 24-loop OOM on 16 GB VRAM (`5,005 MB` Peak VRAM), and proved `Fix A1+A3` wins 4/4 windows (`+35.1 char/s`, `-7.47 ms/step`).
- **`Steg 2d` (`step 1,961,489` Per-Lane Ablation, `SET_A`):** Spared the 3 late-blooming Maturation stars (`uid 167, 592, 632`) and removed the 15 verified `step 1,961,489` brakes/deadweights (`SET_A`), improving 360-block R3 step-0 loss by `-0.00110 nats`.

---

## 4. Next Up: Building Round 4 ("Mellanstadiet / Grade 4–6", 19 Symmetric Lanes, `~4.55B` Chars) & `Fork v1.6` Code Benchmark (`H23–H25`, audited in `H29`)

While `Woody` trains Round 3 over the next ~9 days, we are running two parallel Round 4 streams on `Labb`:
1. **Round 4 Dataset & Hygiene Build (`runda4_mellanstadiet_plan.md` — 19/19 LANES PACKED & GREEN IN STAGING):**
   - All **19 of 19 symmetric Round 4 lanes (`87,549` shards = `2,454.95 MB` train + `561` shards = `15.65 MB` / `3,821.7` blocks `cl_val`)** are now packed and verified GREEN (`verifiera_lane_r4.py --grind`, `0` missing index entries, `0` train/val overlap, cross-lane deduped and spam/ad/cookie-scrubbed).
2. **`H23–H25` — Multi-Wave Single-Variable Architectural Benchmark Suite on `Labb` GPU (`benchmarks/r4_code_bench/`):**
   - **Stage 1 (`k: 0`, `3,000` steps/arm, COMPLETE):**
     * `s1_arm0_baseline_v15`: `comp11 = 0.8636`, `K3 = 0.6083`, `29 / 72` hard loops (`13/36` sv, `16/36` en).
     * `s1_arm1_loop_practice_8` (`every=8, lam=0.50`): `comp11 = 0.8746`, **`3 / 72` loops (`-90%`)**, reversed self-reinforcement slope `0.671 → 0.597`.
     * `s1_arm2_loop_practice_12` (`every=12, lam=0.50`): **`comp11 = 0.8655`, beats baseline on Cohort 3 New R3 Lanes (`0.6024` vs `0.6083`)**, cuts hard loops by **`-76%` (`29/72 → 7/72`, Swedish `-85%` `13→2`)**, and preserves `99.5%` / `99.0%` legitimate variable copying in math!
   - **Stage 2 (`18,000` steps 3-Phase Lifecycle, COMPLETE — comparison withdrawn, see `H29a`):**
     * `s2_arm0_lifecycle_v15` (`lp=0`): `comp11 = 0.8279`, `7 / 8` adult survivors, `23 / 72` loops, rate `x0.504 → x0.495` throughout.
     * `s2_arm1_lifecycle_v16` (`every=12, lam=0.50`): `comp11 = 0.8853`, `8 / 8` survivors, `2 / 72` loops — but the governor's regime rule doubled its rate (`x0.504 → x1.000`) near step `~3,750`, so neither the `+0.0574` nor the survivor/gate advantage can be attributed to `Loop Practice`.
   - **Stage 3 (`repo_v17`, COMPLETE, 6 arms):** `ctx8192_128k` (`0.9384` at `4096` / `0.9250` at `8192` — `+0.075` worse than the trained baseline at `4096`; shows the window can be grown and is used, net value open), `lp12/0.25` (`+0.0115`, `9` loops), `lp16/0.35` (`+0.0039`, `14` loops), `MoEUT` cross-depth balance (`+0.0239`), `Trunk Anchor` (`+0.0055`), `DynMoE` orphan-guided birth (`18,000` steps, `0.8734`, also at doubled rate — verdict open).
   - **Stage 4 (`repo_v18`, 7/7 arms COMPLETE):** `step_clock` `+0.0086`, `nucleus_routing` `+0.0086`, `value_residual` `+0.0027`, `sel_o` `+0.0012`, `loop_lora` `−0.0015` (the last three inside the replica noise band; their new tensors did not leave zero in `3,000` steps); `s4_arm6_accum2_syncfix` `comp11 = 0.8568` (`−0.0067` on `comp11`, `+0.2386` on `huset-r3`, `30/72` loops); `s4_arm7_titans_mag` (`128 KB` shards) `comp11 = 0.8962` (`23/72` loops, `cross_window_gain = −0.000163`).
   - **Stage 5 (Wave 4, `repo_v18`, `5/5` arms COMPLETE `2026-11-12 23:45 CET`, `Labb` GPU now free):**
     * `s5_arm0_v18_control` (`3k`, `32 KB`, `rate 0.504`): `comp11 = 0.8674` (`+0.0038` vs `s1_arm0` `0.8636`, inside replica noise), `26/72` loops, `TP6 = 0.945`.
     * `s5_arm1_128k_control` (`3k`, `128 KB`, `rate 0.504`): `comp11 = 0.8970` (`30/72` loops) — proves `s4_arm7_titans_mag` (`0.8962`) was `−0.0008` (zero effect on `3k` steps).
     * `s5_arm2_lifecycle_ctrl_lr1` (`18k`, flags off, `--lr-reset` `x1.000`): `comp11 = 0.8832`, `22/72` loops, `TP6 = 0.932`, `8/8` survivors (`mean_rec = 5.74%`). Rate doubling alone explains `+0.0553 nats` vs `s2_arm0` (`0.8279`).
     * `s5_arm3_lifecycle_lp12_lr1` (`18k`, `LP12 lam=0.50`, `--lr-reset` `x1.000`): **`comp11 = 0.8862` (`+0.0031` vs `s5_arm2`, inside noise — `H29` confirmed!)**, **`4/72` loops**, `7/8` survivors (`6.10%`), **`TP6 = 0.168`** (over-dose over `18k` → Stage B uses milder `every=16, lam=0.35` or epoch cap).
     * `s5_arm4_lifecycle_orphan_lr1` (`18k`, `--birth-orphan-guided 1`, `--lr-reset` `x1.000`): **`comp11 = 0.8738` (`−0.0093 nats` BETTER than `s5_arm2`!)**, `21/72` loops, `TP6 = 0.940`, `6/8` survivors (`uid 785 = 22.75%`), beating control on **10 of 11 competence lanes**.
- **Audit (`H29`, 2026-11-11, confirmed by Stage 5 on 2026-11-12; Stage B live on 2026-11-13):**
  * **Stage B (`run_r4_stageB_synergy.py`, `18k` lifecycle, `--lr-reset` `x1.000`):**
    1. `b_arm1_lp16_lam035_lr1` (`every=16, lam=0.35`, COMPLETE): **`comp11 = 0.8788` (`-0.0044 nats` better than `s5_arm2` control `0.8832`!)**, **`3/72` loops (`-86%`, `0` loops in Swedish chat/math/web/stories)**, `99.3%`/`99.4%` math variable copying preserved, **`8/8` (`100%`) adult survivors** (`min_rec = 1.16%`, `mean_rec = 5.40%`), `TP6 = 0.222`.
    2. **Empty-slice `NaN` bug caught & fixed in `--skip-train-halt-sync 1` (`H32`, 2026-11-13):** First run of `b_arm2` stopped growing at `482` experts (`1` child instead of `8`, `comp11 = 0.8929`) because when all `2,048` tokens halted on a deep pass (`B * T == 0`), `PooledMLP._route` evaluated `w_tok.mean()` on a 0-element tensor (`NaN`), turning `0.0 * NaN` scalar `loss` into `NaN` (`train nan`), which made `last_gap = NaN` and `_may_grow(NaN, 0.4) == False`. Fixed in `minagi/pool.py` (`if B * T == 0: return torch.zeros_like(x)`), verified finite under forced 24-pass early halt, archived the invalid run (`_archived_nanbug_b_arm2_*`), and relaunched clean `b_arm2` + `b_arm3` (`PID 12746`).
  * `H30` Part 1 (hidden-state geometric convergence / CKA across lineages) complete; Part 2 awaits the `1,500M` Woody freeze.
