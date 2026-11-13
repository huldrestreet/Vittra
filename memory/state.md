# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-13 15:55 CET*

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
- **Live Telemetry in Round 3 Phase 3 (`Woody` at `step 2,532,821`, `Chk 192`, `1,169.2M` chars = `38.55%` of R3 / `32.6%` of Phase 3, read 2026-11-13 15:48 CET):**
  * **Phase 3 switched at `00:58:27 CET` (step `2,450,664`, `1,000.92M` chars):** `fasvakt_runda3.py` wrote `k: 1 -> 0` atomically, verified across **29 consecutive swap-free checks (`Chk 164–192`, `+168.3M` chars)**. Phase 4/6 remain unarmed by design.
  * Speed: **`~3,357–3,381 char/s` reading** (`11.63M` chars/hour over last 12 checks), `61–65 char/s` writing, `RAM hit rate = 1.00`, `VRAM ~4.8 GB`, GPU `99%`.
  * **New All-Time Held-Out Records at `Chk 191–192`:**
    - **`comp11 = 0.7594` at `Chk 192` (`1,169.2M`)** — breaking `0.7600` for the first time! Top-5 `comp11` checks of the entire round are all in Phase 3 (`0.7594`, `0.7625`, `0.7632`, `0.7634`, `0.7635`).
    - **All-time best `HO12 = 0.7965` at `Chk 191` (`1,163.1M`)**.
    - **6 fresh bulk lanes at simultaneous record lows (`Chk 183–192`):** `sv-chatt 0.870` (`Chk 192`), `en-wiki 0.903` (`Chk 192`), `en-stories 0.975` (`Chk 192`), `sv-web 1.016` (`Chk 192`), `sv-wiki 0.940` (`Chk 191`), `en-chatt 0.889` (`Chk 183`, `0.896` at `Chk 192`). Greedy `[raw]` 8-gram repetition fell from `38.8%` (first 8 checks of Phase 3) to `34.4%` (last 8 checks, `26%` at `Chk 192`).
  * **Pool Ecology in `k: 0` Phase 3 (`+82,157` steps):** **`552 / 552` unsupported adults**. Full Phase-3 interval **`N_eff(use) = 401.6`** (`395.4` in latest check), **`Top-31 = 17.68%`** (`19.37%` latest) — crossing `N_eff > 400` and `Top-31 < 19%`! All 5 generations sit near `1.0×` parity (`Gen 1 1.02×`, `Gen 2 1.09×`, `Gen 3 0.91×`, `Gen 5a 1.11×`, `Gen 5b 0.86×`), while Phase-2 replacement gates grew **`+36%` (`+0.0398 → +0.0542`, `19/24 >= 0.25×` even share)**. Only **`17` experts** sit `< 5%` of an even share across Phase 3 (`15` pre-R3, `2` R3-born: `uid 814, 832`).
  * **`H31` Self-Resolution & Sample Contamination Finding (`H33`):**
    1. `huset-r3` peaked at `14.1%` actual share, flipped to `α = -0.1872` (`32.9` epochs), and dropped its target to the **`2.08%` floor** (`6.2%` actual share and falling), while bulk lanes lead (`en-chatt 18.0%`, `sv-web 17.1%`, `sv-wiki 13.3%`, `en-reasoning 12.8%`). Unique corpus coverage is **`23.66%` (`717.7M`)** now and **`29.23%` (`886.7M`)** projected at `1,500M`.
    2. **Sample audit (`H33`):** In Phase 3 (`29` checks), `[raw] sv-wiki` answers `Stockholm` in **`59%` (`17/29`)** and self-generated math follow-ups score **`75.8%` (`sv`) / `81.4%` (`en`)**, while `en-chatt-r3` emits `"As an AI language model..."` in **`31%` (`9/29`)** of checks (`6,410` occurrences in `runda3_train/en-chatt-r3`; `2,274 / 16,316 = 13.94%` of docs in `runda4_work/staging/en-chatt-r4` vs `0.00%` in `en-reasoning-r4`/`sv-resonemang-r4` and `0.03%` in `sv-chatt-r4` — flagged for the R4 wash).
  * **Phase 3 window:** `1,169.2M → 1,500M` chars (`330.8M` left ≈ `28.4 h` pure reading at `11.63M/h`) → freeze **Saturday 2026-11-14 around `20:15 CET`**.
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
    2. **Empty-slice `NaN` bug caught & fixed in `--skip-train-halt-sync 1` (`H32`, 2026-11-13):** First run of `b_arm2` stopped growing at `482` experts (`1` child instead of `8`, `comp11 = 0.8929`) because when all `2,048` tokens halted on a deep pass (`B * T == 0`), `PooledMLP._route` evaluated `w_tok.mean()` on a 0-element tensor (`NaN`), turning `0.0 * NaN` scalar `loss` into `NaN` (`train nan`), which made `last_gap = NaN` and `_may_grow(NaN, 0.4) == False`. Fixed in `minagi/pool.py` (`if B * T == 0: return torch.zeros_like(x)`), verified finite under forced 24-pass early halt, archived the invalid run (`_archived_nanbug_b_arm2_*`), and relaunched clean `b_arm2` + `b_arm3` (`PID 12746` — live check at `step 1,963,835` / `4.80M` chars confirms **`0` `NaN`s**, **`483` experts (`+2` grown)**, and check-3 `comp11 = 0.9376` matching `s5_arm4` `0.9375`!).
    3. **Two architectural audit findings from the Labb deep dive (`H34`, 2026-11-13):** (a) `--grad-accum 2` in `train.py` halves optimizer updates (`1,501` vs `3,003` at `3k`, `9,000` vs `18,000` in `b_arm3`) and interacts with `PagedPool._rearrange` (if an expert slot loaded on micro-step 1 is evicted on micro-step 2 before `opt.step()`, its unstepped gradient is overwritten) — interpret `b_arm3` as half-step-count + slot-accum; (b) `Orphan` (`10/11` lanes, `mean max_cos = 0.547`) and `LP16/0.35` (`en-reasoning -0.0220`, `en-stories -0.0291`, `en-matte -0.0112`, `3/72` loops, `8/8` survivors) have **complementary domain and survival profiles**, while fixed `LP` needs a gating threshold (`practice_loss` gated when natural decay already satisfies `lam`) in Round 4 so `TP6` plateaus near `~0.65` instead of `0.22`.
  * `H30` Part 1 (hidden-state geometric convergence / CKA across lineages) complete; Part 2 awaits the `1,500M` Woody freeze.
