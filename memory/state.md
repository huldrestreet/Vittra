# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-17 10:25 CET*

## 1. Production Model (`Woody` — Round 3 **Phase 5 LIVE** (`600 / 600` Consolidation 2, `6 / ~19` `+1/-1` Swaps Done), `Husets Fork v1.5`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, routed SwiGLU experts `d_ff=2048` growing **`481 → 552` in Phases 1–2 → `542` (`Pre-Fas4 Prune 1A`) → `600` in Phases 4–5**, `resident=32` VRAM slots, `ram_capacity=640`, `top_k=8`).
- **Round 3 Corpus (`runda3_train` + `runda3_cl_val`):** **`3,033,271,019` characters across `103,605` shards in 12 balanced lanes** (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).
- **Round 3 6-Phase Schedule & Canonical Plot/Analysis Boundaries (`~500M` chars per phase, reading onward past `3,033M` in Phase 6 per owner decision):**
  1. **Phase 1 (`0 → 499.3M` chars, `Chk #1–#82`, `step 1,961,489 → 2,205,753`, `0–16.5%`, COMPLETE):** Pioneer Growth **`481 → 552` experts (`+71` pioneers)** using **`MV3` (`8` parents + `B1` + `orth = 0.85`)**.
  2. **Phase 2 (`505.5M → 1,000.9M` chars, `Chk #83–#164`, `step 2,208,756 → 2,450,664`, `16.5–33.0%`, COMPLETE):** Consolidation 1 at the `552` ceiling (`24` `+1/-1` swaps with `Arm 2 live` + `MV3`).
  3. **Phase 3 (`1,007.0M → 1,505.44M` chars, `Chk #165–#248`, `step 2,453,613 → 2,697,009`, `33.0–49.6%`, COMPLETE & SEALED):** Maturation Phase 1 (`growth.k: 0`), sealed into 3-way hash-verified `archive-runda3-fas3-2697009` (`2026-11-14 21:36 CET`), followed by surgical **`Pre-Fas4 Prune 1A` (`552 → 542`, `Δcomp11 = -0.0060` across `11/11` competence lanes)**.
  4. **Phase 4 (`1,505.44M → 2,001.65M` chars, `Chk #249–#331`, `step 2,697,009 → 2,939,300`, `49.6–65.99%`, COMPLETE):** Directed Growth 2 **`542 → 600` experts (`+58` `MV4` refiners: `u873..u930`, `4` parents + `B1` + `orth = 0.30`)** at `every_chars: 8,600,000`. Last Phase 4 checkpoint: **`Chk #331`** (`EH #482`, `step 2,937,409`, `1,997,776,896` chars = `1,997.78M`, `599` experts, `2026-11-16 18:40:53 CET` / `17:40:53 UTC`).
  5. **Phase 5 (`2,001.65M → 2,517.00M` chars, `Chk #332+`, `step 2,939,300+`, `65.99–82.98%`, LIVE NOW):** Consolidation 2 at the `600` ceiling (`~20` `+1/-1` `live` swaps every `3`rd interval = `25.8M` chars at `--ceiling-turn-mod 3`; `max_experts = 600` verified binding at `11.325 GB < 11.50 GB`):
     - **Exact Phase 5 Entry (`FAS5_START` — `600`th expert `u930` born):** **`step = 2,939,300`** | **`read_chars = 2,001,649,664` (`2,001.65M`)** | `EH #483` | **`2026-11-16 19:00:45 CET` (`18:00:45 UTC`)**. First Phase 5 `samples.txt` checkpoint: **`Chk #332`** (`EH #484`, `step 2,940,258`, `2,003.61M`, `2026-11-16 19:12:21 CET`).
     - **First Phase 5 `+1/-1` Swap (`FAS5_FIRST_SWAP`, `prune_decisions.jsonl` #25):** **`step = 2,947,698`** | **`read_chars = 2,018,848,768` (`2,018.85M`)** | interval `#702` | `EH #487` | **`2026-11-16 20:33:48 CET` (`19:33:48 UTC`)** — `Arm 2 live` (`5.6 s`, `k_cands = [873, 760, 874, 239, 889, 278, 120, 853]`) dropped dormant `u66`-valley child **`u873`** and birthed replacement **`u931`** (followed by `Chk #335` at `step 2,948,793` / `2,021.09M`, `20:46:43 CET`).
  6. **Phase 6 (`2,517.00M → 3,033M+` chars, `82.98–100%+`, AUTO-ARMED via `fasvakt_runda3.py --arm fas4,fas6` + `@reboot` + hourly cron):** Final Maturation (`growth.k: 0`).
- **Live Telemetry in Round 3 Phase 5 (`Woody` at `step 3,020,752`, `Chk 360–361`, `2,168.46M` chars = `71.49%` of R3 / `32.4%` of Phase 5, `600 / 600` experts, `6` swaps done, read 2026-11-17 10:15 CET, `H39`):**
  * **Processes healthy:** `train.py` (`PID 174533`, `2 d 11 h`) and `fasvakt_runda3.py --arm fas4,fas6` (`PID 174531`), `3,116 char/s` (`11.22M/h`), `Tctl 60.6 °C`, `GPU 52 °C edge / 70 °C junc` (`214 W`), `VRAM 6.63 GB`, `RAM hit = 1.00`, `rate x0.517` (`1.55e-4`, replay on `comp11 = x0.861`; projected `~x0.45–0.48` at `2,517M` and `~x0.36–0.42` at `3,033M`), `0` `NaN`. **ETA Phase 6 (`k: 0` at `2,517M`, `~13` swaps left): Wed 2026-11-18 ~17:15 CET; ETA `100%` (`3,033M`): Fri 2026-11-20 ~15:20 CET.** Unique corpus coverage: **`37.67%` now (`1,142.6M`) → `41.28%` at `2,517M` → `45.79%` at `3,033M`** (`en-reasoning 93.9%` vs `sv-web 20.6%` at `3,033M`).
  * **New All-Time Round 3 Record `comp11 = 0.7243` (`Chk 346` @ `2,086.0M`, `HO12 = 0.7628`) & `z = -7.65` Below `H27` Power Law:**
    - Seamless `Phase 4 → Phase 5` crossing (`Chk #331 → #332`, `Δlevel = +0.0000`). Across all `29` Phase 5 checks, mean **`comp11 = 0.7343 ± 0.0056`** beats the `H27` power-law forecast `0.7453` by **`-0.0110 nats` (`z = -7.65`**; last-10 mean `0.7364`, `z = -3.28`).
    - **9 of 11 competence lanes at all-time Round 3 records in Phases 4–5 (`6` newly sharpened in Phase 5 after `H38`):** **`en-reasoning 0.538`** (`0.5922 → 0.5527` = `-0.0395` in Phase 5 alone at `24.3%` share!), **`sv-chatt 0.783`** (`-0.0601` vs Phase 3), **`en-chatt 0.812`** (`-0.0497`), **`sv-wiki 0.918`** (`-0.0395`), **`en-edu 0.726`** (`-0.0263`), **`en-stories 0.942`** (`-0.0287`), alongside Phase 4 records `sv-web 0.996`, `sv-en-par 0.655`, `en-wiki 0.876`.
  * **Forensic Audit of Phase 5 Swaps `#1–#6` (`0 / 6` Active Drops, `6 / 6 = 100%` Newborn Replacements Active, and `u66` Spared by `protected_live`):**
    - `Arm 2 live` (`4.2–5.6 s`/swap) dropped `4` dormant `MV4` valley children (`u873: 0.00%`, `u874: 0.28%`, `u894: 0.28%` [relay `u924`], `u891: 0.22%` [relay `u815`]), `1` `MV3` (`u801: 0.93%`), and `1` `R1` veteran (`u182: 0.01%`) — **`0` drops `>= 1.0%` (`H38` Falsifier (a) clean)** — while `protected_live` actively **spared R1 founder `u66` (`0.06%` `recent`, Swap #3!)**, `u815` (Swap #2), and `u830` (Swap #4).
    - All **`6 / 6` (`100%`)** Phase 5 replacements (`u931..u936`, age `10.1k–73.1k`) are active `>= 0.50%` (`0.60% .. 2.32%`, median `1.34%`), several watched Phase 4 siblings woke up spontaneously (`u895 → 7.04%`, `u885 → 3.69%`, `u876 → 2.89%`), `N_eff(Δuse)` stands at **`423.7 / 600`** (`N_eff(recent) = 377.4`, `erank = 287.6`), and `[adapted]` 8-gram loops dropped to a Round 3 low of **`21.9%`**.
  * **361-Check Sample Biography & `H38` Corrections (`H39`):** Deduplicated self-generated follow-up math hit new all-time records **`95.8%` (`23/24`) in `en-matte`** and **`95.1%` (`58/61`) in `sv-matte`**, while 1-line cold prompts on `2.02%`-floor lanes dipped (`10.3%` / `13.8%` due to cold 32-slot VRAM paging before warm-up), and literal `"as an ai"` on unwashed `en-chatt-r3` climbed to **`69.0%`** in Phase 5 (`sv-chatt 0.0%`), overturning `H38`'s `30–50%` band hypothesis and confirming `H37b`.
  * **Archived earlier telemetry:** (`Chk 316`, `1,910.4M`, `589` exp, `H38`): `comp11 0.7337` (`Chk 314`), `z = -3.01`, `N_eff(Δuse) = 447.9`; (`Chk 284`, `1,728.1M`, `568` exp, `H37b`): `comp11 0.7356` (`Chk 278`), `z = -2.18`; (`Chk 230`, `1,401.3M`, Phase 3; sealed at `1,505.44M` / `step 2,697,009`): `comp11 0.7436` (`Chk 225`), `0.7587` last-10 mean at seal, `HO12 0.7766`, `N_eff(use) = 417.0 / 552`; (`Chk 192`, `1,169.2M`): `comp11 0.7594`; (`Chk 110`, `670.8M`): `comp11 0.7777`; (`Chk 46–61`, `378M`): `comp11 0.8048`, `50/50` `MV3` pioneers alive.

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
1. **Round 4 Dataset & Hygiene Build (`runda4_mellanstadiet_plan.md` — 19/19 LANES PACKED & **7/19 WASH-CERTIFIED** IN STAGING):**
   - All **19 of 19 symmetric Round 4 lanes** are packed GREEN, and **Wash Rounds 1–4 (`7 of 19` lanes: `sv-web-r4`, `sv-chatt-r4`, `sv-en-par-r4`, `en-chatt-r4`, `en-edu-r4`, `sv-matte-r4`, `en-matte-r4`)** are now Three-Eye certified (`Linnea JA + Saga JA`) and promoted to `staging/` (`sv-matte-r4` `4d4b51ec…` & `en-matte-r4` `4698f645…`, `>93.8%` word-problem text mass, `0` math/unit residuals, `67,205` native `ID 256/257` `<think>` blocks, `90`-block `cl_val`).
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
- **Audit (`H29`, 2026-11-11; Stage 5 confirmed 2026-11-12; Stage B COMPLETE & Stage C LIVE 2026-11-14, `H32–H35`):**
  * **Stage B (`run_r4_stageB_synergy.py`, `18k` lifecycle, `--lr-reset` `x1.000`, `3/3` COMPLETE):**
    1. `b_arm1_lp16_lam035_lr1` (`every=16, lam=0.35`): **`comp11 = 0.8788` (`-0.0044` vs `s5_arm2` `0.8832`)**, **`3/72` loops (`-86%`)**, **`8/8` (`100%`) adult survivors**, `TP6 = 0.222`.
    2. `b_arm2_synergy_orphan_lp16` (`Orphan + LP16/0.35 + skip_train_halt_sync`, post-`H32` empty-slice `NaN` fix): **`comp11 = 0.8772` (`-0.0060`)**, **`6/72` loops (`-73%`)**, `6/8` adult survivors, `TP6 = 0.233`, `intended_kept = 93.84%`.
    3. `b_arm3_synergy_plus_accum2` (`+ --grad-accum 2`): **New all-time Labb lifecycle record `comp11 = 0.8563` (`-0.0268 nats` vs `s5_arm2` control, `-0.0208` vs `b_arm2`, `after_30blk = 0.8851`)**, **`3/72` loops (`-86%`)**, `6/8` adult survivors (`16.39%` top pioneer), `TP6 = 0.133`.
  * **Stage C (`run_r4_stageC_upstream.py` on `repo_v19`, auditing upstream `E56–E64`, LIVE `PID 52964`):**
    1. `c_test1_sampler_bench` (`E62`, COMPLETE): `Sampler(temperature=0.5)` on `s5_arm4` (no `Loop Practice`) achieved **`0 / 72` opening loops & `0 / 9` sample loops** (`rep8 14.2%`, `Stockholm` intact).
    2. `c_arm0_v19_control` (`3k`, `x1.000`, COMPLETE): verified `repo_v19` clean (`comp11 = 0.9290` at `x1.000` vs `0.8674` at `x0.504` noise floor).
    3. `c_arm1_synergy_adaptive_lp16` (`18k` lifecycle with `--loop-practice-adaptive 1` self-brake & recurring-window guard, LIVE at `485` experts), followed by paired R4 19-lane `E63` `<|endoftext|>`-joining arms (`c_arm2_r4_unjoined` vs `c_arm3_r4_passage_joint`), and then **24-hour (`~150M`-char) finalist runs** on the frozen `1,500M` R3 baseline with fresh `Plasticity` state.
  * `H30` Part 1 (hidden-state geometric convergence / CKA across lineages) complete; Part 2 awaits the `1,500M` Woody freeze.

---

## 5. Live Snapshot (2026-11-17 `10:25 CET`) — `Woody` in R3 **Phase 5** (`2,168.5M` / `600` exp, `6` swaps done, `comp11 = 0.7243` record)

**`Woody` (Production host), Round 3 Phase 5 → 6:**
- `train.py` `PID 174533`, `fasvakt_runda3.py --arm fas4,fas6` `PID 174531`.
- **At `2,168.46M / 3,033.27M` chars (`71.49%`, `step 3,020,752`, `Chk 360–361`, `6 / ~19` Phase 5 swaps done):** new all-time record **`comp11 = 0.7243`** (`Chk 346`), Phase 5 mean `0.7343` (`z = -7.65` below `H27` power law!), `9 / 11` competence lanes at all-time records (`6` newly sharpened in Phase 5 incl. `en-reasoning 0.538`, `sv-chatt 0.783`, `en-chatt 0.812`, `sv-wiki 0.918`, `en-edu 0.726`), `0 / 6` active drops (`u66`, `u815`, `u830` spared by `protected_live`), `6 / 6` (`100%`) Phase 5 replacements (`u931..u936`) active, `[adapted]` loops at Round 3 low `21.9%`, self-generated follow-up math `95.8%` / `95.1%`. ETA Phase 6 (`k: 0` at `2,517M`): Wed `2026-11-18 ~17:15 CET`; ETA `3,033M`: Fri `2026-11-20 ~15:20 CET`.

**`Labb` (Benchmark & corpus host), `repo_v20` Round 4 finalist suite (`H36–H39`), Corpus Wash, Level Gate & R4 Lane Plan:**
- **Finalist suite (`run_r4_finalists_v20.py` `PID 36149`, `train.py` `PID 63084`):**
  * `f0a_r4_unjoined` (`0.7822`), `f0b_r4_passage_joint` (`0.7982`) & **`f1_ctrl_ctx4096` (`r4_c18_4k = 0.7615`, `r4_c18_8k = 1.1164`, `r3_ret_4k = 0.9025`, `loops = 21/72`, `rep8 = 38.9%`) COMPLETE** → `R-F0` locked `--passage-joint 0`.
  * **`f2_ctrl_ctx8192` COMPLETE (`2026-11-17 06:50 CET`, `step 2,751,015`, `ctx_end = 8,192`, `20/24` active R4 adults):** **`r4_c18_8k = 0.7712`** (`-0.3453 nats` better than `f1` at `8,192` and `-0.4728` below zero-shot `1.2439`!), `r4_c18_4k = 0.7640` (`+0.0025` vs `f1`, inside noise), **`r3_ret_4k = 0.9016` (`-0.0009` better than `f1` — zero extra forgetting!)**, `e63_in_doc = 0.8762` (`-0.0086` vs `f1`), **`loops = 16/72` (`-24%` vs `f1`) & `samples_rep8 = 26.2%` (`-12.7 pp` vs `f1` purely from `8,192` context!)**, `TP6 = 0.923`. *(Full Carbon deep dive of `F2` scheduled next.)*
  * **`f3_synergy_ctx8192` LIVE (`PID 63084`, started `06:53 CET`, now at `+20.07M / 110.59M` = `18.1%`, `ctx = 4,752`, `558` experts, `0` `NaN`, ETA `2026-11-18 ~09:00 CET`)** ahead of `f4` (`Titans-MAG`) → `f5` (`Loop-LoRA`), followed by post-`F5` **Channel 2 (`vakt_f5_kanal2.py` armed in cron `*/10`)** and **`Wave P` (`P1–P3` Phase 4–5 parent-selection benchmark, `H37c`)**.
- **Round 4 Corpus, Naming Symmetry & Level Gate (`staging/`, `r4_frozen19` untouched since `2026-11-14 14:52`):** All **19 of 19 lanes verified GREEN** (`verifiera_lane_r4.py --grind`): `sv-resonemang-r4` renamed to **`sv-reasoning-r4`** for `sv ↔ en` domain symmetry; `en-no-r4/cl_val` dangling `<|thinking|>` (`158 → 0`) cleaned & `INDEX` synced by Linnea + `+39` R3 ecology prose docs (`1864–1972`) migrated into `en-no-r4` (`21,920` docs); `pool.jsonl` moved out of `{sv,en}-kod-r4` (Trap B protection); `sv-web-r4` repacked clean (`206,329` docs, `26,464` shards, `min 8,532 B`); 10 source pilots audited (`R4-pafyllnad-pilotrapport-2026-11-16.md`, `svwiki` `<= LIX 48` measured at `3.7%` = `~46M`); level gate `niva_lint.py` run across all 19 lanes (`2 OK / 9 WARN / 8 FAIL`) and full lane-by-lane curriculum & balance plan locked in `R4-laneplan-2026-11-16.md`.
