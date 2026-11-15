# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-15 19:05 CET*

## 1. Production Model (`Woody` — Round 3 **Phase 4 LIVE** (`MV4` Directed Refinement `542 → 600`), `Husets Fork v1.5`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, routed SwiGLU experts `d_ff=2048` growing **`481 → 552` in Phases 1–2 → `542` (`Pre-Fas4 Prune 1A`) → `600` in Phases 4–5**, `resident=32` VRAM slots, `ram_capacity=640`, `top_k=8`).
- **Round 3 Corpus (`runda3_train` + `runda3_cl_val`):** **`3,033,271,019` characters across `103,605` shards in 12 balanced lanes** (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).
- **Round 3 6-Phase Schedule (`~500M` chars per phase, reading onward past `3,033M` in Phase 6 per owner decision):**
  1. **Phase 1 (`0 → 500M` chars, `0–16.5%`, COMPLETE):** Pioneer Growth **`481 → 552` experts (`+71` pioneers)** using **`MV3` (`8` parents + `B1` + `orth = 0.85`)**.
  2. **Phase 2 (`500M → 1,000M` chars, `16.5–33.0%`, COMPLETE):** Consolidation 1 at the `552` ceiling (`24` `+1/-1` swaps with `Arm 2 live` + `MV3`).
  3. **Phase 3 (`1,000M → 1,505.4M` chars, `33.0–49.6%`, COMPLETE & SEALED):** Maturation Phase 1 (`growth.k: 0`), sealed into 3-way hash-verified `archive-runda3-fas3-2697009`, followed by surgical **`Pre-Fas4 Prune 1A` (`552 → 542`, `Δcomp11 = -0.0060` across `11/11` competence lanes)**.
  4. **Phase 4 (`1,505.4M → 2,004.2M` chars, `49.6–66.1%`, LIVE NOW):** Directed Growth 2 **`542 → 600` experts (`+58` `MV4` refiners, `4` parents + `B1` + `orth = 0.30`)** at `every_chars: 8,600,000`.
  5. **Phase 5 (`2,004.2M → 2,517.0M` chars, `66.1–83.0%`, AUTO-ARMED):** Consolidation 2 at the `600` ceiling (`~20` `+1/-1` `live` swaps at `--ceiling-turn-mod 3`).
  6. **Phase 6 (`2,517.0M → 3,033M+` chars, `83.0–100%+`, AUTO-ARMED via `fasvakt_runda3.py --arm fas4,fas6`):** Final Maturation (`growth.k: 0`).
- **Live Telemetry in Round 3 Phase 4 (`Woody` at `step 2,805,749`, `Chk 284+`, `1,728.14M` chars = `56.97%` of R3 / `44.6%` of Phase 4, `568 / 600` experts, read 2026-11-15 19:02 CET, `H37b`):**
  * **Processes healthy:** `train.py` (`PID 174533`) and `fasvakt_runda3.py --arm fas4,fas6` (`PID 174531`), `~3,196 char/s` (`11.51M/h`), `Tctl 60.4 °C`, `VRAM ~4.6 GB`, `RAM hit = 0.99`, `rate x0.651` (`1.95e-4`), `0` `NaN`. **ETA `600` experts (Phase 5): Mon 2026-11-16 ~18:40 CET; ETA Phase 6 (`k: 0`): Wed 2026-11-18 ~15:15 CET.**
  * **Statistical Breakthrough Below the `H27` Power Law (`z = -2.18`, `Δlevel = +0.0004`):**
    - **New all-time Round 3 record: `comp11 = 0.7356` (`Chk 278`, `1,704.2M`)** and **`HO12 = 0.7696`**! Last-10-check mean **`0.7469`** beats the `H27` power-law forecast `0.7525` by **`-0.0056 nats`**.
    - **Broad Swedish surge & 5 new all-time per-lane records in Phase 4:** `sv-wiki 0.9807 → 0.9466` (`-0.0341`, record **`0.934`**), `sv-chatt 0.8666 → 0.8330` (`-0.0336`, record **`0.819`**), `sv-web 1.0388 → 1.0154` (`-0.0234`, record **`1.004`**), `huset-r3 1.4112 → 1.2361` (`-0.1751`), `en-wiki` record **`0.876`**, and `en-stories` record **`0.967`**.
  * **Two-Speed Geometry & the `u66` `seed_from` Discovery (`H37b`):** `N_eff(recent) = 356.5`. `MV3` pioneers (`90` experts, `91.1%` active) sit in wide niches (`median max_cos = 0.620`), while `MV4` refiners (`25+` born, `15/23 = 65.2%` adults active) sit tightly beside parents (`median max_cos = 0.704`). Tracing why `8/23` `MV4` children stayed `< 0.5%` uncovered `pool.py:983` (`seed_from = int(pool.use.argmax())`) + `paged.py:1211` (`pick[0] = seed_from`), which forced dormant R1 veteran `u66` (`use = 6.58B`, `recent = 0.26%`) into `100%` of births; children anchored near *active* R3 specialists thrive (`u881: 5.86%`, `u893: 4.96%`, `u879: 4.57%`, `u887: 4.43%`, `u896: 11.12%`), while the ~8 dormant-valley children will swap out naturally in Phase 5 (`Wave P` parent-selection benchmark queued on `Labb` after `F5`).
  * **284-Check Sample Biography:** Cold first-answer `en-matte` (`57`) climbed monotonically **`37.8% (Fas 1) → 52.4% (Fas 2) → 56.0% (Fas 3) → 72.2% (Fas 4)`** (`sv-matte` **`41.7%`**); meanwhile unwashed R3 `en-chatt` drifted `"As an AI..."` from `20.7% → 50.0%` (validating the Round 4 `H33` scrub).
  * **Archived Phase 3 telemetry (`Chk 230`, `1,401.3M`, 2026-11-14; sealed at `1,505.44M` / `step 2,697,009`):** `comp11 0.7436` (`Chk 225`), `0.7587` last-10 mean at seal, `HO12 0.7766`, peak interval `N_eff(use) = 417.0 / 552`, `Top-31 = 17.64%`; (`Chk 192`, `1,169.2M`): `comp11 0.7594`; (`Chk 110`, `670.8M`): `comp11 0.7777`; (`Chk 46–61`, `378M`): `comp11 0.8048`, `50/50` `MV3` pioneers alive.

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

## 5. Live Snapshot (2026-11-15 `19:02 CET`) — `Woody` in R3 Phase 4 (`1,728.1M`) & `Labb` on `F1` (`66.7%`) + Wash Round 8b

**`Woody` (Production host), Round 3 Phase 4 → 5 → 6:**
- `train.py` `PID 174533`, `fasvakt_runda3.py --arm fas4,fas6` `PID 174531`.
- At **`1,728.14M / 3,033.27M` chars (`56.97%`, `step 2,805,749`, `568 / 600` experts)**: all-time record **`comp11 = 0.7356`** (`Chk 278`), last-10 mean `0.7469` (`-0.0056` below `H27` power law, `z = -2.18`), `en-matte` cold accuracy **`72.2%`**.

**`Labb` (Benchmark & corpus host), `repo_v20` Round 4 finalist suite (`H36–H37`) & Corpus Wash Rounds 1–8b:**
- **Finalist suite (`run_r4_finalists_v20.py` `PID 1976`, `train.py` `PID 1984`, inter-arm watcher `vakt_f1_lucka.py` `PID 2303`):**
  * `f0a_r4_unjoined` (`0.7822`) & `f0b_r4_passage_joint` (`0.7982`) **COMPLETE** → `R-F0` locked `--passage-joint 0`.
  * **`f1_ctrl_ctx4096` LIVE at `step 2,733,000` (`+35,991 / 54,000` steps = `66.7%`, `+73.71M / 110.59M` R4 chars, `564` experts, `CPU 44–46 °C / GPU 66–68 °C`, `0` `NaN`)** — entering Part 3 (`k: 0` maturation) now and finishing around **Mon 2026-11-16 ~01:15 CET**, where `vakt_f1_lucka.py` will run Channel 2 (`OpenThoughts-114k` GPU translation) before `f2_ctrl_ctx8192` → `f3` → `f4` (`Titans-MAG`) → `f5` (`Loop-LoRA`), followed by **`Wave P` (`P1–P3` Phase 4–5 parent-selection benchmark, `H37c`)**.
  * `F1` highlights (`H37a`): `R4_comp18` down `0.9583 → 0.7650` best; `17 / 19` (`89.5%`) adult R4 pioneers active; `N_eff(recent) = 364.5`; `sv-kod` `[raw]` loops `42.4% → 4.4%` (`31/31` valid Python); `sv-chatt` RLHF mask `0.0%` (`en-chatt` `19.4%` vs `50.0%` on unwashed R3).
- **Round 4 Corpus Hygiene (`staging/`):** Wash Rounds 1–7b **COMPLETE across all 19 lanes** (`sv-resonemang-r4` topped up to `5,712` docs via Channel 1 Dolci); Wash Round 8b global MinHash deduplication **COMPLETE across all 11 indexed lanes** (`5,526` off-home duplicates removed incl. Saga's `2` docs in `en-stories-r4` → `7,923` docs; `4` large lanes `en-chatt`, `en-edu`, `sv-chatt`, `sv-web` repacked with `0` sub-8KB shards and reconstructed `INDEX.jsonl`, streaming dedupe + re-verification queued before final `r4_frozen19` rebuild).
