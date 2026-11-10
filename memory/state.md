# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-10*

## 1. Production Model (`Woody` — Round 3 Phase 1 LIVE under `PID 233750`, `Husets Fork v1.5`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, routed SwiGLU experts `d_ff=2048` growing **`481 → 552` in Phases 1–2 → `600` in Phases 4–5**, `resident=32` VRAM slots, `ram_capacity=640`, `top_k=8`).
- **Round 3 Corpus (`runda3_train` + `runda3_cl_val`):** **`3,033,271,019` characters across `103,605` shards in 12 balanced lanes** (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).
- **Round 3 6-Phase Schedule (`~500M` chars per phase, `~10.5` days total at `~3,445 char/s`):**
  1. **Phase 1 (`0 → 500M` chars, `0–16.5%`, LIVE NOW):** Pioneer Growth **`481 → 552` experts (`+71` pioneers)** at `every_chars: 7,000,000`, `max_experts: 552` using **`MV3` (`8` parents / `256` units + `B1` energy rescaling + `C1` `orth = 0.85`)**.
  2. **Phase 2 (`500M → 1,000M` chars, `16.5–33.0%`):** Consolidation 1 at the `552` ceiling (`~24` `+1/-1` swaps with `Arm 2 live` + `MV3`).
  3. **Phase 3 (`1,000M → 1,517M` chars, `33.0–50.0%`):** Maturation Phase 1 (`growth.k: 0` over `517M` chars `> 325M` survival so all `552` experts graduate to 100% adulthood before Phase 4; `Phase 3b` analysis at `50%`).
  4. **Phase 4 (`1,517M → 2,017M` chars, `50.0–66.5%`):** Directed Growth 2 **`552 → 600` experts (`+48` specialists)** at `every_chars: 10,400,000`, `max_experts: 600` using **`MV4` (`4` parents / `512` units + `B1` energy rescaling + `C2` `orth = 0.30`)**.
  5. **Phase 5 (`2,017M → 2,517M` chars, `66.5–83.0%`):** Consolidation 2 at the `600` ceiling (`~16` `+1/-1` swaps with `Arm 2 live` + `MV4`).
  6. **Phase 6 (`2,517M → 3,033M` chars, `83.0–100.0%`):** Final Maturation (`growth.k: 0` over `516M` chars so all `600 / 600` experts are 100% mature adults at Round 3 exit).
- **Live Telemetry in Phase 1 of Round 3 (`Woody`, `PID 233750` at `step 2,146,504+`, `378.0M` chars = `75.6%` of Phase 1 / `12.46%` of R3):**
  * Speed: **`3,430–3,454 char/s` reading**, **`60.5–63.5 char/s` writing**, `RAM hit rate = 0.99–1.00`, `VRAM = 4,796 MB`.
  * Pool & 5-Generation Ecology (`Chk 61`, `534 → 536 / 552` experts): **`+55` `MV3` pioneers born; `50 / 50` (`100%`) graduated pioneers survive as active adults!** All 5 historical generations carry balanced load (`Gen 1` R1 `26.5%`, `Gen 2` early R2 `15.7%`, `Gen 3` Muon regrowth `36.1%`, `Gen 4` R2 consolidation stars `8.5%` = `2.38×` parity, `Gen 5` R3 `MV3` pioneers `13.3%` = `1.34×` parity), with **Shannon effective pool breadth `N_eff = exp(H) = 264.5` active experts** (`Top-31` carry only `21.6%` vs `54%` oligarchy in upstream).
  * `512D` Router Geometry: `MV3` pioneers land in an unoccupied PCA frontier sector (`mean nearest-neighbor cos = 0.213`, `0` clones `> 0.70`) at full adult L2 norm (`0.582` vs `0.570`) while their output `gate` matures smoothly with age (`0.019 → 0.040+`).
  * Held-Out Loss (`Chk 46–61`): **`comp11 = 0.8048 nats` (`Chk 46` all-time record!)** and **`0.8272 nats` (`Chk 61`)**, **`HO12 = 0.8287 nats` (`Chk 46` all-time record)**, **`en-reasoning-r3 = 0.737 nats`**, **`sv-en-par-r3 = 0.691 nats`**, **`en-edu-r3 = 0.839 nats`** (beating Round 2 exit despite halved English share!), narrowing the `en-wiki` vs `sv-wiki` gap to just `0.020 nats`.
  * Phase 1 reaches the `552`-expert ceiling (`~500M` chars) tonight and transitions automatically into **Phase 2 (`24` live-ablation `+1/-1` swaps at `552` experts under `--prune-policy live --ceiling-turn-mod 3`)**.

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

## 4. Next Up: Building Round 4 ("Mellanstadiet / Grade 4–6", 19 Symmetric Lanes, `~4.55B` Chars) & `Fork v1.6` Code Benchmark (`H23`)

While `Woody` trains Round 3 over the next ~9 days, we are running two parallel Round 4 streams on `Labb`:
1. **Round 4 Dataset & Hygiene Build (`runda4_mellanstadiet_plan.md` — 19/19 LANES PACKED & GREEN IN STAGING):**
   - All **19 of 19 symmetric Round 4 lanes (`87,549` shards = `2,454.95 MB` train + `561` shards = `15.65 MB` / `3,821.7` blocks `cl_val`)** are now packed and verified GREEN (`verifiera_lane_r4.py --grind`, `0` missing index entries, `0` train/val overlap, cross-lane deduped and spam/ad/cookie-scrubbed).
2. **`H23–H25` — Multi-Wave Single-Variable Architectural Benchmark Suite on `Labb` GPU (`benchmarks/r4_code_bench/`):**
   - **Stage 1 (`k: 0`, `3,000` steps/arm, COMPLETE):**
     * `s1_arm0_baseline_v15`: `comp11 = 0.8636`, `K3 = 0.6083`, `29 / 72` hard loops (`13/36` sv, `16/36` en).
     * `s1_arm1_loop_practice_8` (`every=8, lam=0.50`): `comp11 = 0.8746`, **`3 / 72` loops (`-90%`)**, reversed self-reinforcement slope `0.671 → 0.597`.
     * `s1_arm2_loop_practice_12` (`every=12, lam=0.50`): **`comp11 = 0.8655`, beats baseline on Cohort 3 New R3 Lanes (`0.6024` vs `0.6083`)**, cuts hard loops by **`-76%` (`29/72 → 7/72`, Swedish `-85%` `13→2`)**, and preserves `99.5%` / `99.0%` legitimate variable copying in math!
   - **Stage 2 (`18,000` steps 3-Phase Lifecycle, COMPLETE):**
     * `s2_arm0_lifecycle_v15` (`lp=0`): **`comp11 = 0.8279`**, **`7 / 8` (`87.5%`) adult survivors** (`4/4` Phase 2 replacements survived), `23 / 72` loops.
     * `s2_arm1_lifecycle_v16` (`every=12, lam=0.50`): **`8 / 8` (`100%`) adult survivors (`min_rec = 1.60%`, `gate = +0.0313`)** and **`2 / 72` loops (`-91.3%`)**, while `comp11 = 0.8853` proved that `lambda=0.50`'s raw `~55` gradient norm accumulates over `18,000` steps (invisible at `3,000` steps `+0.0019`!).
   - **Stage 3 (`repo_v17`, LIVE NOW under `PID 9113` — started automatically at `19:17:18`): 7 Isolated Tests** — Fixed `FolderEvaluator(ctx_now)` bug (`train.py:929`) + repacked `128 KB` shards (`s3_arm1_ctx8192_128k`), gentler `Loop Practice` lambdas (`0.25`, `0.35`), `MoEUT` cross-depth balance (`s3_arm4`), `Trunk Anchor` L2 regularization (`s3_arm5`), and `DynMoE` orphan-guided birth (`s3_arm6`).
   - **Stage 4 (`repo_v18`, Auto-Chained): 7 Zero-Initialized Research Library Arms (`max_logit_diff = 0.00000000` at step 0)** — True Per-Step Recurrence Clock `[24, 512]` (`s4_arm1`), `OpenFable` Per-Loop `LoRA(r=8)` (`s4_arm2`), `DynMoE` Nucleus Routing `0.90` (`s4_arm3`), Value/Prelude Input Anchor (`s4_arm4`), `MoEUT` Sigmoid Attention Output Gate `sel_o` (`s4_arm5`), Streaming `grad_accum=2` + train halt-sync elimination (`s4_arm6`), and **`Titans-MAG` Episodic Fast-Weight Memory with `newtonschulz5` surprise across `4k` window boundaries (`s4_arm7`, `benchmarks/r4_code_bench/titans.py`)**.
