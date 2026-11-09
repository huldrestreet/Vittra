# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-09*

## 1. Production Model (`Woody` — Round 3 Phase 1 LIVE under `PID 230402`, `Husets Fork v1.5`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, routed SwiGLU experts `d_ff=2048` growing **`481 → 552` in Phases 1–2 → `600` in Phases 4–5**, `resident=32` VRAM slots, `ram_capacity=640`, `top_k=8`).
- **Round 3 Corpus (`runda3_train` + `runda3_cl_val`):** **`3,033,271,019` characters across `103,605` shards in 12 balanced lanes** (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).
- **Round 3 6-Phase Schedule (`~500M` chars per phase, `~10.5` days total at `~3,445 char/s`):**
  1. **Phase 1 (`0 → 500M` chars, `0–16.5%`, LIVE NOW):** Pioneer Growth **`481 → 552` experts (`+71` pioneers)** at `every_chars: 7,000,000`, `max_experts: 552` using **`MV3` (`8` parents / `256` units + `B1` energy rescaling + `C1` `orth = 0.85`)**.
  2. **Phase 2 (`500M → 1,000M` chars, `16.5–33.0%`):** Consolidation 1 at the `552` ceiling (`~24` `+1/-1` swaps with `Arm 2 live` + `MV3`).
  3. **Phase 3 (`1,000M → 1,517M` chars, `33.0–50.0%`):** Maturation Phase 1 (`growth.k: 0` over `517M` chars `> 325M` survival so all `552` experts graduate to 100% adulthood before Phase 4; `Phase 3b` analysis at `50%`).
  4. **Phase 4 (`1,517M → 2,017M` chars, `50.0–66.5%`):** Directed Growth 2 **`552 → 600` experts (`+48` specialists)** at `every_chars: 10,400,000`, `max_experts: 600` using **`MV4` (`4` parents / `512` units + `B1` energy rescaling + `C2` `orth = 0.30`)**.
  5. **Phase 5 (`2,017M → 2,517M` chars, `66.5–83.0%`):** Consolidation 2 at the `600` ceiling (`~16` `+1/-1` swaps with `Arm 2 live` + `MV4`).
  6. **Phase 6 (`2,517M → 3,033M` chars, `83.0–100.0%`):** Final Maturation (`growth.k: 0` over `516M` chars so all `600 / 600` experts are 100% mature adults at Round 3 exit).
- **Live Telemetry in Phase 1 of Round 3 (`Woody`, `PID 233750` at `step 2,026,874`, `133.0M` chars = `26.6%` of Phase 1 / `4.38%` of R3):**
  * Speed: **`3,440–3,454 char/s` reading**, **`60.5–63.5 char/s` writing**, `RAM hit rate = 0.99–1.00`, `VRAM = 4,796 MB`.
  * Pool: **`481 → 501 / 552` experts** (`+20` `MV3` pioneers born; `18` graduated to adulthood carrying `98.29%` combined `recent`, `5.46%` mean; spared specialist `uid 418` climbed from `0.37%` in R2 to **`29.39%` recent**, rank #14 in the pool!).
  * Held-Out Loss (`Chk 22`, `129.8M` chars): **`comp11 = 0.8409 nats` (new all-time record, down from `1.0546` at start!)**, total `HO12 = 0.8653` best (`Chk 15`), with **`sv-matte-r3 = 0.279 nats`** (`43+28,5=71,5`), **`en-matte-r3 = 0.250 nats`** (`x+38=95->57`), **`sv-en-par-r3 = 0.748 nats`**, **`sv-chatt-r3 = 0.945 nats`**, and **`en-reasoning-r3 = 0.921 nats`** (`-0.463 nats` improvement!).
  * Phase 1 reaches the `552`-expert ceiling (`~491M` chars) and transitions automatically into **Phase 2 (`24` live-ablation `+1/-1` swaps at `552` experts under `--prune-policy live --ceiling-turn-mod 3`)** in `~31 hours`.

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
1. **Round 4 Dataset & Hygiene Build (`runda4_mellanstadiet_plan.md`):**
   - Pruned `-25.00%` of the simplest documents from the 9 R3 base lanes (`2,992.3M → 2,244.2M` bytes retained = `391,361` whole documents, `sha256: 73973f75...`) and built the new Grade 4–6 subject lanes (`sv-matte-r4` `30.3M`, `en-matte-r4` `46.1M`, `sv-so-r4` `7.95 MB`, `en-so-r4` `30.43 MB`, `sv-no-r4` `31.15 MB`, `en-no-r4` `22.76 MB`, `sv-en-par-r4` `9.03 MB`, `sv-resonemang-r4`, `en-stories-r4` `129 MB`, `sv-kod-r4` `24 MB`, `en-kod-r4` `26 MB`, `huset-r4`).
   - Enforcing global cross-lane & intra-lane deduplication (`SHA256` + 200-char sliding windows), spam/ad/cookie scrubbing, measured Lgr22/NCSS/NGSS curriculum matrices, and multi-source diversity (`>= 3–5` independent sources per lane).
2. **`H23` — Two-Stage `Husets Fork v1.6` Code Benchmark on `Labb` GPU (`RTX 3060 12GB`):**
   - Measured Step-0 self-reinforcement (`feeding` in `loop_meter.py` on the 481 R3 start weights): repeating a real sentence 6 times raises character probability monotonically **`0.625 → 0.727 → 0.836 → 0.894 → 0.920 → 0.933`** (`WR: 70.8% → 97.7%`).
   - Testing Swedish/UTF-8-adapted **Loop Practice** (`minagi/practice.py`, `every ∈ {8, 12}`), **`context: 4096 → 8192`**, and **`_maturation_locked`** in two stages against the `Fork v1.5` baseline: **Stage 1 (`k: 0`, `3,000` steps/arm)** → **Stage 2 (`18,000` steps/arm 3-Phase Lifecycle: `6,000` Grow `481→485` + `6,000` Phase-2 Live Swap at `485` + `6,000` Maturation `k: 0`)**.
