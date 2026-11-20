# Current Model & Project State (`state.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Authoritative live status of our production run on `Woody` (Round 3 Phase 6 Maturation past `100%`, `600 / 600` adult experts), our sealed Round 2 archive (`PG19 frozen = 1.9189 BPB`), our frozen 19-lane Round 4 corpus (`sha256: 904d3555…`), the completed 36-arm Round 4 benchmark suite (`F0a–F5`), and the live `Wave P` (`repo_v21`) parent-selection suite on `Labb`.

---

## 1. Production Model (`Woody` — Round 3 **100.28% Passed** in Phase 6 Maturation, `Husets Fork v1.5`)

- **Host & Hardware:** `Woody` (`AMD Ryzen 9 9900X` + `64 GB DDR5` + `AMD Radeon RX 9070 16 GB`, ROCm 7.2).
- **Architecture:** Byte-level (`vocab_size = 265`) Recurrent PonderNet + 3-tier Paged Mixture-of-Experts (`d_model = 512`, `n_head = 8`, `2` dense Prelude blocks `d_ff = 1,408`, `1` weight-shared Recurrent Block up to `24` passes with Poisson `mean = 12.8`, routed SwiGLU experts `d_ff = 2,048`, `resident = 32` VRAM slots, `ram_capacity = 640`, `top_k = 8`).
- **Round 3 Corpus:** `3,033,271,019` UTF-8 bytes (`2,945,046,203` decoded characters) across `103,605` training shards and `7,292` whole `4,096`-token held-out blocks in `12` lanes (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).

### 1.1 Canonical 6-Phase Round 3 Schedule & Completed Boundaries
1. **Step 0 (`Pre-R3 Prune`, `SET_A`):** `496 → 481` experts (`-0.00110 nats` step-0 gain; spared late-blooming stars `uid 167, 592, 632`).
2. **Phase 1 (`0 → 499.3M` bytes, `Chk #1–#82`, `step 1,961,489 → 2,205,753`, COMPLETE):** Pioneer Growth **`481 → 552` (`+71` `MV3` pioneers: `8` parents + `B1` + `orth = 0.85`)**.
3. **Phase 2 (`505.5M → 1,000.9M` bytes, `Chk #83–#164`, `step 2,208,756 → 2,450,664`, COMPLETE):** Consolidation 1 at the `552` ceiling (`24` `+1/-1` `Arm 2 live` swaps).
4. **Phase 3 (`1,007.0M → 1,505.44M` bytes, `Chk #165–#248`, `step 2,453,613 → 2,697,009`, SEALED):** Maturation 1 (`growth.k: 0`), sealed into 3-way hash-verified `archive-runda3-fas3-2697009` (`comp11 = 0.7587` last-10 mean), followed by surgical **`Pre-Fas4 Prune 1A` (`552 → 542`, `Δcomp11 = -0.0060` across `11 / 11` competence lanes)**.
5. **Phase 4 (`1,505.44M → 2,001.65M` bytes, `Chk #249–#331`, `step 2,697,009 → 2,939,300`, COMPLETE):** Directed Refinement **`542 → 600` (`+58` `MV4` refiners `u873..u930`: `4` parents + `B1` + `orth = 0.30`)**.
6. **Phase 5 (`2,001.65M → 2,519.50M` bytes, `Chk #332–#419`, `step 2,939,300 → 3,192,159`, COMPLETE):** Consolidation 2 at the `600` ceiling (`20` `+1/-1` `Arm 2 live` swaps `u931..u950`; `19 / 20` evicted experts `< 1.0%` traffic across 4 `pick[0]` eras `u66 → u75 → u81 → u8`).
7. **Phase 6 (`2,519.50M → 3,041.70M+` bytes, `Chk #420–#507+`, `step 3,192,159 → 3,447,138+`, LIVE NOW):** Final Maturation (`growth.k: 0`, `600 / 600` unsupported adult experts). Continues reading untouched through Saturday/Sunday per owner decision (`2026-11-20`) while `Wave P` finishes on `Labb`.

### 1.2 Live Telemetry at `100.28%` (`Chk #507`, `3,041.70M` Bytes = `103.28%` of `2,945.05M` UTF-8 Chars, `H43`)
- **All-Time Round 3 Competence Record:** **`comp11 = 0.7133 nats`** (`Chk #499` @ `2,993.8M`, `HO12 = 0.7678`). Full Phase 6 (`88` swap-free checks) averages **`0.7261 ± 0.0067`** (**`z = -11.33`** below the `H27` power-law forecast `0.7355`), with `100%`-crossing last-10 mean **`0.7236 ± 0.0057`** (`Chk 506 = 0.7203`, `Chk 507 = 0.7194`). Fixed Phase-3-share held-out dropped from `0.7739` at Phase 3 exit to **`0.7337` (`-0.0402 nats`)**.
- **Active Lane Records (`5` Competence Lanes Still Falling with `|t| >= 2.6`):** **`en-reasoning 0.507`** (`Chk 506`, `t = -4.26`), **`en-chatt 0.783`** (`Chk 483`, `-0.0943` vs Phase 3, `t = -7.66`), **`sv-chatt 0.760`** (`Chk 482`, `-0.0942` vs Phase 3, `t = -4.59`), **`en-edu 0.703`** (`Chk 493`, `-0.0559` vs Phase 3, `t = -5.85`), and `sv-en-par` (`0.655` record, `t = -2.64`).
- **All-Time Pool Ecology Record:** **`N_eff(Δuse) = 463.0 / 600` (`77.2%` of the pool!)** at `2,981.8M` (`446.9 / 600` at `Chk 507`), `542 / 600` (`90.3%`) active `>= 0.50%`, `zero-recent = 0`, and **all `20 / 20` Phase 5 replacements confirmed awake in Phase 6** (led by youngest expert **`u950` at `20.88%` `recent`** and `u946` at `19.37%`).
- **Runtime Health & Coverage (`H28a`):** `3,190 char/s` steady reading (`11.48M/h`), `VRAM 6.46 GiB`, `RAM hit = 1.00`, `Plasticity = x0.383` (`lr = 1.15e-4`), `[raw]` 8-gram loops at Round 3 record low **`28.8%`** (`[adapted]` `21.6%`, `sv-matte` follow-ups `92.5%`), unique corpus coverage **`46.69%`** (`1,416.1M` seen once).

---

## 2. Sealed Round 2 Archive & `Mellantest-R2` (`step 1,961,489`, `496` Adult Experts, Write-Protected)

- **Sealed Position:** `step 1,961,489` | `4,017,131,520` Round 2 characters (`116.73%`) | `4.721B` cumulative characters across Rounds 1 & 2.
- **Held-Out Records:** **`0.6935 nats`** total (`22` blocks `< 0.7000`); **`0.8642 nats`** across the 4 unmemorized prose/wiki domains (`sv-wiki 0.768`, `sv-grund-wiki 0.834`, `eng-edu 0.844`, `sv-grund-web 0.990`).
- **Inter-Round Benchmark ([`benchmarks/mellantest/mellantest-R2.json`](../benchmarks/mellantest/mellantest-R2.json), `H22`):**
  - **`PG19, frozen` (`100` books, `41.29M` bytes, `context 4096`):** **`1.9189 bits/byte`** (`1.3301 nats`) — **`-0.0761 BPB` (`-3.8%`) better than upstream `volotat/mini-AGI`'s published `1.9950 bits/byte`**.
  - **`enwik9, frozen` (`2,000 × 2,048` bytes):** **`2.0714 ± 0.0085 bits/byte`**.
  - **12 Frozen Round 3 Lanes (`comp11` at R2 exit):** **`1.0546 nats` (`1.5214 BPB`)**.

---

## 3. Frozen Round 4 Corpus (`19` Symmetric Lanes, `64 KB` Shards — Sealed `2026-11-20`)

- **Archive Digest:** `sha256: 904d3555…` (`1,077,890,645` bytes compressed, mirrored identically across `Woody`, `Labb`, and the NAS Vault; full breakdown in [`round4_curriculum_and_corpus.md`](round4_curriculum_and_corpus.md)).
- **Totals:** `19` symmetric Swedish & English Grade 4–6 lanes · **`1,327,414` documents** (`1,317,426` train + `9,988` held-out) · **`3,053,852,245` UTF-8 characters** (`3,035.35M` train = `+3.1%` vs R3, **`34.9%` net-new provenance**; `18.50M` `cl_val`) · **`58,832` `64 KB` shards** (`58,464` train + `368` val, `min >= 9,716 B`).
- **Independent Verification:** **`19 / 19 GREEN`** (`0` deviations, `0` train/val leaks, `0` arithmetic solver defects, and fail-closed `--självtest` proven on `chmod`-unlocked temporary copies).

---

## 4. Round 4 Architectural Benchmarks on `Labb` (`36` Arms Complete + `Wave P` Live)

### 4.1 Completed 36-Arm Suite (`Stages 1–5`, `Stage B`, `Stage C`, and `Finalists F0a–F5` on `repo_v20`, `H23–H44`)
All `7 / 7` finalist arms (`54,000` steps = `110.59M` chars each for `F1–F5` from `base_weights_r3fas3_552`) completed with `0` failures (`2026-11-20 14:08 CET`):
- **`R-F0` (`F0a` `0.7822` vs `F0b` `0.7982`):** Locked `--passage-joint 0`.
- **`R-F2` (`f2_ctrl_ctx8192` vs `f1_ctrl_ctx4096`):** Approved smooth `context 4,096 → 8,192` expansion (`-0.3453 nats` @8k, `0` extra R3 forgetting, `-23.8%` fewer loops `21/72 → 16/72` without `Loop Practice`).
- **`R-F3` (`f3_synergy_ctx8192` — LOCKED FOUNDATION WINNER, `3 / 3` criteria passed):** `Orphan` + `Adaptive LP16/0.35` + slot-safe `--grad-accum 2` + `--skip-train-halt-sync 1` achieved **`r4_comp18@8192 = 0.73755` (`-0.03360 nats` below `F2` across `18 / 18` competence lanes)**, **`r3_retention@4096 = 0.85511` (`-0.04652 nats` better than `F2` across `11 / 11` R3 lanes)**, **`6 / 72` hard loops (`-71.4%` vs `F1`)**, and **flat `TP1 → TP6 = 0.694 → 0.721`** (`99%` math variable copying preserved).
- **`R-F4` (`f4_titans_mag_ctx8192` — REJECTED):** `r4_comp18@8192 = 0.73889` (`+0.00135` vs `F3`), `12 / 72` loops, and `+0.00015 nats` cross-8k carry gain (`0.000` effect).
- **`R-F5` (`f5_loop_lora_ctx8192` — #1 ON ALL 6 LOSS METRICS, `H44`):** `Loop-LoRA(r=8)` (`0.39 MB`, `1,653 char/s` = `0%` speed cost) scored **`0.73533` @8k** (`-0.00222` vs `F3`, `18/18` negative LOO), **`0.72022` @4k** (`-0.00328`), **`-0.0040` @8k / `-0.0049` @4k on the 6 reasoning/math/code focus lanes** (`en-reasoning = 0.5005`), suite-best `samples_rep8 = 25.51%` (`0 / 16` sample loops), and a bell-shaped `loop_lora_b` profile peaking at **pass 12 (`rms = 0.01056`)**.

### 4.2 Live Now on `Labb`: `Wave P` (`repo_v21` on Frozen `64 KB` Round 4 Corpus, `5 × 18,000` Steps)
Running cleanly on `r4_final64k_{train,val}` (`--passage 24576`, `--context-gain-min -1.0`, upstream `_dry_read_dir` `6/6 PASS`, size-aware `LaneSchedule` floor `sv-web-r4 8.40%` vs `1.32%`, and `flock`-guarded `@reboot` auto-resume):
1. **`p0_ctrl_seed_u66`** (`fork_v14`, `Loop-LoRA` off — live in Part 3 `k: 0` maturation)
2. **`p1_sublinear_voice`** (`w = rec_pct^0.40 * sqrt(|gate|)`, awake gate `rec >= 0.50%`)
3. **`p2_age_fair_voice`** (`w = rec_pct^0.40 * sqrt(|gate| / age^0.35)`)
4. **`p3_role_quartet`** (`1 : 1 : 2` Current Stars + Rising Youth + High-Gate Niche Specialists)
5. **`p4_loop_lora_real_r4`** (`1-vs-1` `Loop-LoRA` test against `p0` on the real `24.9 MB` `sv-reasoning-r4` `<think>` corpus)

**Weekend Completion Plan:** Once `Wave P` finishes Saturday evening (`2026-11-21`), Sunday (`2026-11-22`) executes the `Woody` Round 3 `600`-expert freeze, `Mellantest-R3`, surgical `Pre-R4 Prune`, and final Round 4 production launch.
