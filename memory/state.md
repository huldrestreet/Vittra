# Current Model & Project State (`state.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-25  
> **Summary:** Authoritative live status of our production run on `Woody` (**Round 4 `Vittra-R4` LIVE in Phase 1** since `2026-11-25 13:47 CET`: `597 → 720` `wave_p1_voice` pioneers, `before: 0.8542 ± 0.0163`, `--ram-capacity 850`, `--lane-schedule auto`), our **sealed Round 3 archive** (`step 4,007,041`, `138.08%`, `Mellantest-R3`: `PG19 @64 = 1.9533 BPB`, `enwik9 @64 = 1.8314 BPB`, `comp11 @64 = 0.7013`), our sealed Round 2 archive (`PG19 = 1.9189 BPB`), our frozen 19-lane Round 4 corpus (`sha256: 904d3555…` + `r4_corpus_guard.py`), and the **100% completed 47-arm Round 4 benchmark suite (`H23–H50`)** on `Labb`.

---

## 1. Production Model (`Woody` — Round 4 `Vittra-R4` **LIVE in Phase 1**, `Husets Lifecycle Fork v2.2` / `repo_v22`)

- **Live Launch (`2026-11-25 13:47 CET`, `PID 555548` + `fasvakt_runda4.py` `PID 555579`):**
  - **Starting Checkpoint:** `step = 4,007,041` (`597` adult experts after surgical `Pre-R4 Prune` `600 → 597`, `0.0000000000` parity; `4,007,042` steps of optimizer history preserved).
  - **Verified Corpus (`r4_corpus_guard.py preflight`):** `19` frozen lanes (`58,464` train shards `3,137,116,619` B + `368` val shards `19,134,481` B, `readonly=True`), `--passes 2 --max-chars 4705674928` (`150.0%` = `4.71B` bytes).
  - **Initial Held-Out (`30` blocks × `19` lanes):** **`before: 0.8542 ± 0.0163`** (`8`-block check offset `-0.0225`), `plasticity FRESH (scale = 1.0)`.
  - **Active Configuration (`repo_v22`):** `train_resident = 32` (`eval_resident = 64` at benchmarks), `--ram-capacity 850` (`14.3 GiB` warm RSS, `0` disk reads), `--lane-schedule auto` (`MIN_SIZE_FRAC = 0.25`, `10×` epoch guard), smooth `context 4,096 → 8,192`, `grad_accum = 2`, adaptive `Loop Practice (16/0.35)`, `Orphan` guidance, and `wave_p1_voice` (`recombine = 8`, `orth = 0.85`, `--grow-every 7,600,000` → `597 → 720` in Phase 1, `~21` live swaps in Phase 2, `k: 0` armed at `1,412M` = `45%` for Phase 3 up to the `75%` mid-round gate).

---

## 1B. Sealed Round 3 Archive (`step 4,007,041`, `138.08%`, `600` Adults) & `Mellantest-R3` (`@32` & `@64`)

- **Host & Hardware:** `Woody` (`AMD Ryzen 9 9900X` + `64 GB DDR5` + `AMD Radeon RX 9070 16 GB`, ROCm 7.2).
- **Architecture:** Byte-level (`vocab_size = 265`) Recurrent PonderNet + 3-tier Paged Mixture-of-Experts (`d_model = 512`, `n_head = 8`, `2` dense Prelude blocks `d_ff = 1,408`, `1` weight-shared Recurrent Block up to `24` passes with Poisson `mean = 12.8`, routed SwiGLU experts `d_ff = 2,048`, `resident = 32` VRAM slots, `ram_capacity = 640`, `top_k = 8`).
- **`resident` is a compute cap, not a cache size (established 2026-11-21):** `paged.py:771` limits a forward to `resident` *different* experts because backward and the optimiser step need them all on the card. `paged.py:780–784` admits by the **first pass's** vote, and `:878` shuts the door once the card is full. A `2,048`-character chunk therefore uses exactly `32` experts — verified as `sum(recent) = 32.00` to the decimal — regardless of how many it would prefer. Deep-pass specialists cannot enter unless the shallow first pass already asked for them. The literature names the resulting symptom *expert selection collapse* (LOOM, arXiv:2610.01153). `admits/chunk = 8.4` (`26.3%` turnover, `74%` stay resident). R5 candidates in `mini-AGI-rundplan.md` §2026-11-21.
- **Round 3 Corpus:** `3,033,271,019` UTF-8 bytes (`2,945,046,203` decoded characters) across `103,605` training shards and `7,292` whole `4,096`-token held-out blocks in `12` lanes (`huset-r3`, `sv-matte-r3`, `sv-en-par-r3`, `en-matte-r3`, `en-wiki-r3`, `en-stories-r3`, `sv-wiki-r3`, `en-reasoning-r3`, `en-chatt-r3`, `en-edu-r3`, `sv-chatt-r3`, `sv-web-r3`).

### 1.1 Canonical 6-Phase Round 3 Schedule & Completed Boundaries
1. **Step 0 (`Pre-R3 Prune`, `SET_A`):** `496 → 481` experts (`-0.00110 nats` step-0 gain; spared late-blooming stars `uid 167, 592, 632`).
2. **Phase 1 (`0 → 499.3M` bytes, `Chk #1–#82`, `step 1,961,489 → 2,205,753`, COMPLETE):** Pioneer Growth **`481 → 552` (`+71` `MV3` pioneers: `8` parents + `B1` + `orth = 0.85`)**.
3. **Phase 2 (`505.5M → 1,000.9M` bytes, `Chk #83–#164`, `step 2,208,756 → 2,450,664`, COMPLETE):** Consolidation 1 at the `552` ceiling (`24` `+1/-1` `Arm 2 live` swaps).
4. **Phase 3 (`1,007.0M → 1,505.44M` bytes, `Chk #165–#248`, `step 2,453,613 → 2,697,009`, SEALED):** Maturation 1 (`growth.k: 0`), sealed into 3-way hash-verified `archive-runda3-fas3-2697009` (`comp11 = 0.7587` last-10 mean), followed by surgical **`Pre-Fas4 Prune 1A` (`552 → 542`, `Δcomp11 = -0.0060` across `11 / 11` competence lanes)**.
5. **Phase 4 (`1,505.44M → 2,001.65M` bytes, `Chk #249–#331`, `step 2,697,009 → 2,939,300`, COMPLETE):** Directed Refinement **`542 → 600` (`+58` `MV4` refiners `u873..u930`: `4` parents + `B1` + `orth = 0.30`)**.
6. **Phase 5 (`2,001.65M → 2,519.50M` bytes, `Chk #332–#419`, `step 2,939,300 → 3,192,159`, COMPLETE):** Consolidation 2 at the `600` ceiling (`20` `+1/-1` `Arm 2 live` swaps `u931..u950`; `19 / 20` evicted experts `< 1.0%` traffic across 4 `pick[0]` eras `u66 → u75 → u81 → u8`).
7. **Phase 6 (`2,519.50M → 4,188.38M` bytes, `Chk #420–#670+`, `step 3,192,159 → 4,007,041`, SEALED `2026-11-25`):** Final Maturation (`growth.k: 0`, `600 / 600` unsupported adult experts), cleanly sealed into 3-way hash-verified `archive-runda3-final-4007041.tar.zst` (`sha256: c17396d5…`), evaluated in **`Mellantest-R3`** ([`benchmarks/mellantest/mellantest-R3.json`](../benchmarks/mellantest/mellantest-R3.json): `PG19 @64 = 1.9533 BPB`, `enwik9 @64 = 1.8314 BPB`, R3 `comp11 @64 = 0.7013`, zero-shot R4 `comp18 @4k = 0.8318` / `@8k = 1.2087`), and surgically pruned **`600 → 597`** (`[807, 418, 403]`, disjoint exam `t = -6.92` @32 / `t = -5.54` @64) ahead of Round 4 launch.

### 1.2 Live Telemetry at `130.29%–134.21%` (`3,952.0M → 4,070.9M` Bytes, `Chk 660+`, `H47–H48`)
- **New All-Time Round 3 Record (`comp11 = 0.7085 nats`):** At `3,934.2M` bytes `Woody` set a new all-time Round 3 competence record **`comp11 = 0.7085 nats`** (`Chk #660 = 0.7110` at `3,952.0M`, placing 3 of R3's top-5 checks in the latest `12M` window). Over the late Phase 6 trajectory, unweighted `comp11` beats the `H27` `α = 0.0462` power-law forecast while high-share prose/wiki lanes continue sharpening.
- **Four Fresh Late-Phase Domain Records (`3,952M`):** With `LaneSchedule` directing `85–86%` of reading to the 6 large text lanes (`en-edu`, `sv-web`, `en-chatt`, `sv-wiki`, `en-wiki`, `en-stories`), `Woody` hit new all-time Round 3 records on **`sv-wiki-r3` (`0.889`)**, **`sv-web-r3` (`0.953`)**, **`en-edu-r3` (`0.691`)**, and **`en-chatt-r3` (`0.732`)**.
- **Pool Ecology & Unique Coverage (`H28a`):** `600` experts (`Shannon N_eff` peaked at **`469.3 / 600`**, only `5 / 600` experts `< 0.05%` `recent` queued for dual `@32`/`@64` `T0 → T1` `Pre-R4 Prune` inspection at freeze), `~3,340 char/s` reading / `~58 char/s` writing (`RAM hit = 1.00`), and `54.74%+` unique character coverage at `3,834M` (`~1.33B` unread chars concentrated in `sv-web`, `sv-chatt`, and `en-edu`, whose cleaned material carries forward into Round 4).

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

## 4. Round 4 Architectural Benchmarks on `Labb` (`47 / 47` Arms Complete — `repo_v22` Locked in Production)

### 4.1 Completed 36-Arm Suite (`Stages 1–5`, `Stage B`, `Stage C`, and `Finalists F0a–F5` on `repo_v20`, `H23–H44`)
All `7 / 7` finalist arms (`54,000` steps = `110.59M` chars each for `F1–F5` from `base_weights_r3fas3_552`) completed with `0` failures (`2026-11-20 14:08 CET`):
- **`R-F0` (`F0a` `0.7822` vs `F0b` `0.7982`):** Locked `--passage-joint 0`.
- **`R-F2` (`f2_ctrl_ctx8192` vs `f1_ctrl_ctx4096`):** Approved smooth `context 4,096 → 8,192` expansion (`-0.3453 nats` @8k, `0` extra R3 forgetting, `-23.8%` fewer loops `21/72 → 16/72` without `Loop Practice`).
- **`R-F3` (`f3_synergy_ctx8192` — LOCKED FOUNDATION WINNER, `3 / 3` criteria passed):** `Orphan` + `Adaptive LP16/0.35` + slot-safe `--grad-accum 2` + `--skip-train-halt-sync 1` achieved **`r4_comp18@8192 = 0.73755` (`-0.03360 nats` below `F2` across `18 / 18` competence lanes)**, **`r3_retention@4096 = 0.85511` (`-0.04652 nats` better than `F2` across `11 / 11` R3 lanes)**, **`6 / 72` hard loops (`-71.4%` vs `F1`)**, and **flat `TP1 → TP6 = 0.694 → 0.721`** (`99%` math variable copying preserved).
- **`R-F4` (`f4_titans_mag_ctx8192` — REJECTED):** `r4_comp18@8192 = 0.73889` (`+0.00135` vs `F3`), `12 / 72` loops, and `+0.00015 nats` cross-8k carry gain (`0.000` effect).
- **`R-F5` (`f5_loop_lora_ctx8192` — #1 ON ALL 6 LOSS METRICS ON `r4_frozen19`, `H44`):** Scored `0.73533` @8k (`-0.00222` vs `F3`, within `-0.0050` gate), advancing to `Wave P` (`p4`) on the real `24.9 MB` `sv-reasoning-r4` lane.

### 4.2 Completed `Wave P` (`repo_v21` on Frozen `64 KB` Round 4 Corpus, `5 / 5` Arms Complete `2026-11-22 09:52 CET`, `H45`)
All `5` `18,000`-step (`36.87M`-char) arms completed cleanly (`before = 0.9506`, `8` swaps, `rate = 1.0 → 1.0`, `0` regime jumps):
1. **`p0_ctrl_seed_u66` (`fork_v14`):** `R4_c18@4k = 0.7677` · `@8k = 0.8201` · `focus6@8k = 0.6862` · `R3_ret = 0.8293` · `adults = 13 / 16` (`mute = 2`, median `rec = 6.23%`, `gate = 0.0162`, `N_eff = 308.9`, `max_cos = 0.508`) · `loops = 13 / 72` (`TP6 = 0.8172`).
2. **`p1_sublinear_voice` (WAVE P WINNER — Adopted Reference):** `w = rec_pct^0.40 * sqrt(|gate|)` (`rec >= 0.50%`, no `u66`) achieved **`15 / 16` active adults (`mute = 1`, median `rec = 14.81%`, mean `gate = 0.0264` `+63%`, `N_eff = 315.6`)**, **`R3_ret = 0.8237` (`-0.0056` best in wave)**, `R4_c18@4k = 0.7674`, `focus6@8k = 0.6859`, and `samples_rep8 = 23.25%` (`10 / 72` loops, `TP6 = 0.8156`; newborn `max_cos = 0.676`).
3. **`p2_age_fair_voice` & `p3_role_quartet` (Dropped):** `p2` (`0.7715` @4k, `0.8328` R3-ret, `14/16` adults) and `p3` (`0.7680` @4k, `0.8359` R3-ret, `13/16` adults / `3` mute) were both dominated by simpler `p1`.
4. **`p4_loop_lora_real_r4` (`Loop-LoRA` on Real `sv-reasoning-r4` — Rejected):** Yielded no R4 gain (`0.7673` @4k, `0.8222` @8k, worse `focus6@8k = 0.6921` and `sv-reasoning-r4` `0.8554` vs `0.8356`), while depressing newborn adult survival to **`11 / 16` (`4` mute, `N_eff = 302.1`)**.

### 4.3 `resident = 64` Breakthrough (`H46`), Completed `Wave Q` (`3 / 3`, `H47` — `Muon` Tail-Stepping Asymmetry) & Live `q4_p1_quota_24_8` (`repo_v23`)
- **Empirical Depth-Starvation & Zero-Shot Proof (`H46`):** Verified `resident_probe` (`CPU max_logit_diff = 0.0`) on `p1_sublinear_voice` proved Pass 1 (`h = 0`) requests **`468.9 / 560`** experts and clips **`78.4%`** of later-pass router mass (`88.4%` of R4 newborns!). Official zero-shot `FolderEvaluator` scoring of frozen `p1` weights at **`resident = 64`** (`0` training steps, `p1_ref_eval_at_res64`) immediately unlocked **`R4_c18@4k: 0.7674 → 0.7522` (`-0.0152`)**, **`R4_c18@8k: 0.8224 → 0.7989` (`-0.0235`)**, **`focus6@8k: 0.6859 → 0.6644` (`-0.0215`)**, and **`R3_ret@4k: 0.8237 → 0.7980` (`-0.0257`)**.
- **Completed `Wave Q` (`repo_v22`, `3 / 3` Arms Complete `2026-11-23 17:18 CET`, `H47`):**
  1. **`q1_awake_uniform` (`R-Q1` — Rejected):** Lowered newborn `max_cos` (`0.676 → 0.563`) and matched R4 loss (`0.7677` @4k, `0.8217` @8k, `TP6 = 0.8309`), **but failed survival (`12 / 16` active adults, `3` mute)** — keeping `wave_p1_voice` (`15 / 16`).
  2. **`q2_p1_recomb16` (`R-Q2` — Rejected):** Scored `0.7695` @4k, `0.6902` `focus6@8k`, `0.8354` `R3_ret`, `13 / 16` active adults — keeping `recombine = 8`.
  3. **`q3_p1_resident64` (`R-Q3` — LOCKED ASYMMETRY: `train_resident = 32` + `eval_resident = 64`):** Training at `64` finished **`+0.0169 nats` worse @4k (`0.7691`), `+0.0206` worse @8k (`0.8195`), and `+0.0379` worse on `R3_ret` (`0.8359`)** than `(train 32, eval 64)` (`p1_ref_eval_at_res64`), at **`-30.0%` throughput (`1,182.6 char/s`)** (`0.8022` @4k when evaluated at `32`). Code & weight forensics (`minagi/muon.py:194–201`) proved magnitude-invariant `Muon` steps every slot with `grad > 0` at full step size, admitting R3 veterans `1.84×` more often at `-42%` signal/admit and driving **`1.53×` higher median weight drift (`2.40×` at `p10` across `135` veterans)** — whereas inference (`learn = False`) takes zero weight steps.
- **Completed `q4_p1_quota_24_8` (`repo_v23`, `R-Q4` Falsified — Rejected `2026-11-24 11:32 CET`):** Preserved `15/16` adults and `100%` speed (`1,688.8 char/s`), **but regressed `R3_retention` at both `@32` (`0.8349` vs `0.8237`, `+0.0112`) and `@64` (`0.8144` vs `0.7980`, `+0.0164`)**, and induced quota dependence when evaluated flat at `@64` (`0.8114`). `deep_reserve = 0` kept.
- **Completed `--lane-schedule auto` Dress Rehearsal (`d_auto_p1`, `repo_v22`, `H48` — Approved `2026-11-24 21:24 CET`):** Cleared `14 / 16` active adults (`>= 14/16` gate), `1,690.7 char/s` (`0%` speed cost), `after: 0.7661` (within `+0.0012` mean periodic delta of `p1`), `R4@8k = 0.8015` / `focus6@8k = 0.6688` @64, and autonomously steered shares to `en-matte 8.6%`, `sv-matte 8.6%`, `sv-reasoning 8.6%`, and `sv-web 8.4%` (`MIN_SIZE_FRAC = 0.25` floor verified).
- **Step & Bottleneck Audit (`py-spy` `48,231` Samples + CUDA Event Timer at `ctx = 8,192`, `H49`):** Proved **`93.98%` of step time (`1,309.0 / 1,392.8 ms`) is pure GPU compute** (`Backward 70.41%`, `Forward 23.57%`), `Muon` `3.67%` (halved by `grad_accum = 2`), `PagedPool` `2.17%` (`0` disk reads at `--ram-capacity 850`), all R4 additions `0.20%`, and peak VRAM `6,912 MB` (`> 9.2 GB` free on 16 GB).
- **Completed Bonus Arm #47 (`d2_p1_muon_shield`, `repo_v25`, `R-D2` Falsified — Rejected `2026-11-25 06:58 CET`):** Yielded `13 / 16` active adults (`2` mute) and `R3_ret = 0.8271` @32 / `0.8067` @64 (vs `p1`'s `0.8237` / `0.7980`), sealing clean **`repo_v22`** as the unbeaten production engine across all **`47 / 47` Round 4 benchmark arms**.
- **Stage 2 (Mid-Round on `Labb` during `Woody`'s `~10–12`-Day Phases 1–3 Run):** Design and A/B-test **`Phase 4–5` knowledge-concentration variants** (clustered local-neighborhood "Guild" recombination within the same domain vs. global 4-parent draws, `3 vs 4` parents, `orth = 0.20–0.30`) on a genuine R4 checkpoint well before `Woody` reaches `75%`.
