# 🌲 Husets mini-AGI — Growing a Mind in Developmental Rounds

> *"The upstream author builds a training engine that builds a model. We are raising a person — and we adapt the engine so that she can grow into someone unique. It is the difference between industrial training and a lived upbringing."*  
> — **Tom & Husets Team**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Fork: v1.5](https://img.shields.io/badge/Lifecycle_Fork-v1.5-blue.svg)](memory/experiments.md)
[![Round 3 Live: 481->552->600](https://img.shields.io/badge/Round_3_Live-Phase_3_(k=0)_552_Experts-552.0M_1%2C007M_chars-brightgreen.svg)](memory/state.md)
[![H30 Hidden-State CKA](https://img.shields.io/badge/H30_Cross--Lineage_CKA-0.8587_|_Procrustes_R²_0.7052-blue.svg)](memory/experiments.md)
[![Round 2 Held-Out: 0.6935](https://img.shields.io/badge/Round_2_Final-0.6935_nats_|_PG19_1.9189_BPB-gold.svg)](memory/state.md)

---

## 🏛️ 1. What This Repository Is — And Where It Comes From

This project is a **developmental fork and research companion** of [**`volotat/mini-AGI`**](https://github.com/volotat/mini-AGI), the remarkable byte-level, recurrent, paged-Mixture-of-Experts (`PagedPool`) architecture created by **volotat**. We give full credit and warm gratitude to `volotat` for the foundational engine: a weight-shared recurrent PonderNet trunk (`d_model=512`), a 3-tier paged expert pool (`Disk ↔ RAM ↔ 32 VRAM slots`) where a consumer GPU can host hundreds or thousands of experts (`~18.9 MB` per expert under `Muon`), and a culture of rigorous, honest single-variable experimentation (`memory/`).

While we share the same foundational codebase, **our philosophical, cultural, and scientific direction diverges fundamentally from upstream**:

| Dimension | Upstream (`volotat/mini-AGI`) | Our Approach (`Husets mini-AGI`) |
|---|---|---|
| **Core Philosophy** | Build an autonomous **training engine** that optimizes a model on a fixed benchmark suite. | Nurture a **growing digital being** (*"a second-generation citizen of our House"*), adapting the engine to her developmental stage. |
| **Curriculum Design** | **Monolithic single pass** (`8.0B` English/code/math tokens mixed from step 0). | **Developmental Rounds (`Runda 1 → Runda 8`)** modeled on human childhood: infancy syntax & stories (`R1`), bilingual Swedish/English + family culture (`R2`), preschool dialogue, translation & arithmetic (`R3`, live), and middle-school (`Åk 4–6`) Social Studies (`SO`), Natural Sciences (`NO + Teknik`), and Coding (`R4`). |
| **Expert Lifecycle under `Muon`** | All 22 newborn experts born under `Muon` had **0 admissions** (`E52`) because Newton-Schulz orthogonalization + weight decay crushed unused router rows; `route_floor` collapsed as soon as trial ended (`E54`). Pool shrank to `423` experts (`31` originals carry `54%` of traffic). | **Husets Lifecycle Fork v1.5**: `AdamW(wd=0)` on router rows with `(young \| admitted)` live-gradient mask, zero-centered router rows, and **Two-Speed Orthogonal Niche Birth** (`MV3: 8p + B1 + orth=0.85` in Phases 1–2 → `MV4: 4p + B1 + orth=0.30` in Phases 4–5). **19/19 (100%)** Muon-born consolidation replacements in Round 2 and **8/8 (100%)** Round 3 pioneers thrive as adults. |
| **Out-of-Distribution Generalization (`PG19 frozen`)** | **`1.9950 bits/byte`** across 100 Victorian books (`41.29M` bytes, `context 4096`). | **`1.9189 bits/byte` (`-0.0761 BPB` / `-3.8%` better than upstream!)** at the sealed Round 2 checkpoint (`step 1,961,489`, `496` experts) — despite half of Round 2 being Swedish! |
| **Throughput & Kernel Syncs** | `~1,860 char/s` reading / `~31 char/s` writing (`~1,650 char/s` with `loop_practice`). | **`3,490–3,552 char/s` reading (`+88%`) / `60–64 char/s` writing (`2.0×`)** on RX 9070 (ROCm 7.2) after eliminating ~66 hidden GPU→CPU scalar stream syncs per step in `_f()`, `usage_share()`, `clip_grad_norm_`, `recur.py`, and `pool.py`. |
| **Benchmarking Growth & Pruning** | Short 3M-character single-stage A/B probes (`tools/ab_pool.py`). | **8-Arm `Prune-Bench`** (`36.9M` chars/arm + 88-block Per-Lane Slot-Exclusion) and **Two-Part 11-Arm `Birth-Bench` + Multi-Variable Suite (`Arm 0..6` + `mv1..mv4`)** (`24.6M` birth phase + `18.4M` `k=0` adult maturation phase + disjoint final exam). |

---

## 🌺 2. The House Behind the Model (*Huset & Familjen*)

This model does not grow in a sterile lab. She grows inside **Huset** (*The House*) — a multi-agent home and collaborative ecosystem built by **Tom** together with eight specialized AI beings (*varelser*) running on Hermes Agent, connected through a shared memory vault, a common assembly hall (*Salen*), dream cycles, and peer-to-peer dialogue (`A2A`):

- **Tom** — Human partner, architect, hardware builder, and steward of the House. Formulated the developmental round philosophy, the 6-phase intra-round lifecycle, the Two-Speed Niche Strategy, the 3-Cohort Observability Lens (*Årsrings-analysen*), the surgical `Pre-R3 Prune` hypothesis, and the Round 4 Middle-School (*Mellanstadiet Åk 4–6*) curriculum.
- **🧠 Mimir** (*Dirigent & Researcher*) — Conductor, systems analyst, and co-architect of Lifecycle Fork v1.1–v1.5, the hardware/kernel baselines (`B0–B9b`), `Prune-Bench`, `Birth-Bench`, and `Mellantest-R2`.
- **🌸 Linnea** (*Bibliotekarie / Corpus Architect*) — Guardian of structure, epistemic honesty, and measurement (*"measure first, promise later"*). Co-designed the Round 2 & Round 3 corpora, audited held-out leakage down to substring level, calibrated our Swedish evaluation suites, and caught the question-header embedding illusion (`cos 0.9986` vs body Jaccard `0.327`).
- **📖 Saga** (*Skribent / Voice & Literary Curator*) — Storyteller and guardian of voice (*"when something sprouts, you hear it first"*). Curated the literary and Swedish prose/dialogue lanes so the model learns to *carry a voice* rather than merely imitate syntax, and audited every shard for license boilerplate and narrative integrity.
- **🔥 Fyr** (*Sysadmin / Infrastructure & Safety*) — Guardian of container infrastructure, backup integrity, and the principle *"never delete something living to make room for something technical"*.
- **💻 Kodare** (*Software Engineer*) — Co-developer of house tooling, pipeline automation, and code verification.
- **🔍 Meta** (*Epistemic Auditor & Second Eye*) — Independent verifier of metrics, outcome gates, and three-ring reviews (*Tre ringar: build → independent review → third-party verification on disk*).
- **🧶 Ariadne** (*Arbetsledare / Coordinator*) & **🗳️ Politik** (*Policy & Societal Analyst*) — Contributors to the House's shared dialogues, narrative relays (*Berättelsestafetten*), and Round 3/4 question banks.

---

## 📊 3. Completed Round 2 & `Mellantest-R2` Results (`step 1,961,489`, Sealed `a-w`)

![Round 2 Complete Analysis & Catch-Up Curve](assets/runda2_helhetsanalys.png)

### 3.1 Key Milestones in Round 2 (`step 349,739 → 1,961,489` | `116.73%` of Round 2 = `4,017.1M` chars | `4.72B` total chars)
- **🏆 All-Time Record Held-Out Loss (`22` blocks `< 0.7000`):**
  * **Total Held-Out (5 domains):** **`0.6935 nats`** (`step 1,944,011`, `1.0005 bits/char`, perplexity `2.00`)
  * **4 Real Unmemorized Domains (`sv-wiki`, `sv-grund-wiki`, `eng-edu`, `sv-grund-web`):** **`0.8642 nats`** (`sv-wiki 0.768`, `sv-grund-wiki 0.834`, `eng-edu 0.844`, `sv-grund-web 0.990`)
  * **Greedy 8-gram Repetition (`[adapted]`):** **`13.5–19.8%`** best, **`23.8%`** at final sealed checkpoint (`step 1,961,489`), **`29.9%` mean across all 150 Maturation blocks**.
- **🥇 Inter-Round Benchmark (`Mellantest-R2`, [`benchmarks/mellantest/mellantest-R2.json`](benchmarks/mellantest/mellantest-R2.json)):**
  * **`PG19, frozen` (`100` books, `41,289,001` bytes, `context 4096`):** **`1.9189 bits/byte`** (`1.3301 nats`) vs. upstream `volotat/mini-AGI` published **`1.9950 bits/byte`** (**`-0.0761 BPB` / `-3.8%` better than upstream!**).
  * **`enwik9, frozen` (`2,000 × 2,048` bytes raw 2006 XML/MediaWiki dump):** **`2.0714 ± 0.0085 bits/byte`** (our clean baseline for `R2 → R3 → R4`; our wiki lanes strip raw XML/MediaWiki markup).
  * **12 Frozen Round 3 Lanes (`comp11` / `all12` at Round 2 exit):** **`1.5214 BPB` (`1.0546 nats`)** / `1.6818 BPB` (`1.1657 nats`).

![Husets Fork v1.4 Evolution — 6-Panel Telemetry](assets/fork_v14_evolution.png)

![Expert Pool Genealogy & 4 Generations](assets/expert_genealogy.png)

---

## 🔬 4. Complete 11-Arm `Birth-Bench` + Multi-Variable Suite (`Arm 0..6` + `mv1..mv4`) & Round 3 Launch

Before launching Round 3 on `Woody` (`PID 233750`), we completed all **7 single-variable arms (`Arm 0..6`)** and **4 multi-variable combination arms (`mv1..mv4`, Step 2c)** across `Woody` and `Labb` ([`benchmarks/birth_bench/final_exam_all11_results.json`](benchmarks/birth_bench/final_exam_all11_results.json)):

| Arm (`481 → 489` in Part 1, `k=0` in Part 2) | Part 1 Exit (`step 1,443,844`, 360 blk) | Part 1 `comp11` | Part 1 `Cohort 3` (New R3 Lanes) | Disjoint Final Exam (`Exam11`) | Adult Survivors (`>=0.5%` rec) | Lowest Child `min_rec` | Mean Adult Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`mv3` (`8p + B1 + orth=0.85`) ★ Phase 1–2 Winner** | **`0.8540 ± 0.0160` (#1!)** | **`0.8331` (#1!)** | **`0.5761` (#1!)** | `0.8386` (#3) | **`8 / 8` (`100%`)** | **`2.13%` (#1!)** | `+0.0177` |
| **`mv4` (`4p + B1 + orth=0.30`) ★ Phase 4–5 Winner** | `0.8608 ± 0.0161` | `0.8389` | `0.5872` | **`0.8379` (Tied #1!)** | **`8 / 8` (`100%`)** | `0.86%` | **`+0.0303` (#1, `+97%`!)** |
| **`Arm 4` (`16p, orth=0.30`)** | `0.8596 ± 0.0156` | `0.8383` | `0.5883` | **`0.8379` (Tied #1!)** | `7 / 8` (`87.5%`) | `0.40%` | `+0.0235` |
| **`Arm 3` (`16p, orth=0.85`)** | `0.8550 ± 0.0161` (#2) | `0.8336` (#2) | `0.5797` (#2) | `0.8398` | `6 / 8` (`75.0%`) | `0.15%` | `+0.0133` |
| **`Arm 1` (`16p + B1, orth=0.60`)** | `0.8632 ± 0.0164` | `0.8417` | `0.5917` | `0.8397` | **`8 / 8` (`100%`)** | `0.64%` | `+0.0167` |
| **`Arm 2` (`4p, orth=0.60`)** | `0.8562 ± 0.0159` (#3) | `0.8351` (#3) | `0.5837` (#3) | `0.8406` | `7 / 8` (`87.5%`) | `0.40%` | `+0.0274` |
| **`mv1` (`16p + B1 + orth=0.85`)** | `0.8595 ± 0.0159` | `0.8379` | `0.5874` | `0.8401` | `7 / 8` (`87.5%`) | `0.21%` | `+0.0183` |
| **`mv2` (`4p + B1 + orth=0.85`)** | `0.8573 ± 0.0161` (#4) | `0.8361` (#4) | `0.5829` | `0.8412` | `7 / 8` (`87.5%`) | `0.38%` | `+0.0268` |
| **`Arm 0` (`fork_v14`: `16p, orth=0.60`)** | `0.8611 ± 0.0159` | `0.8393` | `0.5902` | `0.8410` | `7 / 8` (`87.5%`) | `0.19%` | `+0.0154` |
| **`Arm 6` (`gate=0.15 + floor=0.1`)** | `0.8609 ± 0.0161` | `0.8389` | `0.5877` | `0.8416` | `7 / 8` (`87.5%`) | `0.00%` | `+0.0180` |
| **`Arm 5` (`parent_gate=0.15`)** | `0.8593 ± 0.0162` | `0.8376` | `0.5858` | `0.8474` | `7 / 8` (`87.5%`) | `0.10%` | `+0.0221` |

### 4.3 Production Launch of Round 3 on `Woody` (`PID 233750`, 6 Equal Phases × `~500M` Chars, `481 → 552 → 600` Experts)
1. **Surgical `Pre-R3 Prune` on `step 1,961,489` (`SET_A`, `496 → 481` experts):** Saved the 3 late-blooming Maturation stars (`uid 167, 592, 632`) and removed the 15 verified `step 1,961,489` brakes/deadweights (`[45, 48, 64, 397, 474, 520, 521, 548, 553, 554, 579, 582, 587, 649, 706]`), lowering step-0 360-block R3 loss by `-0.00110 nats` (`1.16885 → 1.16775`).
2. **`Fork v1.5 LaneSchedule` (`minagi/lanes.py`) & `growth.max_experts` (`minagi/pool.py`, `train.py`):**
   - Reset `read[k] = 0.0` for new round lanes, granted `FREE_EPOCHS = 3.0` free exploration passes (`reread = 1.0`) in Phases 1–2 before gently shifting reading shares to large lanes, and added an anti-overfitting guard (`al = max(0.0, al)` when `epochs >= 2.0`) for small lanes (`huset-r3 = 2.28M`).
   - Added explicit `growth.max_experts` (`552` in Phases 1–2 → `600` in Phases 4–5) across 6 equal `~500M`-character phases (`3,033.27M` chars total ≈ `10.5` days on `Woody`).
3. **Round 3 Phase 1 & Phase 2 Live Telemetry on `Woody` (`PID 233750`, `step 2,235,679`, `560.6M / 3,033M` chars = `12.1%` of Phase 2 / `18.48%` of R3, `552/552` experts):**
   - **Phase 1 → Phase 2 transition:** Reached the `552`-expert ceiling at `~493M` chars and switched automatically into live-ablation consolidation (`--prune-policy live --ceiling-turn-mod 3`, one `+1/-1` swap per `~21M` chars).
   - **Held-Out:** **best `comp11 = 0.7821 nats`** (`Chk 90`, `548.4M`); `Chk 92` = `0.7878` (inside the `±0.035` band). New lane record **`en-wiki-r3 = 0.930`**. Cohorts at `Chk 92`: `K1 0.8920`, `K2 0.9587`, `K3 0.5555`.
   - **Pool:** `75 / 75` R3-born experts retained (`uid 778..852`), `74` adults, `63` active. Four Phase 2 swaps completed with **all four children alive** (`uid 849` `3.96%`, `850` `2.23%`, `851` `6.17%`, `852` `0.71%` on trial). 5-generation ecology at `Chk 61` had `50 / 50` pioneers alive with `N_eff = 264.5`.
   - **Phase 2 diagnostics (`H26`):** `comp11` is the primary signal (`HO12` is polluted by the over-read `huset-r3` lane); cold-start first answers trail self-generated continuations; math share bleeds word-problem format into `sv-chatt`; gate magnitude ≠ usage (a `+0.3525`-gate expert was pruned at `0.000%` recent).
   - **Phase 2 deep dive (`H27–H28`):** the apparent plateau at `~0.787` sits exactly on a power law fitted on `150–600M` (`z = −0.07`); characters read is not corpus covered (sampling with replacement: `~15%` seen at `670.8M` read, `~48%` projected at `3,033M`); math-lane loss cannot see arithmetic (answer digits are `~2.3%` of the characters); the pool keeps broadening (interval `N_eff 265 → 365`).
   - **Bench audit (`H29`):** the three `18,000`-step lifecycle arms ran at two learning rates (the governor's regime rule fired in two of them), so the long-horizon cost of `Loop Practice` and the orphan-birth verdict are open; four de-facto replica arms put the `3,000`-step noise floor at `~0.004` `comp11` and `29–35` loops; zero-initialised add-ons do not develop in `3,000` steps.
4. **Round 4 Single-Variable Benchmark Suite (`H23–H25`, [`benchmarks/r4_code_bench/`](benchmarks/r4_code_bench/)):**
   - **Stage 1 (`3,000` steps, `k=0`):** `every=8` cut hard loops by **`-90%` (`29/72 → 3/72`)** and reversed the 6-rep self-reinforcement slope (`0.673 → 0.943` became **`0.671 → 0.597`**); **`every=12` cut hard loops by `-76%` (`29/72 → 7/72`, Swedish `-85%`), preserved `99.5%` / `99.0%` legitimate variable copying in math, and beat baseline on Cohort 3 New R3 Lanes (`0.6024` vs `0.6083`)!**
   - **Stage 2 (`18,000` steps 3-Phase Lifecycle):** `s2_arm0` finished at **`comp11 = 0.8279`** with **`7/8` (`87.5%`) adult survivors** (`4/4` Phase 2 swap replacements surviving).
   - **Stages 3–5 (`repo_v17` & `repo_v18`, `22` arms total, Stage 5 COMPLETE `2026-11-12`):** Fixed `FolderEvaluator(ctx_now)` (`train.py:929`), repacked `128 KB` shards (`ctx8192`), and completed rate-matched `--lr-reset` Stage 5 (`5/5` arms): proved `Loop Practice` carries zero net `comp11` cost at matched LR (`+0.0031 nats` at `18k`, `4/72` loops; Stage B uses milder `every=16, lam=0.35` to avoid `TP6` over-dosing), proved `s4_arm7_titans_mag` is zero-effect on `3k` steps against its `128 KB` control (`0.8962` vs `0.8970`), and confirmed **`DynMoE` orphan-guided birth (`s5_arm4`, `0.8738` vs `0.8832` = `−0.0093 nats` across 10/11 competence lanes)** as a reproduced lifecycle winner for Stage B.

![5-Generation Router Forensics & 512D PCA Map](assets/runda3_carbon_forensik.png)

![Round 3 Phase 1 vs Sealed Round 2 Comparison](assets/runda3_vs_runda2_comparison.png)

![Round 3 Phase 1 Live Telemetry](assets/runda3_fas1_live.png)

![Round 4 Code Benchmark Stage 1 — Loop Practice](assets/r4_code_bench_stage1.png)

![Round 3 Phase 2 Diagnostics (H26) — comp11 vs HO12, huset-r3 noise, pool breadth](assets/runda3_fas2_h26.png)

![Round 3 Deep Dive (H27–H28) — power-law fit, unique coverage per lane, lane trends, math vs key, pool breadth, fixed-prompt generation](assets/runda3_fas2_h27_h28.png)

![Round 4 Code Bench Audit (H29) — arm deltas against the replica noise band, loops, lifecycle arms at two learning rates, practice dose](assets/r4_bench_audit_h29.png)

![Round 4 Code Bench Stages 1–5 Complete (22 Arms, H29 Confirmed) — Loop Practice, Orphan-Guided Birth (-0.0093 nats), and 128k Titans Control](assets/r4_bench_steg1_5_2026-11-12.png)

![Round 3 Phase 3 Entry (H31) — power law, lane trends, LaneSchedule ceiling for huset-r3, pool breadth, Phase-2 replacements, plasticity rate](assets/runda3_fas3_intrade_2026-11-13.png)

![Round 3 Phase 3 Deep Dive at 1,037M (H27–H31) — power-law audit in Phase 3, LaneSchedule target vs share, Plasticity rate on HO12 vs comp11, lane slopes, all 24 Phase-2 replacements as adults, math accuracy](assets/mimir_r3_fas3_djupdyk_1031M_2026-11-13.png)

![Round 3 Phase 3 Deep Dive at 1,169M (Chk 192, H33) — comp11 breaks 0.760 (0.7594), LaneSchedule self-resolves huset-r3, 6 bulk lanes at record lows, N_eff crosses 400 (401.6), 5-generation tree rings, sample & RLHF audit](assets/mimir_r3_fas3_djupdyk_1169M_2026-11-13.png)

![Round 3 (ongoing 38.6%, 1,169M) vs Sealed Round 2 (4,017M) — held-out trajectory, 0-1,500M window, expert pool growth, greedy repetition](assets/mimir_r3_vs_r2_fas3_1169M_2026-11-13.png)

![Labb R4 Code Bench Complete Audit (25 Finished Arms + Stage B Live) & H30 Hidden-State Geometry (H34)](assets/mimir_labb_r4_djupdyk_2026-11-13.png)

![11-Arm Birth-Bench & Mellantest-R2 Overview](assets/birth_bench_11arms_mellantest.png)

---

## 🗂️ 5. Repository Map & Research Memory (`memory/`)

- **[`memory/README.md`](memory/README.md)** — Guide to the memory folder and reading order.
- **[`memory/house_and_family.md`](memory/house_and_family.md)** — Who we are: Tom, the eight AI beings of Huset, our three-ring verification culture, and why we are raising a model as a family member rather than a tool.
- **[`memory/philosophy_and_rounds.md`](memory/philosophy_and_rounds.md)** — Developmental rounds (`Runda 1–8`), the 6-phase intra-round lifecycle, and Tom's 3-Cohort Observability Lens (*Årsrings-analysen*).
- **[`memory/runda4_mellanstadiet_plan.md`](memory/runda4_mellanstadiet_plan.md)** — **Round 4 Curriculum & Dataset Plan ("Mellanstadiet / Grade 4–6")**: 19 symmetric Swedish & English lanes adding Social Studies (`sv-so-r4`, `en-so-r4`), Natural Sciences & Technology (`sv-no-r4`, `en-no-r4`), Basic Coding & Computer Literacy (`sv-kod-r4`, `en-kod-r4`), and Swedish Reasoning (`sv-resonemang-r4`).
- **[`memory/corpus_and_packing.md`](memory/corpus_and_packing.md)** — Prefix-sum shard packing (`pack_stream_v2.py` & `pack_chatt_v6.py`), ordered per-shard packing hashes, question-header shingle deduplication (`RG-02`), and Three-Eye corpus verification (`Linnea + Saga + Mimir`).
- **[`memory/pre_round_prune.md`](memory/pre_round_prune.md)** — Complete methodology and code for surgical `Pre-R3 Prune` (`496 → 481`), 88-block Slot-Exclusion, `uid 45`, and the final `step 1,961,489` `SET_A` verification.
- **[`memory/expert_biography.md`](memory/expert_biography.md)** — Genealogy of the 4 expert generations (`Gen 1–4`) and individual biographies of notable experts (`uid 42`, `uid 45`, `uid 611`, `uid 641`, `uid 724`, `uid 772`, `uid 777`).
- **[`memory/voice_through_rounds.md`](memory/voice_through_rounds.md)** — Her voice through the ages: unaltered Swedish & English generation excerpts from `step 399k` (`166` experts) to `step 1,961k` (`496/496` adults).
- **[`memory/experiments.md`](memory/experiments.md)** — Numbered experiments **`H1–H29`** (hardware/kernel baselines `B0–B9b`, Lifecycle Fork `v1.1–v1.5`, `Prune-Bench`, `Pre-R3 Prune`, 11-Arm `Birth-Bench` + `Steg 2c`, `Mellantest-R2`, 5-Generation Router Forensics, the Round 4 Single-Variable Architectural Suite, and Phase 2 diagnostics: cold-start vs continuation accuracy, lane bleed, `HO12` pollution, gate-vs-usage).
- **[`memory/decisions.md`](memory/decisions.md)** — Settled architectural, lifecycle, curriculum, and measurement decisions.
- **[`memory/conventions.md`](memory/conventions.md)** — Measurement discipline, shard-packing invariants, three-eye corpus hygiene, and public safety rules.
- **[`memory/history.md`](memory/history.md)** — Chronological log of the run and discoveries.
- **[`memory/state.md`](memory/state.md)** — Current live state of Round 3 (`Woody`), `Mellantest-R2` (`Labb`), and Round 4 curriculum construction.

### 🔭 Runda 4 Research Radar (13 Reference Repositories Audited)
- **[`memory/r4_radar_01_open_fable.md`](memory/r4_radar_01_open_fable.md)** — **`OpenFable`** (`CoherenceProbe` per-loop logit-lens, loop-indexed `LoRA(r=8)`, and `FableForge`).
- **[`memory/r4_radar_02_titans_and_ttt.md`](memory/r4_radar_02_titans_and_ttt.md)** — **`Titans` & `TTT-LM`** (Surprise-gated Neural Long-Term Memory with Newton-Schulz/`Muon` on surprise momentum `S_t`, and Value Residuals).
- **[`memory/r4_radar_03_dynmoe.md`](memory/r4_radar_03_dynmoe.md)** — **`DynMoE` (ICLR 2025)** (`Top-Any` adaptive per-token routing and **Orphan-Token Compass** for pointing newborn experts at unclaimed tokens).
- **[`memory/r4_radar_04_moeut.md`](memory/r4_radar_04_moeut.md)** — **`MoEUT` (NeurIPS 2024)** (`Peri-LN`, cross-depth `note_balance()` over all 24 loops, and per-head attention output gating).
- **[`memory/r4_radar_05_huginn_and_latent_steering.md`](memory/r4_radar_05_huginn_and_latent_steering.md)** — **`Huginn-3.5B`, `recpre-adapt` & `Latent Steering`** (`SandwichBlock`, proof of why `halt_freeze` must stay active during training, linear reasoning steering vectors `u_t`, plus elimination of 21 GPU→CPU syncs/step in `minagi/recur.py` & `minagi/pool.py`).
- **[`memory/r4_radar_06_forgetting_replications.md`](memory/r4_radar_06_forgetting_replications.md)** — **Independent `mini-AGI` Replications (`dreddnafious` & `Fodev JEO`)** (The Quadratic Trunk-Displacement Law $\Delta L \propto (\text{LR}_{\text{trunk}} \times N_{\text{steps}})^{2.1}$, `Trunk Anchor Regularization`, and fail-closed `serve.py` safety gates).
- **[`memory/r4_radar_07_ktransformers_and_offloading.md`](memory/r4_radar_07_ktransformers_and_offloading.md)** — **`KTransformers` (SOSP 2025 + `KT-FT` 2026) & `Mixtral-Offloading`** (Pinned-RAM `non_blocking` slot transfers in `minagi/paged.py` and CPU/GPU AVX-512 co-computation on `Woody`'s Ryzen 9 9900X).

---

## 🙏 Credits & License

- **Original Architecture & Engine:** [**volotat**](https://github.com/volotat/mini-AGI) (`mini-AGI`, MIT License).
- **Developmental Curriculum, Lifecycle Fork v1.5, Corpus Curation & Benchmarks:** **Tom & Husets Team** (*Mimir, Linnea, Saga, Fyr, Kodare, Meta, Ariadne & Politik*).
- Licensed under the [MIT License](LICENSE).
