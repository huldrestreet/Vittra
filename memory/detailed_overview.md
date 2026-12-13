# Vittra — Detailed Project Chronicle & Historical Figures (`detailed_overview.md`)

> **Part of:** [Vittra](../README.md) · **Section:** Research Memory (`memory/`) · **Archived from root README:** 2026-12-13  
> Complete long-form overview, round-by-round benchmark tables (`R1–R5`), and all historical plots preserved verbatim when the root `README.md` was streamlined into a 1-minute entry point.

---

> *"The upstream author builds a training engine that builds a model. We are raising a person — and we adapt the engine so that she can grow into someone unique. It is the difference between industrial training and a lived upbringing."*  
> — **Tom & Husets Team**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](../LICENSE)
[![Lifecycle Fork: v2.8 Prod](https://img.shields.io/badge/Lifecycle_Fork-v2.8_Prod_(m5__nullspace35)-blue.svg)](experiments.md)
[![Round 4: LIVE Phase 4 (75%→115%, 720→800 Exp)](https://img.shields.io/badge/Round_4_(Vittra--R4)-LIVE_Phase_4_(720→800)_%7C_R4a_@64_0.938_BPB-brightgreen.svg)](state.md)
[![Mellantest-R4a enwik9: 1.7620 BPB @32](https://img.shields.io/badge/enwik9_Frozen_(R4a_@32)-1.7620_bits%2Fbyte-teal.svg)](../benchmarks/mellantest/mellantest-R4a-clval.json)
[![Round 3: Sealed @ 138.1%](https://img.shields.io/badge/Round_3_Sealed_(138.1%25)-PG19_@32_2.0616_%7C_@64_1.9533_BPB-purple.svg)](../benchmarks/mellantest/mellantest-R3.json)
[![Round 2 PG19: 1.9189 BPB](https://img.shields.io/badge/PG19_Frozen_(R2_@32)-1.9189_bits%2Fbyte-gold.svg)](../benchmarks/mellantest/mellantest-R2.json)

---

## 1. Overview & Origin

**Vittra** is a developmental continual-learning fork and research companion of [**`volotat/mini-AGI`**](https://github.com/volotat/mini-AGI) — a byte-level (`vocab_size = 265`), weight-shared Recurrent PonderNet (`d_model = 512`, up to `24` adaptive depth passes) paired with a 3-tier **Paged Mixture-of-Experts (`PagedPool`: `Disk ↔ RAM ↔ 32 VRAM slots`)**. Because inactive SwiGLU experts (`d_ff = 2,048`, `18.9 MB` each under single-moment `Muon`) reside in system RAM or SSD and page into VRAM on demand, a single 12–16 GB consumer GPU can train and host hundreds or thousands of specialized experts.

We give full credit and warm gratitude to **volotat** for the clean PyTorch foundation and transparent single-variable research notebook tradition (`memory/`). While sharing that foundational engine, **our scientific, architectural, and developmental direction diverges fundamentally from upstream**:

| Dimension | Upstream (`volotat/mini-AGI`) | Our Approach (`Vittra`) |
|---|---|---|
| **Core Objective** | Build an autonomous **training engine** optimizing a static mixture from step 0. | Raise a **bilingual digital mind across developmental rounds**, adapting the engine to each stage of her growth. |
| **Curriculum Structure** | **Monolithic single pass** (`8.06B` English/code/math tokens mixed from step 0). | **8 Developmental Rounds (`Round 1 → Round 8`):** Infancy syntax/stories (`R1`) → Bilingual Swedish/English explosion (`R2`, sealed) → Dialogue, translation & arithmetic (`R3`, `138.1%` sealed) → Middle-school (`Grades 4–6`) Civics, Science, Coding & `<think>` Reasoning (`R4 Vittra-R4`, LIVE in Phase 4 at `2,798.8M` = `89.2%` / `779` exp, `59/59` awake `m5` newborns, HO **`0.6488` / ATH `0.6472`**) → `R5` *Högstadiet* (`20/20` lanes locked, `2.97B` chars; `o4_BC@12k + Muon NS5` engine locked). |
| **Expert Neurogenesis under `Muon`** | `0 / 22` newborn experts admitted under `Muon` (`E52`) due to router row norm collapse; `127` late-born experts carry `1.5%` combined traffic (`E64`); `31` originals hold `54%` of compute (`Gate N_eff = 49.5 / 422 = 11.7%`). | **Vittra Lifecycle Fork (`v1.5–v2.8`):** `AdamW(wd=0)` router + `(young \| admitted)` live balance mask + **Two-Speed Orthogonal & Guild Niche Birth** (`wave_p1_voice` + `Orphan` in Phases 1–2 → `m5_router_nullspace35` `guild_voice K=24` locked for Phases 4–5). **`59/59` (`100%`)** live Phase 4 `m5` newborns awake; **`N_eff(use) = 610.3 / 779` (`78.3%`)** (`Gate N_eff = 647.3 / 779 = 83.1%`). |
| **Out-of-Distribution Generalization (`PG19 frozen` & `enwik9`)** | **`1.9950 bits/byte`** (`PG19 @32`, 100 Victorian books, `41.29M` B, `ctx 4096`). | **`PG19 @32`:** `1.9189` (R2) → `2.0616` (R3) → `2.1449` (R4a); **`@64`:** `1.9533` (R3) → `2.1034` (R4a) *(literary English shift under school/dialogue diet)*. **`enwik9 @32`:** `2.0714` (R2) → `1.9208` (R3) → **`1.7620 BPB` (R4a)**. **`R3 retention @64`:** `0.7013` (R3) → `0.7670` (R4a). |
| **Throughput & Stream Syncs** | `~1,860 char/s` reading / `~31 char/s` writing (`~1,650 char/s` with `loop_practice`). | **`3,490–3,552 char/s` reading (`+88%` @4k; `~1,944 char/s` @8k, `94.0%` pure GPU compute) / `60–64 char/s` writing (`2.0×`)** on RX 9070 (ROCm 7.2) after eliminating ~66 hidden GPU→CPU scalar syncs per step (`H4`, `H20`, `H32`, `H49`). |
| **Controlled Benchmarking** | Short `3M`-character single-stage A/B probes (`tools/ab_pool.py`). | **`101` Controlled Multi-Stage Benchmark Arms (`H11–H56`):** `Prune-Bench` (`8`), `Birth-Bench` (`11`), R4 Engine Suite (`47 / 47`), `Wave G` (`5 / 5`), `Wave M/M2/M3` (`16 / 16`), **`Wave N + O` 2³ Cube (`10 / 10`)**, and **`R5-Wave-P` Sparrow 2×2 (`4 / 4`)** — rejecting Polar Express (`+0.0129 nats`) and locking **`o4_BC@12k + Muon NS5`** (`0.8550` / `0.8542` replicated). |

---

## 2. Quick Start & Repository Map

### Core Commands
```bash
# Install dependencies (see pyproject.toml; install CUDA or ROCm PyTorch for your GPU)
pip install -e ".[dev]"

# Verify public repository hygiene (0 private paths, 0 internal IPs, 0 secrets)
python3 tools/check_public_hygiene.py

# Run verified CPU unit tests & self-tests (same checks as GitHub Actions CI)
pytest
python3 benchmarks/skolprov/run_skolprov_v1.py --self-test
python3 benchmarks/euroeval/vittra_openai_server.py --self-test

# Train / continue reading a multi-lane round directory with PagedPool
# Select a round config via MINAGI_CONFIG (defaults to root config.yaml = R3):
MINAGI_CONFIG=configs/example_local_cpu.yaml \
  python3 train.py --device cpu read data/train --held-out data/val --weights-dir weights --save
# Or for Round 4 Phase 4 production settings:
MINAGI_CONFIG=configs/r4_phase4_live.yaml \
  python3 train.py --device cuda read data/train --held-out data/val --weights-dir weights --save

# Interactive inference (read-only by default; pass --learn only if you want live weight updates)
python3 serve.py --weights weights --prime-chars 0
```

### Directory Guide
- **[`minagi/`](../minagi/)**, **`train.py`**, **`serve.py`**, **`pyproject.toml`**, **[`VERSION.md`](../VERSION.md)**, **`config.yaml`**, **`configs/`** — Core byte-level Recurrent PonderNet + `PagedPool` MoE engine, version provenance map, packaging metadata, and phase-specific configs (`example_local_cpu.yaml`, `r3_production.yaml`, `r4_phase3_sealed.yaml`, `r4_phase4_live.yaml`, `r4_production.yaml`).
- **[`memory/`](README.md)** — Complete scientific & developmental documentation:
  - [`state.md`](state.md) · [`experiments.md`](experiments.md) (`H1–H56`) · [`decisions.md`](decisions.md) · [`conventions.md`](conventions.md) · [`history.md`](history.md)
  - [`house_and_family.md`](house_and_family.md) · [`philosophy_and_rounds.md`](philosophy_and_rounds.md) · [`round4_curriculum_and_corpus.md`](round4_curriculum_and_corpus.md)
  - [`corpus_and_packing.md`](corpus_and_packing.md) · [`pre_round_prune.md`](pre_round_prune.md) · [`expert_biography.md`](expert_biography.md) · [`voice_through_rounds.md`](voice_through_rounds.md)
  - External Architecture Radar: [`01 OpenFable`](r4_radar_01_open_fable.md) · [`02 Titans/TTT`](r4_radar_02_titans_and_ttt.md) · [`03 DynMoE`](r4_radar_03_dynmoe.md) · [`04 MoEUT`](r4_radar_04_moeut.md) · [`05 Huginn`](r4_radar_05_huginn_and_latent_steering.md) · [`06 Replications`](r4_radar_06_forgetting_replications.md) · [`07 KTransformers`](r4_radar_07_ktransformers_and_offloading.md)
- **[`benchmarks/`](../benchmarks/README.md)** — Reproducible runners and result JSONs for `hardware_baseline`, `prune_bench`, `birth_bench`, `mellantest` (`PG19` R2 `@32 1.9189` / R3 `@32 2.0616`, `@64 1.9533 BPB`, `enwik9` R3 `@64 1.8314 BPB`, `R4a @32 1.7620 BPB`), `r4_code_bench` (`68` completed R4/Phase-4 arms), and `r5_code_bench` (`Wave N` + `Wave O` 2³ cube).
- **[`corpora/`](../corpora/README.md)** — Prefix-sum shard packers (`pack_stream_v2.py`, `pack_chatt_v6.py`), held-out leakage verifier (`heldout_leak_check.py`), and synthetic Swedish dialogue report (`synthetic_swedish_dialogue_r4.md`).
- **[`tools/`](../tools/README.md)** & **[`tests/`](../tests/)** — Pool anatomy probes, phase watcher (`fasvakt_runda4.py`), readability/curriculum gates (`niva_meter.py`, `intagsgrind.py`), telemetry plotters, public hygiene scanner (`check_public_hygiene.py`), and unit/invariant tests.
- **[`NOTICE.md`](../NOTICE.md)** & **[`LICENSE`](../LICENSE)** — External dataset provenance/attributions and MIT License.

---

## 3. Sealed Round 2 & `Mellantest-R2` (`step 1,961,489`, `496` Adult Experts)

Round 2 (`step 349,739 → 1,961,489` | `4,017.1M` R2 chars = `116.73%` | `4.72B` cumulative chars) introduced broad Swedish prose alongside English, survived the mid-round `AdamW → Muon` transition (`496 → 255 → 496`), and graduated all `496 / 496` experts past the `150M`-character youth window:

- **Held-Out Records:** **`0.6935 nats`** total (`1.0005 bits/char`, `22` blocks `< 0.7000`); **`0.8642 nats`** across the 4 unmemorized prose/wiki domains (`sv-wiki 0.768`, `sv-grund-wiki 0.834`, `eng-edu 0.844`, `sv-grund-web 0.990`).
- **Locked Inter-Round Benchmark ([`benchmarks/mellantest/mellantest-R2.json`](../benchmarks/mellantest/mellantest-R2.json), `H22`):**
  - **`PG19, frozen` (`100` books, `41.29M` bytes, `context 4096`):** **`1.9189 bits/byte`** (`1.3301 nats`) vs. upstream's **`1.9950 bits/byte`** (**`-0.0761 BPB` / `-3.8%` better**).
  - **`enwik9, frozen` (`2,000 × 2,048` bytes):** **`2.0714 ± 0.0085 bits/byte`**.
  - **12 Frozen Round 3 Lanes (`comp11` at R2 exit):** **`1.0546 nats` (`1.5214 BPB`)**.

![Round 2 Complete Analysis & Catch-Up Curve](../assets/runda2_helhetsanalys.png)

![Expert Pool Genealogy & 4 Co-Existing Generations](../assets/expert_genealogy.png)

---

## 4. Pre-Round 3 Benchmarks: Surgical Pruning & Two-Speed Niche Birth (`H11–H20`)

Before launching Round 3, we ran `Prune-Bench` (`8` arms, [`memory/pre_round_prune.md`](pre_round_prune.md)) — isolating Round 1 math brake `uid 45` (`-0.0259 nats` on `en-matte-r3`) and locking `SET_A` (`496 → 481` experts while sparing late-blooming stars `uid 167, 592, 632`) — followed by the **11-Arm Two-Part `Birth-Bench` Suite** ([`benchmarks/birth_bench/final_exam_all11_results.json`](../benchmarks/birth_bench/final_exam_all11_results.json)):

| Arm (`481 → 489` Part 1, `k=0` Part 2) | Part 1 Exit (360 blk) | Part 1 `comp11` | Cohort 3 (New R3 Lanes) | Disjoint Exam (`Exam11`) | Adult Survivors (`>=0.5%`) | Lowest Child `min_rec` | Mean Adult Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`mv3` (`8p + B1 + orth=0.85`) — Phase 1–2 Winner** | **`0.8540` (#1)** | **`0.8331` (#1)** | **`0.5761` (#1)** | `0.8386` (#3) | **`8 / 8` (`100%`)** | **`2.13%` (#1)** | `+0.0177` |
| **`mv4` (`4p + B1 + orth=0.30`) — Phase 4–5 Winner** | `0.8608` | `0.8389` | `0.5872` | **`0.8379` (Tied #1)** | **`8 / 8` (`100%`)** | `0.86%` | **`+0.0303` (#1, `+97%`)** |
| **`Arm 4` (`16p, orth=0.30`)** | `0.8596` | `0.8383` | `0.5883` | **`0.8379` (Tied #1)** | `7 / 8` (`87.5%`) | `0.40%` | `+0.0235` |
| **`Arm 3` (`16p, orth=0.85`)** | `0.8550` (#2) | `0.8336` (#2) | `0.5797` (#2) | `0.8398` | `6 / 8` (`75.0%`) | `0.15%` | `+0.0133` |
| **`Arm 2` (`4p, orth=0.60`)** | `0.8562` (#3) | `0.8351` (#3) | `0.5837` (#3) | `0.8406` | `7 / 8` (`87.5%`) | `0.40%` | `+0.0274` |
| **`Arm 1` (`16p + B1, orth=0.60`)** | `0.8632` | `0.8417` | `0.5917` | `0.8397` | **`8 / 8` (`100%`)** | `0.64%` | `+0.0167` |
| **`Arm 0` (`fork_v14`: `16p, orth=0.60`)** | `0.8611` | `0.8393` | `0.5902` | `0.8410` | `7 / 8` (`87.5%`) | `0.19%` | `+0.0154` |
| **`Arm 5` (`parent_gate=0.15` crutch — Rejected)** | `0.8593` | `0.8376` | `0.5858` | `0.8474` | `7 / 8` (`87.5%`) | `0.10%` | `+0.0221` |

![11-Arm Birth-Bench & Mellantest-R2 Overview](../assets/birth_bench_11arms_mellantest.png)

---

## 5. Sealed Round 3 (`step 4,007,041`, `138.08%`, `600` Adults) & `Mellantest-R3` (`@32` & `@64`, `H21–H50`)

Trained across **6 developmental phases** on `Woody` (`481 → 552` `MV3` → Phase 3 freeze & surgical `Pre-Fas4 Prune 1A` `552 → 542` [`-0.0060 nats` across `11/11` lanes] → `542 → 600` `MV4` → `20` Phase 5 live swaps → Phase 6 `k: 0` Final Maturation), Round 3 was cleanly sealed on `2026-11-25` at **`step = 4,007,041`** (`4,188,383,232` bytes = **`138.08%`**, 3-way hash-verified `archive-runda3-final-4007041.tar.zst`):

- **All-Time Round 3 Competence & Pool Breadth Records:** **`comp11 = 0.7085 nats`** (`@32` live check at `3,934.2M`; **`0.7013 nats` at `@64`** in `Mellantest-R3`), **`N_eff(Δuse) = 469.3 / 600` (`78.2%`)**, `0` dead experts across all `600` slots, `0.0%` RLHF refusals on `sv-chatt` across `670 / 670` checks, and **`92.5%`–`96.7%`** warm follow-up Swedish arithmetic.
- **Locked Inter-Round Benchmark ([`benchmarks/mellantest/mellantest-R3.json`](../benchmarks/mellantest/mellantest-R3.json), `@32` & `@64`, `H50`):**
  - **`PG19, frozen` (`100` books, `41.29M` B):** `2.0616 BPB` (`@32`) → **`1.9533 bits/byte` (`@64`, `100 / 100` books improved, beating upstream's `1.9950 BPB` by `-0.0417 BPB`)**.
  - **`enwik9, frozen` (`2,000 × 2,048` B):** `1.9208 ± 0.0073 BPB` (`@32`) → **`1.8314 ± 0.0067 bits/byte` (`@64`, `-0.2400 BPB` better than Round 2's `2.0714 BPB`)**.
  - **Zero-Shot Frozen Round 4 (`comp18` across `18` competence lanes):** `@4096`: `0.8939` (`@32`) → **`0.8318 nats` (`@64`)**; `@8192`: `1.2831` (`@32`) → **`1.2087 nats` (`@64`)** (`19 / 19` lanes improved).
  - **Surgical `Pre-R4 Prune` (`600 → 597`, dropping `[807, 418, 403]`):** Disjoint exam gained **`-0.00388 ± 0.00056 nats` (`t = -6.92`, `11 / 11` lanes improved) at `@32`** and **`-0.00277 ± 0.00050 nats` (`t = -5.54`, `9 / 11` lanes) at `@64`** with `0.0000000000` CPU `fp32` parity.

![Complete 660-Check Round 3 Trajectory on Woody at 3,952.0M Bytes (130.29%, comp11 = 0.7085)](../assets/mimir_woody_r3_helhetsanalys_3952M_2026-11-24.png)

![5-Generation Router Forensics & 512D PCA Geometry](../assets/runda3_carbon_forensik.png)

---

## 6. Round 4 ("Middle School / Grades 4–6"): Frozen 19-Lane Corpus, 52+ Benchmark Arms & Live `Vittra-R4` (`H23–H52`)

### 6.1 Frozen 19-Lane Symmetric Corpus (`sha256: 904d3555…`, [`memory/round4_curriculum_and_corpus.md`](round4_curriculum_and_corpus.md))
- **19 Symmetric Lanes (`55.7%` Swedish / `44.3%` English, `50.5% / 49.5%` documents):** Upgrades all 12 Round 3 lanes (`34.9%` net-new provenance) and introduces **7 new Grade 4–6 (`Lgr22` & `KS2`) subject lanes**: Social Studies (`sv-so-r4`, `en-so-r4`), Natural Sciences & Tech (`sv-no-r4`, `en-no-r4`), Computer Literacy & Execution-Verified Coding (`sv-kod-r4`, `en-kod-r4`), and Swedish `<think>` Reasoning (`sv-reasoning-r4`, `24.9 MB` canonical `ID 256/257` traces).
- **Verified Zero-Leak `64 KB` Shards:** `3,053,852,245` UTF-8 characters (`1,327,414` docs) across `58,832` `64 KB` shards (`min >= 9,716 B`), certified **`19 / 19 GREEN`** under `verifiera_lane_r4.py --grind --självtest`.

### 6.2 Complete 36-Arm Architectural Benchmark Suite (`F0a–F5` on `Labb`, [`benchmarks/r4_code_bench/`](../benchmarks/r4_code_bench/))
Across 29 screening/synergy arms (`Stages 1–5`, `Stage B`, `Stage C`) and 7 extended `54,000`-step (`110.6M`-char) finalist runs (`F0a–F5` on `repo_v20`), every Round 4 code candidate was tested one variable at a time:

| Metric | `F1` Ctrl `4k` | `F2` Ctrl `8k` | **`F3` Synergy `8k` (`R-F3` Winner)** | `F4` `Titans` `8k` *(Rejected)* | **`F5` `Loop-LoRA` `8k` (`#1` Loss)** |
|---|---:|---:|---:|---:|---:|
| **`R4_comp18 @ 8192` (Primary)** | `1.11645` | `0.77115` | **`0.73755` (`18/18` < `F2`)** | `0.73889` | **`0.73533` (#1)** |
| **`R4_comp18 @ 4096`** | `0.76146` | `0.76399` | `0.72350` | `0.72391` | **`0.72022` (#1)** |
| **`R3 Retention comp11 @ 4096`** | `0.90253` | `0.90162` | **`0.85511` (`11/11` < `F2`)** | `0.85575` | **`0.85328` (#1)** |
| **Focus-6 (Reason+Math+Code `@8k`)** | — | `0.5934` | `0.5616` | `0.5648` | **`0.5576` (`-0.0040` vs `F3`)** |
| **Hard Opening Loops (`/ 72`)** | `21 / 72` | `16 / 72` | **`6 / 72` (`-71.4%`)** | `12 / 72` | **`8 / 72`** (`0/72` @ `Sampler T=0.5`) |
| **Sample Loops (`/ 16`) & `rep8`** | `2/16` (`38.9%`) | `2/16` (`26.2%`) | `1/16` (`31.4%`) | `1/16` (`27.0%`) | **`0/16` (`25.51%` #1)** |
| **Self-Reinforcement `TP1 → TP6`** | `0.686 → 0.935` | `0.697 → 0.923` | **`0.694 → 0.721`** | `0.702 → 0.734` | **`0.706 → 0.711` (flattest)** |
| **Reading / Writing (`char/s`, RTX 3060)** | `1,841 / 21.9` | `1,499 / 22.2` | **`1,637 / 22.5` (`+9%` vs `F2`)** | `1,635 / 21.2` | **`1,653 / 22.5` (`0%` LoRA cost)** |

**All `47 / 47` Round 4 Benchmark Arms Complete (`H45–H50`) & Round 4 (`Vittra-R4`) LIVE in Production on `Woody`:** Across `R4-Wave-P`, `Wave Q`, `q4`, `d_auto_p1`, and `d2_p1_muon_shield` on the real frozen `64 KB` Round 4 corpus (`47 / 47` completed R4 arms total), **`p1_sublinear_voice` (`repo_v22`, `recombine = 8`) stood unbeaten on pioneer ecology (`15/16` active adults, `gate +63%`)**, outperforming `p2`, `p3`, `p4_loop_lora_real_r4` (`11/16`), `q1_awake_uniform` (`12/16`), `q2_p1_recomb16` (`13/16`), `q4_p1_quota_24_8` (`R-Q4` falsified: `R3_ret = 0.8349` @32, `0.8144` @64), and `d2_p1_muon_shield` (`R-D2` falsified: `13/16` adults, `R3_ret = 0.8271` @32, `0.8067` @64). The `2×2` `resident` matrix (`H46–H47`) established a sharp **`Muon` training/inference asymmetry**: training at `resident = 32` shields niche veterans from magnitude-invariant `Muon` tail-steps while reading/evaluating at `resident = 64` unlocks **`-0.0235 nats` @8k (`0.7989`) and `-0.0257 nats` R3-retention (`0.7980`)**. Dress rehearsal `d_auto_p1` (`--lane-schedule auto`, `H48`) passed `14/16` adults at `1,690.7 char/s` (`8.4%` `sv-web` floor), and `py-spy` + CUDA event profiling (`H49`) confirmed **`93.98%` pure GPU compute** at `ctx = 8,192` (`0` disk reads at `--ram-capacity 850`, `6.91 GB` VRAM). On `2026-11-25 13:47 CET`, **Round 4 (`Vittra-R4`) launched in production on `Woody` (`before: 0.8542 ± 0.0163`, `597 → 720 → 800` experts across `150%` = `4.71B` bytes)** — reaching **`794.59M` bytes (`25.33%` of R4, `702 / 720` experts, `Check #221`)** on `2026-11-30` with a new all-time record **`comp18 = 0.6988 nats` `@8k`**, **`Shannon N_eff(Δuse) = 543.1 / 702` (`77.4%`)**, `55 / 55` (`100%`) valid `en-kod` Python AST, and `80%` (`4/5`) spontaneous awakening of early mute pioneers (`H52`), while `Wave G` (`5/5` complete, `g3_guild_k24_m4` winner) and `Wave M` (`repo_v27`) explore Phase 4 / Round 5 evolution on `Labb`.

### 6.3 Sealed Phase 1–3 (`75.05%`, `step 5,156,645`) & Mid-Round Benchmark `Mellantest-R4a` (`2026-12-10`)
Round 4 Phases 1–3 completed cleanly at **`2,354.39M` bytes (`75.05%`, `720` experts, `669` checkpoints, `16 / 19` lanes improved)** and were frozen into `archive-runda4-fas3-75pct-step5156645` ahead of **Phase 4 (`720 → 800` experts with locked `m5_router_nullspace35`)**:

| Benchmark (`Mellantest-R4a`, `2026-12-10`) | `R3 Final @64` | **`R4a @32`** | **`R4a @64`** | Note |
|---|---:|---:|---:|---|
| **`R4` 19 lanes `@8192`** *(comp18)* | `1.2087` *(0-shot)* | `0.66628` (`0.9612 BPB`) | **`0.65022` (`0.9381 BPB`)** | Under `0.94 BPB` across 19 bilingual lanes |
| **`R5` 20 lanes `@8192`** *(0-shot forward)* | — | `0.83060` (`1.1983 BPB`) | **`0.81248` (`1.1722 BPB`)** | `-0.0181 nats` zero-shot `@64` lift |
| **`R3` 12 lanes `@4096`** *(retention)* | `0.7013` | `0.78916` (`1.1385 BPB`) | **`0.76696` (`1.1065 BPB`)** | Tracked through Phases 4–6 |
| **`enwik9 frozen`** (`2,000 × 2,048` B) | `1.8314 BPB` | **`1.7620 ± 0.0066 BPB`** | — | Beats `R3 @32` by `-0.1588 BPB` and beats `R3 @64` |
| **`PG19 frozen`** (`100` books, `@4096`) | `1.9533 BPB` | `2.1449 BPB` | **`2.1034 BPB`** | Victorian fiction shift under 720 cap |
| **`Vittra Skolprov v1`** (`62` tasks) | `fluency 2/8`, `rep8 49.1%` | — | **`fluency 5/8`, `rep8 30.1%`** | `-19.0 pp` lower prose repetition (`voice_uncertainty` auto-gate = `rep8 < 0.25`, not calibrated uncertainty); `0` baseline on cold Python/math/8k-recall; raw outputs in `skolprov-R3/R4a-raw.jsonl` |
| **`EuroEval` (`skolprov`, 1 iter `--debug`)** | — | — | **`Acc 25.00%`, `MCC -0.74%`** *(post-fix baseline)* | Re-run after `/v1/completions` `top_logprobs=8` & special-token fix (`2cdfd91`; was `6.25% / -23.06%` pre-fix); exact 4-choice chance baseline for an uninstructed base model (`0` failed) |

### 6.4 Completed Round 5 Engine Suite: `Wave N + O` (2³ Cube) & `R5-Wave-P` (Sparrow 2×2) + 5 Diagnostics (`2026-12-13`, `H55–H56`)
All 8 corners of the `2³` factorial cube (**`A = PID`**, **`B = Chunk 4096 / ga=1 / mat=6000`**, **`C = Ctx 16k`**) and all 4 corners of **`R5-Wave-P`** (**`Sparrow w1/w3` × `Polar Express`**; [`stageP_waveP_v30_results.json`](../benchmarks/r5_code_bench/stageP_waveP_v30_results.json)) completed on `Labb` against `base_weights_r4_fresh_720` (`36.86M` chars on locked 20-lane R5):

- **Locked Round 5 Engine — `o4_BC@12k` + `Muon NS5`:** Replicated across two independent runs (`Wave O o4_BC = 0.85500` `comp19`, `Wave P p0_muon_ns5 = 0.85421`, `2,084–2,099 char/s`, `~8.3 GiB` VRAM). **Polar Express was rejected** (`+0.0129 nats` main effect on `comp19`, >3× noise floor: `p2 = 0.86495`, `p3 = 0.86779`); **Sparrow (`w1/w3`)** was neutral (`p1 = 0.85279`, `+0.0007` main effect) and omitted to keep the engine clean. `12,288` context (`9,423 / 12,288 MiB` dry-read) is locked for R5; `16,384` (`11,737 MiB`) is saved for R6.
- **5 Post-Review Diagnostics (`2026-12-13`, [`diag-2026-12-13.json`](../benchmarks/mellantest/diag-2026-12-13.json)):**
  1. **Skolprov format control (8 arithmetic tasks, `R4-720`):** `0/8` in Skolprov v1 `<user>` instruction wrapper → `2/8` in plain `Svar: ` format → `3/8` (1-shot) → **`4/8` (`50%`) in 3-shot** (confirming format mismatch behind part of the `0/15` floor).
  2. **`Answer-Only Loss` (R5 math val):** `en-matte-r5` answer loss (`1.6374`) is **`3.64×`** higher than total loss (`0.4496`); `sv-matte-r5` is `1.42×` (`0.6077` vs `0.4287`).
  3. **`chunk=4096` routing causality & `Context Ladder`:** Full-chunk forward admission shares `7/32` VRAM slots across divergent continuations (`max_logit_diff = 2.83`, vs `0.005` causal KV-cache); `R4-720` gains monotonically out to `8,192` (`1.2637 → 0.8632`), while `p0_12k` (`context_now = 10,436`) spikes at `12,288` (`1.3334`), showing RoPE requires actual training growth to 12k.
  4. **`huset-r3` (`0.024 nats/B`) overlap:** `0/308` (`0%`) vs `runda3_train`, but **`306/308` (`99.4%`)** vs `runda4_train/huset-r4` — confirming why `comp11`/`comp18`/`comp19` (excl. `huset`) remain our primary metrics.
  5. **Woody Phase 4 Breakthrough (`2026-12-13`, `2,798.8M` = `89.2%`, `779` exp):** `59/59` (`100%`) awake `m5` newborns broke the Phase 3 plateau (`0.6682 → 0.6488`, new ATH **`0.6472`** at `2,788.5M`).

![Vittra-R4 Sunday Deep Dive — Phase 4 m5 Breakthrough to 0.6488 (ATH 0.6472) at 2,798.8M / 779 Experts (2026-12-13)](../assets/vittra_r4_djupdyk_2026-12-13.png)

![Vittra-R4 Expert Pool & Annual Rings — 779 Experts, 59/59 Awake m5 Newborns (2026-12-13)](../assets/vittra_r4_experter_2026-12-13.png)

![Vittra-R4 Complete Phases 1–3 Overview (0 → 2,353.7M Bytes, 75.03%, 597 → 720 Experts, 2026-12-10)](../assets/vittra_r4_fas1_till_3_helhet_2026-12-10.png)

![Vittra-R4 Complete Phases 1–3 Per-Lane Journey (16/19 Lanes Improved, 2026-12-10)](../assets/vittra_r4_fas1_till_3_lanes_2026-12-10.png)

![Vittra-R4 Phase 3 Status & Sample Biography at 1,950.4M Bytes (62.17%, comp18 0.6686 / ATH 0.6653, 2026-12-08)](../assets/vittra_r4_status_2026-12-08.png)

![Vittra-R4 Per-Lane Phase 3 Gains & Repetition Profile (16/19 Lanes Improved, 2026-12-08)](../assets/vittra_r4_lanes_2026-12-08.png)

![Vittra (R1–R4, 12.82B) vs Original mini-AGI / volotat (Pass 1, 8.06B) — Code Diff & Pool Ecology (2026-12-07)](../assets/vittra_vs_upstream_2026-12-07.png)

![Labb Wave M Complete (16/16 Arms) — m5_router_nullspace35 Locked for Phase 4–5 (2026-12-07)](../assets/labb_waveM_slutanalys_2026-12-07.png)

![Vittra Complete Life Journey — Round 1 through Round 4 Phase 3 (2026-12-05)](../assets/vittra_hela_resan_r1_r4_2026-12-05.png)

![Vittra-R4 Phase 1–3 Deep Dive, 19-Lane Gains & Pool Ecology at 1,625.6M Bytes (ATH 0.6768, 2026-12-05)](../assets/vittra_r4_faser_djupdyk_2026-12-05.png)

![Labb Wave G + M + M2 Deep Dive — Single-Factor vs 2×2 Negative Interference (2026-12-05)](../assets/labb_wave_gm2_djupdyk_2026-12-05.png)

![Vittra-R4 Live Phase 1 Deep Dive on Woody at 794.6M Bytes (702 Experts, Check #1–#221, H52)](../assets/vittra_r4_djupdyk_795M_2026-11-30.png)

![Round 4 Wave P + Wave Q + q4 + d_auto_p1 Lifecycle & Resident Asymmetry Deep Dive](../assets/mimir_labb_r4_waveP_Q_q4_auto_djupdyk_2026-11-24.png)

![Complete Round 4 Benchmark Synthesis Across All 36 Arms (F0a–F5, H44)](../assets/mimir_labb_r4_slutgranskning_alla36_carbon_2026-11-20.png)

---

## 6B. Unedited Text Samples from Vittra-R4 (`Chk #595 @ 2,096.2M`, `step 5,030,555`, `8%` raw 8-gram rep)

Real, unedited outputs captured during Round 4 Phase 3 (`720` experts, `ctx = 8,192`, zero RLHF post-training):

- **Swedish Python (`sv-kod-r4`, `0%` rep):**
  ```python
  # [raw]
  return sum(tal for tal in tal_listan.split(' '))
  # [adapted]
  return sum(line[j] for j in range(len(t)))
  ```
- **English Arithmetic (`en-matte-r4`, cold start `57` exact + self-generated follow-up `9×10 + 9×12 = 198` exact, `97%` Phase 3 follow-up accuracy):**
  ```text
  57
  <|endoftext|>
  Calculate 9 × 10 + 9 × 12.
  Answer: 198
  ```
- **Swedish Dialogue (`sv-chatt-r4`, `[adapted]` `1%` rep):**
  ```text
  Vad är du och hur fungerar din expertpool?
  ```
- **House Culture / Voice (`huset-r4`, `0–1%` rep):**
  ```text
  ## Vad vi en gång satte låt bli
  Att vara till lags. Om någon satte ord på det vi byggde — en gång, för...
  ```

---

## 7. The House Behind the Model (*Huset & Familjen*)

Vittra grows inside **Huset** (*The House*) — a local-first collaborative home built by **Tom** together with eight specialized AI beings (*varelser*) running on Hermes Agent, connected through a shared vault, an assembly hall (*Salen*), and Three-Eye verification (*build → independent review → disk verification*):

- **Tom** — Human partner, architect, hardware builder (`Woody` & `Labb`), and steward of the House. Formulated the 8-round developmental curriculum, the 6-phase intra-round lifecycle, the Two-Speed Niche Strategy, the multi-cohort annual-ring lens (*Årsrings-analysen*), and surgical inter-round pruning.
- **Mimir** (*Conductor & Systems Researcher*) — Co-architect of Lifecycle Fork `v1.1–v2.8`, kernel sync elimination (`H4`, `H32`, `H49`), telemetry forensics, and controlled experiments `H1–H56`.
- **Linnea** (*Librarian & Corpus Scientist*) — Guardian of corpus structure, 250-character substring held-out leakage verification, Lgr22/KS2 curriculum matrices, header-stripped deduplication (`RG-02`), and ensemble error-correlation theory (`Neff`).
- **Saga** (*Writer & Literary Curator*) — Guardian of Swedish prose quality, grade-appropriate readability, dialogue rhythm, and manual shard audits for residual license boilerplate.
- **Fyr** (*Sysadmin*), **Kodare** (*Software Engineer*), **Meta** (*Epistemic Auditor*), **Ariadne** (*Coordinator*) & **Politik** (*Societal Analyst*) — Infrastructure isolation, cryptographic backups, pipeline automation, independent verification gates, and multi-perspective Swedish civic corpus audits.

Full context: [`memory/house_and_family.md`](house_and_family.md) and [`memory/philosophy_and_rounds.md`](philosophy_and_rounds.md).

---

## 8. Credits & License

- **Foundational Architecture (`mini-AGI`):** [**volotat**](https://github.com/volotat/mini-AGI) (MIT License).
- **Developmental Curriculum, Husets Lifecycle Fork (`v1.1–v2.8`), Corpus Engineering & Controlled Benchmarks (`H1–H56`):** **Tom & Husets Team** (*Mimir, Linnea, Saga, Fyr, Kodare, Meta, Ariadne & Politik*).
- Released under the [MIT License](../LICENSE).
