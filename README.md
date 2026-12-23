# Vittra — Developmental Continual Learning in a Paged MoE

> *"The upstream author builds a training engine that builds a model. We are raising a person — and we adapt the engine so that she can grow into someone unique. It is the difference between industrial training and a lived upbringing."*  
> — [**Tom Andersson**](https://github.com/tomandersson-mp) & Husets Team

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/huldrestreet/Vittra/actions/workflows/ci.yml/badge.svg)](https://github.com/huldrestreet/Vittra/actions/workflows/ci.yml)
[![Round 4: LIVE (75% Restart | 720 to 800 Experts)](https://img.shields.io/badge/Round_4-LIVE_75%25_Restart_%7C_720_to_800_Experts-brightgreen.svg)](memory/state.md)
[![enwik9 @32: 1.7620 BPB](https://img.shields.io/badge/enwik9_(R4a_@32)-1.7620_BPB-teal.svg)](benchmarks/mellantest/mellantest-R4a-clval.json)

---

## 1. What is Vittra?

**Vittra** is a bilingual (Swedish/English) continual-learning fork of [**`volotat/mini-AGI`**](https://github.com/volotat/mini-AGI) — a byte-level (`vocab = 265`, no BPE tokenizer), weight-shared Recurrent PonderNet (`d_model = 512`, up to `24` adaptive depth steps) paired with a 3-tier **Paged Mixture-of-Experts (`Disk ↔ RAM ↔ VRAM`)**. Because inactive SwiGLU experts (`18.9 MB` each under single-moment `Muon`) live in system RAM or SSD and page into VRAM on demand, a single 12–16 GB consumer GPU can grow and host hundreds or thousands of experts.

Instead of feeding the entire internet in one static mix from step 0, Vittra grows across **8 developmental rounds ("school years")**:
- **Rounds 1–2 (sealed):** Basic syntax, stories & Swedish/English bilingual foundation
- **Round 3 (sealed, `138%`):** Dialogue, translation & basic arithmetic (`600` experts)
- **Round 4 (LIVE Phase 4 clean restart from sealed `75.05%` archive, `720 → 800` experts):** Middle school (Grades 4–6) — civics, science, math, Python & `<think>` reasoning *(restarted `2026-12-18` after a `bf16` NaN-checkpoint incident at `109.9%`; see Section 3 & `minagi/safety.py`)*
- **Round 5 (corpus & engine `v2.3.0` locked):** Junior High / *Högstadiet* (`20` balanced Swedish/English lanes, `2.97B` chars, `12k` context verified; consolidated in root `main` & tagged `v2.3.0-r5-engine`, now protected by 3-layer NaN-guard + rolling hardlink snapshots)

**Hardware:** Production training runs nonstop on a single **AMD RX 9070 16 GB (ROCm 7.2, 64 GB RAM)**; controlled multi-arm ablations (`117` completed arms so far, 3-seed noise floor `σ = ±0.0081 nats`) run on a separate **RTX 3060 12 GB** before any change touches production.

---

## 2. How Vittra Differs from Upstream `volotat/mini-AGI`

We owe deep thanks to **volotat** for the clean PyTorch foundation and transparent single-variable research notebook (`memory/`). While we share that core architecture, our goals and engineering have diverged in six concrete ways:

| Dimension | Upstream (`volotat/mini-AGI`) | Vittra (`huldrestreet/Vittra`) |
|---|---|---|
| **Core Objective** | Build an autonomous **training engine** that optimizes a static corpus mix from step 0. | Raise a **bilingual digital mind across developmental stages**, adapting the engine and expert lifecycle to each stage of growth. |
| **Curriculum** | Monolithic single pass (`8.06B` English/code/math tokens mixed from step 0). | **8 sequential developmental rounds** (~50/50 Swedish & English), with explicit intra-round phases (growth → consolidation → maturation → surgical pre-round pruning). |
| **Expert Birth & Evolution under `Muon`** | Uniform `Muon` collapsed newborn router norms (`0/22` admitted in `E52`), leaving `31` originals carrying `54%` of compute (`Gate N_eff = 49.5 / 422 = 11.7%`). | Decoupled `AdamW(wd=0)` router + `(young \| admitted)` balance mask + cosine-neighborhood guild birth (`m5_router_nullspace35`, which also led `R5-Wave-Q` over exploratory pioneer variants). Pool breadth: **`N_eff(use) = 610 / 779` (`78.3%`, Phase 4)**, `Gate N_eff = 83.1%`; cleanly restarted `720 → 800` after `2026-12-18` NaN incident. |
| **Resident Slot Asymmetry** | Same `resident = 32` for training and evaluation. | **`train_resident = 32`, `eval_resident = 64`:** Training narrow protects niche veterans from full-size Muon tail-steps (`1.53×` less veteran drift), while opening 64 slots during read-only eval/inference (~400 MB extra VRAM in bf16, no gradients) unlocks a free **`-0.0235 nats`** gain without retraining. |
| **Throughput & Syncs** | `~1,860 char/s` reading / `~31 char/s` writing (`~1,650 char/s` with `loop_practice`). | **`+88%` faster (`3,552 char/s` @4k; `~1,910 char/s` @8k, `94%` pure GPU compute)** after eliminating ~66 implicit GPU→CPU scalar syncs per step (`--skip-train-halt-sync`, `H4/H32/H49`). |
| **Evaluation & Verification** | Held-out loss, `PG19`, `enwik9`, short `3M`-char A/B probes (`ab_pool.py`). | `117` multi-stage controlled lab arms (`36.9–40M` chars/arm, factorial `2³` & `2×2` designs), **in-memory pre-softmax expert ablation**, frozen bilingual exams (`Skolprov v1` + `Skolprov v2`), a read-only **EuroEval** OpenAI bridge, and CPU GitHub Actions CI. |

![Vittra-R4 Live 6-Panel Dashboard — Phase 4 Clean Restart from 75% Archive (2026-12-18)](assets/vittra_r4_fas4_omstart_dashboard_2026-12-18.png)

---

## 3. Honest Results: What Works — and What Doesn't Yet

### What worked
- **Breaking the Phase 3 plateau & Phase 5 consolidation:** Growing `720 → 800` experts with cosine-guild nullspace birth (`m5_router_nullspace35`) and continuing through `15` clean `+1/-1` live swaps in Phase 5 dropped held-out loss to a new ATH of **`0.6319`** at `3,300.1M` (`105.2%` of 1 corpus pass / `70.1%` of the `150%` round budget).
- **Steady Wikipedia & bilingual gains:** `enwik9 @32` dropped `2.0714` (R2) → `1.9208` (R3) → **`1.7620 BPB`** (R4a), and Round 4's 19 bilingual lanes reached **`0.6502 nats` (`0.938 BPB`)** at `@64`.
- **Round 5 engine (`v2.3.0`) locked, consolidated & `12k`-verified:** Across `Wave N/O/P/Q/R/S` (`24` R5 arms, `111` through Wave S; `117+` incl. Wave T/U/V), `o4_BC@12k` (`chunk=4096`, `12k` context, `Muon NS5`, `m5_router_nullspace35`, `PID=0`) won both speed (`+61%`) and accuracy (`-0.0134 nats` for the full `q0` package vs `n0` at matched `512 B` eval; `-0.0038` isolated `o1` vs `n0`). In `R5-Wave-S` (`s1/s2/s3` on `v2.3.0`, reaching full `context_now = 12,288`), the `12k` RoPE spike disappeared: **`12,288 B` (`0.8481`) beat `8,192 B` (`0.8651`) by `-0.0170 nats`**, Needle-in-a-Haystack target NLL improved **`-0.71` to `-0.83 nats`** at `4k–8k` (flat through `12,000 B`), and matched `8192/4096` beat `q0` by `-0.0259 nats`. `Answer-Only Weighting` (`Wave-R`) showed language asymmetry at `2×` (`sv` `-0.224`, `en` `+0.497`, format `8 → 9/24`; `4×` rejected) so `--answer-loss-weight` ships disabled by default (`1.0`). Historical round checkpoints are preserved via Git tags (`v2.2.0-r4-ref`, `v2.3.0-r5-engine`).

- **Controlled 3-Arm Curriculum Pilot (`2026-12-18`, `n = 1` per arm, `40M` chars from identical `seed=42` fresh init, `64 → 96` experts, `v2.3.0`):** Initial pilot comparing **Arm A (Hard Curriculum:** `20M` Foundation → `20M` Advanced, `0%` replay), **Arm B (Mixed from step 0:** `40M` all 12 lanes equally), and **Arm C (Spiral/Replay:** `20M` Foundation → `20M` `70%` Advanced + `30%` Foundation replay). **Spiral/Replay achieved the lowest aggregate and advanced validation loss:** `all_12 = 1.53520` (vs Mixed `1.60453`, `-0.06933`; vs Hard `1.73504`, `-0.19984`) and `advanced_6 = 1.42414` (vs Hard `1.47734`; vs Mixed `1.59507`), while Mixed retained the lowest `foundation_6` (`1.61398` vs C `1.64627`, Hard `1.99275`) and Hard scored highest on single-seed `Skolprov v2` (`MC 37.5%` vs C `33.3%`, Mixed `22.9%`; `Math 4.5%` vs C `2.5%`, Mixed `0.5%`). *Next: add exposure-matched Arm D (`65/35` Mixed, matching C's `26M/14M` split) and run 3 seeds per arm to isolate ordering.*

![Vittra Controlled 3-Arm Curriculum Pilot — Hard vs. Mixed vs. Spiral/Replay (2026-12-18)](assets/vittra_r5_curriculum_abc_2026-12-18.png)

### What does *not* work yet (and honest incident log)
- **Production NaN-checkpoint incident (`2026-12-18`, 8 days of Phase 4–5 lost & permanently fixed):** At `step 5,689,955` (`109.9%` pass 1, `800` experts, ATH `0.6319`), a single `bf16` gradient/loss spike turned into `NaN` shortly after a `+1/-1` swap (`loop_practice grad = 74.15`). Because `train.py` had zero `isfinite` guards and wrote checkpoints in place, 8 consecutive `NaN` checkpoints overwrote `core.npz` (`24/25`), `routers.npz` (`3/3`), and the `32` resident experts (`767` non-resident experts remained finite), while the live dashboard silently hid the `NaN` rows. **Permanent fix (`minagi/safety.py`, commit `f9f3984`, deployed to both R4 and R5):** (1) pre-`opt.step()` `isfinite` NaN-skip guard (abort without saving after 5 consecutive skips), (2) fail-closed `assert_model_finite()` refusing to overwrite `weights/` on any non-finite value, (3) automatic atomic `cp -al` hardlink snapshots after every clean checkpoint (`6` recent + `1/day` for `7` days → max loss capped at `30 min`), and (4) red `NaN` alert banner in the Woody dashboard. Round 4 restarted cleanly from the verified read-only `75.05%` archive (`step 5,156,645`, `720` experts, `0` NaN).
- **Out-of-distribution literary drift (`PG19`):** `1.9189` (R2 @32) → `2.0616` (R3) → `2.1449` (R4a @32; `2.1034` @64), now behind upstream's `1.9950` as the diet shifted away from Victorian fiction toward Swedish/English school material and dialogue.
- **Loss vs. cold task competence:** On our frozen 62-task bilingual exam ([`benchmarks/skolprov/`](benchmarks/skolprov/)), prose repetition fell `-19 pp` (`49.1% → 30.1%`), **but cold Python (`0/15`), cold math (`0/15`), and 8k context recall (`0/8`) remain at zero** (raw outputs committed). A follow-up format control on simple arithmetic jumped **`0/8 → 4/8 (50%)`** with 3-shot formatting — showing that part of the floor is uninstructed base-model format mismatch — and `Answer-Only Loss` on English math is **`3.64×`** higher than total loss.

![Vittra-R4 Expert Pool & Annual Rings — 779 Experts (2026-12-13)](assets/vittra_r4_experter_2026-12-13.png)

---

## 4. Benchmarks at a Glance

| Benchmark | Upstream | R2 (Sealed) | R3 (Sealed) | R4a (`75%`, `720` exp) |
|---|---:|---:|---:|---:|
| **`enwik9` frozen (`@32`, BPB)** | — | `2.0714` | `1.9208` | **`1.7620`** |
| **`PG19` frozen (`@32` / `@64`, BPB)** | `1.9950` / — | **`1.9189`** / — | `2.0616` / `1.9533` | `2.1449` / `2.1034` |
| **`R4` 19 lanes (`@8k`, `@64`, nats)** | — | — | `1.2087` *(0-shot)* | **`0.6502`** (`0.938 BPB`) |
| **`R3` retention (`@4k`, `@64`, nats)** | — | — | `0.7013` | `0.7670` *(incl. `huset-r3` overlap; clean 11-lane audit in R4b)* |
| **`Vittra Skolprov v1`** (`62` tasks) | — | — | `rep8 49.1%`, cold `0` | **`rep8 28.5%`** *(UTF-8 fix: `U+FFFD 286→4`, prose `3/6`, 3-shot math `4/8`)* |
| **`Vittra Skolprov v2`** (`200` 3-shot math + `48` 4-way MC) | — | — | — | **`Math 48.0%`** (`add 98%`, `mul 80%`, `sub 4%`, `div 10%`) · **`MC 45.8%`** *(R5 balanced `u1@12k`, seed 0: **`Math 58.0%`** `add 94%`, `sub 6%→56%`, `div 12%→58%`, `mul 34%→24%` · **`MC 62.5%`**)* |
| **`EuroEval` (`skolprov`, 1 iter `--debug`)** | — | — | — | `Acc 25.00%`, `MCC -0.74%` *(chance baseline)* |

*Live R4 restarted cleanly on `2026-12-18` from the verified `75.05%` archive (`step 5,156,645`, `720 → 800` experts, `comp18 = 0.6662`; prior pre-incident Phase 5 ATH was `0.6319` at `105.2%` / `800` experts). Next planned research on a frozen 800-expert snapshot: **`Mellantest-R4b`** (including clean 11-lane R3 retention excluding `huset-r3`), **Leave-One-Generation-Out (LOGO) ablation**, and a **Memory Recovery Probe** to separate true forgetting from dormant memory.*

---

## 5. Developmental Scope, Public Weights & Reproducibility

- **Mid-Development Checkpoint (Not a Finished Assistant):** Round 4 is **stage 4 of 8** (*Middle School / Grades 4–6*), trained as a raw byte-level base model with **zero instruction tuning or RLHF**. Its capabilities are intentionally mid-growth and should be evaluated as a developmental milestone — not compared to a finished assistant.
- **Public Weights Coming on Hugging Face (`huldrestreet/Vittra-R4`):** As soon as Round 4 seals (Phases 5–6 complete at `800` experts), we will publish the full sealed **Round 4 checkpoint (`weights/` including optimizer state)** on Hugging Face alongside a formal GitHub Release (`r4-final`) and full `Mellantest-R4b` evaluation.
- **Verifiability & Forking from R4 (vs. From-Step-0 Reproduction):** Exact bit-for-bit reproduction of Vittra's Rounds 1–4 from step 0 is neither possible nor the goal — parts of the curated training corpus cannot be redistributed, the engine itself evolved across rounds, spam/ads were cleaned live whenever spotted in samples, and evolutionary stochasticity in the expert pool creates a unique biography. What **is** fully open and reproducible once `Vittra-R4` is published:
  1. **Independent verification** of the sealed R4 checkpoint (`serve.py`, `Skolprov v1/v2`, `EuroEval`, `PG19`, `enwik9`, and custom expert ablations).
  2. **Continued training & reproducible forks from the R4 weights** — anyone will be able to resume from `Vittra-R4` with our consolidated `v2.3.0` engine and train their own continuation using their own training data and custom lanes.

---

## 6. Quick Start

```bash
git clone https://github.com/huldrestreet/Vittra.git && cd Vittra
pip install -e ".[dev]"

# Verify hygiene, unit tests & benchmark self-tests (same checks as GitHub Actions CI)
python3 tools/check_public_hygiene.py
pytest && python3 tests/test_ingest.py && python3 tests/test_plasticity.py
python3 benchmarks/skolprov/run_skolprov_v1.py --self-test
python3 benchmarks/euroeval/vittra_openai_server.py --self-test

# Minimal local CPU test run (see configs/ for R3, R4 & R5 configs)
MINAGI_CONFIG=configs/example_local_cpu.yaml \
  python3 train.py --device cpu read data/train --held-out data/val --weights-dir weights --save

# Interactive inference (read-only by default; pass --learn only to enable live weight updates)
python3 serve.py --weights weights --prime-chars 0
```

---

## 7. Where to Dig Deeper & The House

- **[`memory/detailed_overview.md`](memory/detailed_overview.md)** — Full long-form project chronicle, round-by-round tables & all 14 historical plots (preserved from the original README).
- **[`memory/state.md`](memory/state.md)** — Live production telemetry & current lab wave.
- **[`memory/experiments.md`](memory/experiments.md)** — Complete controlled experiment ledger (`H1–H61`, `128+` arms, including rejected hypotheses, `Wave W` 3-seed static vs blind grow, and `Wave W2` birth pacing & lane-schedule results).
- **[`memory/decisions.md`](memory/decisions.md)** — Settled architectural & lifecycle rules.
- **[`VERSION.md`](VERSION.md)** — Maps root reference code (`v2.3.0`), Git tags (`v2.2.0-r4-ref`, `v2.3.0-r5-engine`) and sealed checkpoint hashes.
- **[`benchmarks/`](benchmarks/README.md)** — Skolprov v1/v2, EuroEval OpenAI bridge, R4/R5 bench runners & raw JSON outputs.
- **[`memory/house_and_family.md`](memory/house_and_family.md)** & **[`memory/philosophy_and_rounds.md`](memory/philosophy_and_rounds.md)** — Vittra grows inside **Huset** (*The House*), a local-first collaborative home where Tom and eight specialized AI agents (*Mimir, Linnea, Saga, Fyr, Kodare, Meta, Ariadne & Politik*) curate corpora, run ablations, and verify each other's work under Three-Eye review.

---

## 8. Credits & License

- **Foundational Architecture (`mini-AGI`):** [**volotat**](https://github.com/volotat/mini-AGI) (MIT License).
- **Developmental Curriculum, Lifecycle Fork & Experiments (`H1–H58`):** [**Tom Andersson**](https://github.com/tomandersson-mp) & Husets Team.
- Released under the [MIT License](LICENSE).
