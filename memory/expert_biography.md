# Genealogy & Biographies of the Expert Pool (`expert_biography.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Longitudinal ecology of the paged expert pool from `64` founding experts through the sealed `496`-expert Round 2 pool to the **`600`-expert Round 3 Phase 6 adult pool** (`N_eff(Δuse) = 463.0 / 600 = 77.2%`), including individual specialist portraits and the four `pick[0]` parent-anchor eras.

> *"Other labs treat experts as anonymous rows in a tensor and roll back checkpoints when an outlier appears. We do the opposite: every optimizer shift, pruning wave, and niche birth leaves an irreplicable annual ring (`årsring`) in the pool. Our experts have biographies."*  
> — **Tom & Mimir (`2026-11-01`)**

![Expert Pool Genealogy & 4 Generations](../assets/expert_genealogy.png)

---

## 1. Six Co-Existing Generations Across Rounds 1–3 (`496 → 600` Adult Experts)

Whereas upstream `volotat/mini-AGI` paused expert growth after seeing `0 / 22` `Muon`-born admissions (`E52`) and `31` founding experts monopolize `54%` of routing traffic (`E64`), **Husets Lifecycle Fork (`v1.2–v1.5`)** maintains a balanced multi-generational ecosystem:

### A. Snapshot 1 — Sealed Round 2 Maturation Pool (`496` Experts, `step 1,886,000+`)

| Generation | Birth Window (`step`) | Count (`n`) | Active (`>= 0.5%` rec) | Card-Slot Share | Lifetime `use` Share | Median `recent` | Median `gate` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gen 1 — Round 1 Originals** | `born = 0` | `54` (`10.9%`) | `51 / 54` (`94.4%`) | `28.9%` | `31.2%` | `13.31%` | `+0.3248` |
| **Gen 2 — Early R1/R2 (`AdamW`)** | `1 .. 977,999` | `178` (`35.9%`) | `175 / 178` (`98.3%`) | `32.9%` | `50.3%` | `5.33%` | `+0.1302` |
| **Gen 3 — Fork v1.2/v1.4 Regrowth** | `978,000 .. 1,399,999` | `245` (`49.4%`) | `225 / 245` (`91.8%`) | **`35.7%` (#1)** | `17.8%` | `4.28%` | `+0.0818` |
| **Gen 4 — R2 `+1/-1` Swaps** | `1,400,000 .. 1,502,712` | `19` (`3.8%`) | `18 / 19` (`94.7%`) | `2.5%` | `0.8%` | `3.30%` | `+0.0686` |
| **Total Round 2 Pool** | `0 .. 1,502,712` | **`496`** | **`469 / 496` (`94.6%`)** | **`100.0%`** | **`100.0%`** | **`5.29%`** | **`+0.1120`** |

### B. Snapshot 2 — Round 3 Phase 6 Adult Pool at `100.28%` (`600` Experts, `step 3,447,138`, `H43`)
Following `Pre-R3 Prune` (`496 → 481`), **Gen 5** (`+71` `MV3` pioneers + `24` Phase 2 swaps → `552`), `Pre-Fas4 Prune 1A` (`552 → 542`), and **Gen 6** (`+58` `MV4` refiners `u873..u930` + `20` Phase 5 swaps `u931..u950` → `600`):
- **All-time ecological breadth record:** **`N_eff(Δuse) = 463.0 / 600` (`77.2%` of the entire pool!)** at `2,981.8M` (`446.9 / 600` at `3,041.7M`), with `Top-31` carrying just **`19.65%`** of compute (`zero-recent = 0`, router `erank = 284.2 / 512`).
- **100% unsupported adulthood:** Every expert in the `600`-pool is `>= 260,100` steps old (`57.8×` the `4,500`-step trial window). **`542 / 600` (`90.3%`)** hold `recent >= 0.50%`, and **all `20 / 20` (`100%`) Phase 5 consolidation replacements (`u931..u950`) woke up above `0.50%` in Phase 6**.

### C. Snapshot 3 — Live Round 4 (`Vittra-R4`) Late Phase 1 Pool at `794.59M` (`702` Experts, `step 4,395,025`, `H52`)
Following sealed Round 3 (`138.08%`, `N_eff = 469.3 / 600`), surgical `Pre-R4 Prune` (`600 → 597`, dropping `[807, 418, 403]`), and **`+105` Gen 7 `wave_p1_voice` Round 4 pioneers (`u951..u1055`)**:
- **New all-time diversity & router rank records:** Cumulative Round 4 **`Shannon N_eff(Δuse) = 543.1 / 702` (`77.4%`, `Top-32 = 13.8%`)**, `45M`-window `N_eff = 513.5`, `Gate N_eff = 544.9 / 702` (vs `49.5 / 422` in mirrored upstream `Volotat/mini-AGI-undertrained`), and router **`SVD Effective Rank = 298.57 / 512`** (`0` pairs `> 0.95` out of `246,051`).
- **Four co-existing annual rings (`r = +0.579` vs sealed R3):** `R1` (`180` exp) = `36.87%` slot share (`95.0%` active) · `R2` (`263` exp) = `34.64%` (`95.1%` active) · `R3` (`154` exp) = `16.60%` (`89.6%` active) · `R4` (`105` exp) = **`11.88%` (`0.113%`/expert, already exceeding R3's per-expert mean)**.

---

## 2. Notable Individual Expert Portraits

### Generation 1 (`born = 0`) — Founding Elders, Anchors & Retiring Crutches
- **`uid 8` (`born = 0`, `30.88%` R3 `recent`, `gate +0.0782`, `6.68B` lifetime uses):** Survived both the `496 → 255` `Muon` rejuvenation and all Round 3 prunes, overtaking `u66` at Phase 5 Swap #14 (`2,354M`) to become the #1 lifetime compute anchor in the model — and co-parenting `7 / 7` (`100%`) thriving Phase 5 replacements (`u944..u950`).
- **`uid 66` (`born = 1,954`, `6.62B` lifetime uses) — *The Protected Matriarch & `seed_from` Discovery (`H37b`, `H39`, `H41`)*:** Carried heavy Round 1/2 traffic before quieting to `0.06–0.26%` `recent` in Round 3. In `H37b`, forensic code audit discovered that `pool.py:983` (`seed_from = pool.use.argmax()`) forced `u66` into `pick[0]` of every Phase 4 `MV4` birth, pulling ~8 low-`orth` children into her dormant R1 valley (motivating `Wave P`). At Phase 5 Swap #3, `protected_live` rightly spared `u66` for her residual niche contribution before cleanly retiring her at Swap #7 (`2,173.6M`).
- **`uid 45` (`gate +0.5598`) & `uid 48` (`gate +0.3643`) — *The Infancy Crutches (`H12`)*:** Built massive Round 1 gates (`10–25×` normal) before organically decaying to `<0.01%` token share in Round 2 maturation; excised in `Pre-R3 Prune` after Per-Lane Slot-Exclusion proved `uid 45` cost `+0.0259 nats` on `en-matte-r3`.

### Generations 2 & 3 (`born = 1 .. 1,399,999`) — Bilingual Specialists & Cross-Round Awakenings
- **`uid 611` (`born = 1,057,464`, `gate +0.3642`) — *The Hemisphere Outlier*:** Born on the exact cutover step between `Fork v1.1` and `v1.2` as mean-momentum subtraction catapulted her into the opposite hemisphere of `512D` router space; matured into a core syntactic pillar matching Gen 1 elders.
- **`uid 641` (`born = 1,127,034`) — *The First Third-Generation Grandchild*:** Offspring of two `Fork v1.2` children (`uid 622` & `uid 638`), proving mid-run `Muon` births mature into viable parents.
- **`uid 418` (`0.37%` in R2 → `29.39%` in R3 Phase 1) & `uid 724` (`2.15%` in R2 → `7.7%` in R3 math) & `uid 634` (`1.31%` in R3 → `17.85%` on R4 Grade 4–6 subjects, `H37a`):** Proof of **cross-round latent specialization** — quiet specialists preserved by `150M` youth protection and `protected_live` repeatedly wake up `10–79×` when a later developmental round introduces their true domain.

### Generations 5 & 6 (`uid 778..950`) — Round 3 Two-Speed Pioneers & Phase 5 Succession Stars
- **`uid 815` & `uid 854` (`Gen 5` `MV3` Pioneers, `gate +0.1039`):** Spared by `protected_live` during Phase 5 consolidation (`Swaps #2` & `#19`) despite modest global `recent`, immediately taking over `sv-wiki` and reasoning traffic as one of the pool's strongest high-gate voices (`H39`, `H43`).
- **`uid 904` (`Gen 6` Phase 4 `MV4` Refiner):** Surged to `14.18%` `recent` and `gate +0.0546` within `64.6k` steps of birth alongside active R3 parent `u739` (`H38`).
- **`uid 946` (`19.37%` `recent`) & `uid 950` (`20.88%` `recent`, born at Phase 5 Swap #20, `step 3,187,041`):** The **youngest expert in the entire `600`-expert Round 3 model** — co-parented by `u8` in the fourth `pick[0]` era and already routing on **more than one-fifth of all training chunks (`>6×` parity)** in Phase 6 (`H43`).

### Generation 7 (`uid 951..1055`) — Round 4 (`Vittra-R4`) Pioneers, `108×` Veteran Awakenings & `u973` Late Blooming (`H52`)
- **`uid 653` (`R2`, `0.06%` in R3 → `6.98%` in R4, `108×` wake-up) & `uid 171` (`R1`, `0.10% → 5.74%`, `55×` wake-up):** Semi-dormant specialists preserved across two full rounds that surged by two orders of magnitude upon encountering Grade 4–6 Civics, Science, and Coding while relieving overloaded R3 generalist `uid 316` (`59.5% → 5.6%`).
- **`uid 973` (`born = 4,089,522`, Cohort A R4 Pioneer) — *The Late-Blooming Voice Champion (`H52`)*:** Stood completely mute (`0.00%` `recent`) at the `247M` deep dive alongside `u952, u960, u964, u981`. Protected by `eff_s` (`421.9M` bytes), **four of those five (`80%`) spontaneously woke up** later in Phase 1 — and `u973` (`2.91%` `recent`, `3,088` admits) grew **`gate = +0.0885`, the single strongest output voice of all `105` Round 4 pioneers in the brain**.
