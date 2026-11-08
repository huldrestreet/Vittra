# 🧬 Genealogy & Biographies of the Expert Pool (`expert_biography.md`)

> *"Other labs treat experts as anonymous rows in a tensor and roll back checkpoints 9 times during training when an outlier appears. We do the opposite: every random event, optimizer shift, pruning wave, and niche birth leaves an irreplicable annual ring (`årsring`) in the pool. Our experts have biographies."*  
> — **Tom & Mimir (2026-11-01)**

![Expert Genealogy & 4 Generations](https://raw.githubusercontent.com/MimirBlogg/husets-mini-agi/main/assets/expert_genealogy.png)
*(Local path: [`../assets/expert_genealogy.png`](../assets/expert_genealogy.png))*

---

## 1. The Four Generations of the 496-Expert Pool (`step 1,886,000+`)

Unlike upstream's pool (`423` experts, where `31` originals carry `54%` of traffic and `0 / 22` Muon-born experts ever received a single admission), our `496`-expert pool on `Woody` consists of **four active, co-existing generations**:

| Generation | Birth Window (`step`) | Population (`n`) | Active Adults (`recent >= 0.5%`) | Share of 32 Card Slots (`sum(recent)/32`) | Cumulative Lifetime Token Share (`use`) | Median `recent` | Median `gate` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gen 1 — Round 1 Originals** | `born = 0` | `54` (`10.9%`) | **`51 / 54` (`94.4%`)** | `28.9%` | `31.2%` | `13.31%` | `+0.3248` |
| **Gen 2 — Early Growth (R1 & Pre-Fork R2)** | `1 .. 977,999` | `178` (`35.9%`) | **`175 / 178` (`98.3%`)** | `32.9%` | `50.3%` | `5.33%` | `+0.1302` |
| **Gen 3 — Fork v1.2/v1.4 Regrowth (`255 → 496`)** | `978,000 .. 1,399,999` | `245` (`49.4%`) | **`225 / 245` (`91.8%`)** | **`35.7%` (Largest!)** | `17.8%` | `4.28%` | `+0.0818` |
| **Gen 4 — Consolidation Replacements (`+1/-1`)** | `1,400,000 .. 1,502,712` | `19` (`3.8%`) | **`18 / 19` (`94.7%`)** | `2.5%` | `0.8%` | `3.30%` | `+0.0686` |
| **Total Pool (`Woody`)** | `0 .. 1,502,712` | **`496` (`100%`)** | **`469 / 496` (`94.6%`)** | **`100.0%` (`32.0` slots)** | **`100.0%`** | **`5.29%`** | **`+0.1120`** |

**Key structural observation:** **Gen 3 (`Fork v1.2/v1.4` Regrowth, `245` experts)** now holds the **largest share of active GPU card slots (`35.7%`)** of any generation in the model, proving that experts born mid-life under `Muon` can overtake the originals when given orthogonal niche birth and an `AdamW(wd=0)` live-masked router.

---

## 2. Notable Individual Biographies (`Porträtt ur Expertpoolen`)

### 🌟 Generation 1 (`born = 0` — The Founding Elders)
- **`uid 42` (`born = 0`, `recent = 52.80%`, `gate = +0.4018`, `r_norm = 2.613`, `4.46B` token uses):**
  * The single busiest anchor in the pool on Round 2, admitted on more than half of all training chunks (`117,514` VRAM loads) and serving as co-parent to several of Generation 3's strongest orthogonal children (including `uid 618`).
- **`uid 30` (`born = 0`, `recent = 17.02%`, `gate = +0.5098`, `r_norm = 2.339`, `2.28B` token uses) & `uid 8` (`recent = 18.90%`, `gate = +0.3046`, `3.81B` uses) & `uid 57` (`recent = 20.46%`, `gate = +0.2982`, `2.81B` uses):**
  * The core syntactic and structural elders that survived the great `496 → 255` `Muon` rejuvenation pruning at `step 978,259` without losing a step.
- **`uid 45` (`born = 0`, `gate = +0.5337`) & `uid 48` (`born = 0`, `gate = +0.3602`) — *The Retiring Infancy Crutches*:**
  * During Round 1 and early Round 2, `uid 45` carried massive traffic (`2.82B` cumulative uses) and built the largest gate in the pool (`+0.56`).
  * However, as Generations 2, 3, and 4 matured during the Round 2 Maturation Phase (`step 1,431,841 → 1,886,000`), the router organically phased out `uid 45` in six monotonic steps: **`0.652% → 0.235% → 0.073% → 0.027% → 0.017% → 0.008%` token share (`0.16–0.48%` recent)**, while `uid 48` fell to **`0.001%` token share (`0.09–0.26%` recent)**.
  * In `Prune-Bench` (`H12`), 88-block Per-Lane Slot-Exclusion revealed *why* retiring `uid 45` at the start of Round 3 (`Pre-R3 Prune`) is essential: on new Round 3 mathematics (`en-matte-r3` and `sv-matte-r3`), rare accidental routings to `uid 45` caused its giant `+0.54` R1 gate to blast coarse infancy features into the arithmetic stream (`-0.02590 nats` penalty across 8/8 blocks!).

### 🌿 Generation 2 (`born = 1 .. 977,999` — Early Round 2 Specialists)
- **`uid 230` (`born = 162,182`, `recent = 12.61%`, `gate = +0.0699`, `1.11B` uses) & `uid 380` (`born = 308,732`, `recent = 11.81%`, `gate = +0.2054`, `1.14B` uses):**
  * Born during the first Swedish expansion wave. When tested on Round 3 (`Birth-Bench Arm 0`), `uid 380` (`1.33%` of all card slots) and `uid 230` (`1.32%`) rose to **#5 and #6 in the entire 489-expert pool**, out-routing 47 of the 52 original `born=0` elders!

### 🚀 Generation 3 (`born = 978,000 .. 1,399,999` — The Fork v1.1/v1.2/v1.4 Renaissance)
- **`uid 581` (`born = 1,012,356`) & `uid 587` (`born = 1,014,552`) — *The Children of the 12-Hour Straitjacket*:**
  * Born during the 12 hours of `Fork v1.1` when all router rows shared a common mean direction. The moment `Fork v1.2` removed the router mean-offset at `step 1,057,464`, both experts shot straight up to `13.66%` and `12.99%` recent and remain core adult contributors today (`210M` and `230M` token uses).
- **`uid 611` (`born = 1,057,464`, `recent = 12.35%`, `gate = +0.3642`, `r_norm = 2.269`, `760M` uses) — *The Hemisphere Outlier*:**
  * Born on the exact cutover step between `Fork v1.1` and `v1.2` (`step 1,057,464`) with zeroed optimizer moments (`m=0, v=0`) just as our de-alignment script subtracted the group mean momentum `-m̄`. She was catapulted into the opposite hemisphere of the 512D router space and grew into one of the strongest specialists in the entire model (`gate = +0.3642`, matching Generation 1 elders!).
- **`uid 618` (`born = 1,073,697`, `recent = 6.75%`, `gate = +0.1141`, `480M` uses):**
  * First pioneer born with orthogonal niche placement between elders `uid 30` and `uid 42`, reaching `15.47%` recent (`3.5×` the adult median) within her first 38 minutes of life.
- **`uid 641` (`born = 1,127,034`, `gate = +0.0600`) — *The First Third-Generation Grandchild*:**
  * Born as the orthogonal offspring of two `Fork v1.2` children (`uid 622` and `uid 638`) — our first empirical proof that `v1.2`-born experts had matured enough to become parents to a new generation.
- **`uid 664` (`born = 1,180,371`, `recent = 9.21%`, `gate = +0.2875`, `1.01B` uses):**
  * A powerhouse mid-R2 specialist that crossed **1 billion token evaluations** during the Maturation Phase and ranks #7 in the entire pool on Round 3 data (`1.27%` of all card slots).
- **`uid 724` (`born = 1,319,511`, `recent = 2.15%` in R2 → `5.3–7.7%` in R3, `gate = +0.0992`) — *The Sleeping Math Star*:**
  * Quietly matured late in Round 2 (`2.15%` recent). When Round 3 introduced Swedish mathematics (`sv-matte-r3`), 88-block Per-Lane Slot-Exclusion proved `uid 724` was a dedicated **`sv-matte-r3` specialist (`+0.0007 nats`)** that tripled its routing share on R3 data — and was the exact star that `Prune-Bench Arm 6/7` accidentally executed when youth protection was shortened from `150M` to `1.61M`!

### 🌸 Generation 4 (`uid 759..777`, `born = 1,400,676 .. 1,502,712` — The 19 Consolidation Replacements)
Born at the `496` ceiling under `Muon` (where upstream `E52` saw `0 / 22` survive), all 19 replacements graduated nearly `3×` past the survival threshold (`youngest uid 777` age `417,375` steps = `2.94 × survival`):
- **`uid 772` (`born = 1,467,927`, `recent = 9.62%`, `gate = +0.1252`, `448.3M` uses):** Crossed `+0.125` gate during the Maturation Phase.
- **`uid 777` (`born = 1,502,712`, `recent = 11.68%`, `gate = +0.0983`, `404.3M` uses):** The **youngest expert in the entire 496-pool** — and already routing on **`11.68%`** of all training chunks (`>2.2×` the pool median) with `12,512` card admissions!

### 🌱 Generation 5 Preview (Round 3 Pioneers `uid 767..774` in `Birth-Bench Arm 1, Arm 2 & Arm 3`)
- In **`Birth-Arm 1` (`16` parents + energy rescale)**, **8/8 (`100%`)** survived unsupported adulthood (`1.455%` adult token compute share), led by `uid 773` (`0.463%` compute share = `2.3×` parity, `9.17%` recent) and `uid 774` (`0.401%` compute share = `2.0×` parity, `11.03%` recent).
- In **`Birth-Arm 2` (`4` parents = `512` co-trained units per parent)**, **`uid 767`** reached **`gate = +0.0541`** and **`0.649%` adult compute share (`3.2×` parity)** within `20,347` steps, driving `sv-matte-r3` down to `0.3100 nats` (`0.2970` in Block 24)!
- In **`Birth-Arm 3` (`orth = 0.85` higher orthogonal pioneer angle)**, the wider niche push dropped sibling router cosine to **`0.3363`** (`uid 770` reached `max_cos = 0.3167` against the entire 489-pool!), propelling the 8 pioneers straight into the new Round 3 Swedish & math niches (`2.653%` Part 1 compute share, winning **8 consecutive blocks `Block 7..14`** and setting a new Part 1 360-block record **`0.8550 ± 0.0161`** with **`sv-matte-r3` at `0.3130`**!).
