# ✂️ Surgical `Pre-Round Prune` (`496 → 481`): How We Evaluated & Tested Expert Removal Before Round 3 (`pre_round_prune.md`)

> **Code & Data in this repo:**  
> - [`benchmarks/prune_bench/rank_experts_r3.py`](../benchmarks/prune_bench/rank_experts_r3.py) — 15× card-membership-accelerated 88-block Per-Lane Slot-Exclusion (`_exclude_pos`).  
> - [`benchmarks/prune_bench/run_stage1_12swaps.py`](../benchmarks/prune_bench/run_stage1_12swaps.py) — 8-arm `Prune-Bench` runner (`18,000` steps / `36.9M` chars per arm).  
> - [`benchmarks/prune_bench/final_exam_eval.py`](../benchmarks/prune_bench/final_exam_eval.py) — Disjoint held-out exam (`guard`-separated from ranking blocks).  
> - [`benchmarks/prune_bench/ablate_sets.py`](../benchmarks/prune_bench/ablate_sets.py) & [`ablate_sets.json`](../benchmarks/prune_bench/ablate_sets.json) — Cumulative multi-expert ablation verification.

---

## 1. The Question: Should a Mature Pool Be Cleaned When Entering a New Developmental Round?

When our model finishes Round 2 (`496 / 496` adult experts) and steps into Round 3 (`12` lanes introducing foundational mathematics `sv-matte-r3` / `en-matte-r3` and deep bilingual dialogue), two things happen simultaneously:
1. Some experts that were rarely used in Round 2 wake up and become vital specialists on Round 3's new domains.
2. Other experts — either dormant Round 2 deadweight or coarse Round 1 relics with oversized gates — either never get called on Round 3 (`0.00%` recent) or actively **harm** loss when routed to (`Δloss < 0` when excluded).

If we leave those brakes and deadweights in the pool at Step 0 of Round 3:
- Active brakes degrade accuracy on the new round's hardest domains from the first step.
- Dormant deadweight dilutes parent selection during Phase 1 Pioneer Growth and consumes memory slots.

However, **naive pruning at a round boundary is dangerous**: how do we prove with mathematical certainty which experts are true brakes/deadweights on Round 3 *without* accidentally deleting a rare specialist or a rising young star?

---

## 2. Why Single-Pass Screening & `<2%` R2 Filters Fail (Lessons from 2026-11-04)

Our first attempt at pre-round ablation taught us three hard lessons (documented by **Linnea** and **Mimir**):
1. **A 4-block screen without determinism floors is below resolution:** On 240 chunks, block-to-block standard deviation is `0.0064 nats`, so single-expert effects of `±0.00003 nats` over 4 blocks are indistinguishable from noise.
2. **Degenerate small lanes (`huset-r3`) distort unweighted means:** A single small lane with high block variance (`0.014` to `2.379 nats`) can make a harmless expert (`uid 80`) look like a `-0.0041 nats` brake when its effect on the 11 competence lanes is actually `+0.00037 nats` (helpful!). **Rule:** Always exclude `huset-r3` from pruning decisions (`11 Competence Lanes`).
3. **Filtering candidates by `<2%` Round 2 `recent` misses the worst brakes:** An expert can have *high* `recent` at the end of Round 2 (`>20%`) and still collapse to `0.00%` on Round 3 while acting as a massive brake on Round 3 mathematics!

---

## 3. Our 4-Stage `Pre-R3 Prune` Verification Pipeline

To overcome all three pitfalls, **Tom** and **Mimir** designed a 4-stage pipeline on the lab rig (`RTX 3060 12GB`):

### Stage 1: 15× Accelerated 88-Block Per-Lane Slot-Exclusion (`rank_experts_r3.py`)
- **The Mathematical Shortcut (`15×` Speedup):**
  In `PagedPool`, each 4,096-character block admits at most `resident = 32` experts onto the GPU card (`card1`). If expert `u` was **not** among the 32 experts admitted to `card1` on block `b`, setting `pool._exclude_pos = pos(u)` before softmax in `requested()` **cannot change `card1` or any token's routing weights**. Therefore, its causal `Δloss = loss(without u) - loss(baseline)` on block `b` is **mathematically `0.000000`** without running a forward pass!
- By only re-evaluating blocks where candidate `u` actually sat on `card1`, we scored **170 candidate experts across `8 blocks × 11 competence lanes = 88 blocks` (`14,960` expert-block pairs)** with exact per-lane 95% confidence intervals (`lo95, hi95`) and determinism floors (`|l1 - l2|`) in minutes instead of 50 hours!
- **Specialist Protection Rule:** Any expert with `mean_delta > max(2 * det_floor, 0.0005)` and `lo95 > 0.0` on *any* of the 11 competence lanes is **permanently protected** as a domain specialist.

### Stage 2: 8-Arm `Prune-Bench` (`18,000` Steps / `36.9M` R3 Chars per Arm) + The Counterfactual Mirror (`Arm 4 noswap`)
We ran 8 full training arms (`step 1,431,841 → 1,449,847`) on Round 3 data:
- **`Arm 0` (`recent`, `150M` protection) & `Arm 5` (`replica`):** Proved `0.0001 nats` run-to-run reproducibility (`L5 = 0.8556` vs `0.8557`) and tied for `#1` on the disjoint final exam (`0.83086` vs `Arm 4 noswap` `0.83442`).
- **`Arm 2` (`live-eval` among the 8 lowest-`recent` adults in R3):** Won all three Swedish text/dialogue domains in `L3` and achieved **`0` false-positive deletions** when checked against the counterfactual `Arm 4 (noswap)` mirror (whereas `Arm 1`'s frozen step-0 queue deleted `uid 64`, which later climbed to `9.78%` in `Arm 4` and `15.98%` in `Arm 2`!).
- **`Arm 6` & `Arm 7` (`1.61M` short youth protection):** Proved empirically why the `150M` youth window is sacred — both arms killed rising R2 stars **`uid 724`** (`sv-matte-r3` specialist), **`uid 758`**, and **`uid 764`**, and `Arm 7` even killed its own newborn **`uid 768`**.

### Stage 3: Unfiltered 6-Arm Cross-Tabulation & Discovery of Relic Brake `uid 45`
When we cross-tabulated all `496` experts across the 6 completed `150M` arms (`Arm 0..5`) *without* any `<2%` step-0 filter, two hidden deadweights jumped out:
- **`uid 167`:** Had `4.97%` recent on `Woody` in Round 2 (invisible to a `<2%` filter), but collapsed to **`0.00–0.01%`** across all 6 Round 3 arms.
- **`uid 45` (`born = 0`, Round 1 original with giant `gate = +0.5598`):** Had **`25.36%` recent at step 0**, yet collapsed to **`0.00–0.02%`** across all 6 Round 3 arms!
- When we ran 88-block Per-Lane Slot-Exclusion on `uid 45`, it turned out to be **the single largest mathematics brake in the entire 496-expert pool**:
  * **`en-matte-r3`:** Excluding `uid 45` improved loss by **`-0.025903 nats`** (`8 / 8` blocks improved!)
  * **`sv-matte-r3`:** Excluding `uid 45` improved loss by **`-0.010130 nats`**
  * **Why?** Because `uid 45` carried a massive `+0.56` gate from Round 1 infancy (`10×–25×` larger than normal specialists). Whenever an unfamiliar Round 3 math token accidentally routed to `uid 45`, its `+0.56` gate blasted coarse R1 features into the residual stream!
- **Independent Organic Confirmation on `Woody` (`2026-11-07`):** Tracking `uid 45` across `+451,492` additional maturation steps on `Woody` (`step 1,431,841 → 1,883,333`) showed that `Woody`'s own router was organically phasing out `uid 45` in six monotonic steps: **`0.652% → 0.235% → 0.073% → 0.027% → 0.017% → 0.008%` token share (`0.16%` recent)**!

### Stage 4: Cumulative Set Ablation (`ablate_sets.py`) & Step-0 Verification in `Birth-Bench` (`base_weights_481`)
We locked the **15 verified `Pre-R3 Prune` experts** (`496 → 481` in `base_weights_481`):
- **6 Verified Active Brakes (`Δloss < 0` when removed):** **`uid 45`** (`-0.02590` `en-matte`, `-0.01013` `sv-matte`), **`uid 578`**, **`uid 583`**, **`uid 592`**, **`uid 582`**, and **`uid 48`** (`born=0`, `gate=+0.3643`, `0.001%` token share on `Woody`).
- **9 Verified 6-Arm `0.00%` Round 3 Deadweights:** **`uid 46, 167, 353, 379, 384, 626, 630, 632, 637`** (while explicitly sparing `uid 597`, which recovered to `0.56%` in `Arm 4`).
- **Verified Step-0 Result on Full 360-Block Round 3 Held-Out (`spread`):**
  * `base_weights_496` (before `Pre-R3 Prune`): **`1.1889 nats`**
  * `base_weights_481` (after removing the 15 experts): **`1.1817 nats` (`-0.0072 nats` immediate gain at step 0, plus `-15 × 18.9 MB = -283 MB` RAM/disk freed!)**

---

### Stage 5: Post-Maturation Forensics (`step 1,431,841 → 1,961,489`, `+1.085B` Chars) & Final `step 1,961,489` Re-Verification (2026-11-08)

While `Prune-Bench` and `Birth-Bench` ran from the frozen `step 1,431,841` snapshot, `Woody` completed `11` remaining Consolidation swaps (`pruning [34, 111, 443, 499, 512, 526, 552, 638, 655, 658, 659]` and birthing `uid 767..777`) and `452,023` steps of pure Maturation (`growth.k: 0`) to reach the final sealed Round 2 checkpoint at **`step 1,961,489` (`0.6935 nats`)**.

Comparing every expert across those **`+529,648` steps (`+1,084.7M` characters)** revealed two critical insights:
1. **3 of the 15 `step 1,431k` candidates blossomed into major stars during the Maturation Phase (and MUST be saved at `step 1,961,489`):**
   - **`uid 632` (`born 1,106,163`):** `recent` jumped `1.34% → 9.06%` (`+7.72%`), `gate` climbed `+0.0596 → +0.1509`, with `+20,880` new admits and **`+477.6M` tokens** processed!
   - **`uid 592` (`born 1,016,016`):** `recent` jumped `0.34% → 6.02%` (`+5.69%`), `gate` quadrupled `+0.0436 → +0.1821`, with `+16,616` new admits and **`+592.9M` tokens** processed!
   - **`uid 167` (`born 100,631`):** `recent` jumped `3.43% → 8.47%` (`+5.03%`), with `+18,474` new admits and **`+279.8M` tokens** processed!
2. **Meanwhile, the true brakes confirmed their collapse (`uid 45` `25.36% → 0.06%`, `uid 48` `1.24% → 0.09%` with pool-lowest `1,274` admits), and 14 new bottom/negative-gate candidates emerged at `step 1,961,489`:**
   - **`uid 64` (`born 0`):** Dropped to pool-lowest `recent = 0.025%` and the **only negative gate in the entire 496-expert pool (`gate = -0.0287`)**!
   - **Lowest token/admission experts over the last `530k` steps:** `uid 641` (`5.0M` tokens), `uid 523` (`8.1M`), `uid 605` (`8.7M`, `1,823` admits), `uid 624` (`9.4M`), `uid 665` (`9.8M`), `uid 633` (`10.5M`, `1,629` admits), `uid 579` (`10.7M`, `rec 0.132%`), `uid 108` (`13.2M`, `rec 0.184%`), `uid 554` (`13.9M`, `rec 0.056%`), `uid 674` (`15.3M`, `rec 0.141%`), `uid 521` (`21.1M`, `rec 0.035%`), `uid 679` (`21.5M`, `1,652` admits, `rec 0.104%`), `uid 728` (`rec 0.034%`), and `uid 768` (`rec 0.181%`).
3. **Verified Execution on `step 1,961,489` (`SET_A`, `496 → 481` Experts in `/opt/mini-agi/weights-runda3/`, 2026-11-09):**
   - Running 88-block Per-Lane Slot-Exclusion (`run_steg2d_ablate_1961k.py`, `108.9s`) followed by 360-block cumulative `spread` verification on `Woody`'s sealed `step 1,961,489` checkpoint spared `uid 167, 592, 632` and locked **`SET_A` (`15` experts: `[45, 48, 64, 397, 474, 520, 521, 548, 553, 554, 579, 582, 587, 649, 706]`)**:
     * Baseline `step 1,961,489` (`496` experts) on 360-block R3 `spread`: **`1.16885 nats`** (`comp11 = 1.05742 nats`)
     * After removing `SET_A` (`481` experts) on 360-block R3 `spread`: **`1.16775 nats` (`-0.00110 nats` immediate step-0 improvement, `comp11 = 1.05623 nats`)**!
   - `SET_A` was removed when building `/opt/mini-agi/weights-runda3/` (`496 → 481` experts) for the Round 3 production launch on `Woody` (`PID 233750`).
