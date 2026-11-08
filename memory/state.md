# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-08*

## 1. Production Model (`Woody` — Round 2 OFFICIALLY COMPLETED & SEALED at `step 1,961,489`, Write-Protected `a-w`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, `496` routed SwiGLU experts `d_ff=2048`, `resident=32` VRAM slots, `top_k=8`).
- **Final Sealed Round 2 Position (`/opt/mini-agi/weights-fas1`):** **`step 1,961,489`** | **`4,017,131,520` characters read in Round 2 (`116.73%` of Round 2)** | **`4,720.5M` (`4.72B`) cumulative characters across Rounds 1 & 2** (`+161.0M` chars and `+231,314` steps ahead of upstream `volotat/mini-AGI`'s latest published `4,559.5M`!).
- **Performance (Round 2 Held-Out — `22` blocks `< 0.7000` across 897 blocks):**
  * **All-Time Record Total Held-Out:** **`0.6935 nats`** (`step 1,944,011`, `1.0005 bits/char`, perplexity `2.00`), **`0.6945 nats`** (`step 1,843,545`), and **`0.6946 nats`** (`step 1,937,927`)
  * **All-Time Record 4 Real Domains (excl. `huset`):** **`0.8642 nats`** (`step 1,944,011`) and **`0.8655 nats`** (`step 1,937,927`)
    - `sv-wiki`: **`0.768 nats`** (record at `step 1,944,011` — first time `< 0.77`!)
    - `sv-grund-wiki`: **`0.834 nats`** (record at `step 1,913,955`!)
    - `eng-edu`: **`0.844 nats`** (record at `step 1,937,927`!)
    - `sv-grund-web`: **`0.990 nats`** (record at `step 1,904,807`!)
  * **Greedy 8-gram Repetition (`[adapted]`):** **`13.5–19.8%`** best, **`23.8%`** at final sealed block (`step 1,961,489`), **`29.9%` mean over all 150 Maturation blocks**.
- **Expert Pool Health (`496 / 496` Adults, `490 / 496` >= `0.10%`):**
  * **100% (`496 / 496`)** of experts are mature adults (`youngest uid 777` has age `458,777` steps = `3.23 × effective_survival`).
  * **`456 / 496` (`91.9%`)** have `recent >= 0.5%` (`median = 5.20%`, `mean = 6.45%`).
  * All **19/19 (`100%`)** Consolidation-born replacements (`uid 759..777`) are thriving (`uid 772` **`gate +0.1458 / 498.8M uses`**, `uid 777` **`gate +0.1207 / 474.1M uses`**, `uid 774` **`gate +0.1139 / recent 8.24%`**, `uid 770` **`gate +0.1098 / recent 5.04%`**).
  * Relic brakes `uid 45` (`0.06%` recent) and `uid 48` (`0.09%` recent) organically self-retired below `0.10%` by the final step!

## 2. Pre-Round 3 Benchmark Suite (Parallel Execution on `Labb` + `Woody`)

- **`Prune-Bench` (8/8 Arms Complete on `Labb`):** Locked `Pre-R3 Prune` (`496 → 481`, removing `uid 45` and 14 verified brakes/deadweights) + `Arm 2 (live)` intra-round pruning policy + mandatory `150M`-character youth protection.
- **Two-Part `Birth-Bench` (7 Single-Variable Arms — Running in Parallel on `Labb` + `Woody`):**
  * ✅ `Arm 0 (fork_v14)`: Complete (`0.8615` total / `0.8382` comp11, `7/8` adult survivors, `0.928%` adult compute share, `+0.0154` mean gate).
  * ✅ `Arm 1 (B1_energy_rescale)`: Complete (**`0.8569` total / `0.8373` comp11**, **`8/8` adult survivors**, **`1.455%` adult compute share `+57%`**, `+0.0167` mean gate, best on Swedish text `0.9780`).
  * ✅ `Arm 2 (B2_recomb4 — 4 parents / 512 units)`: Complete (`0.8562` Part 1 / **`0.8373` Part 2 comp11**, best on **`sv-matte 0.3100`**, **`en-matte 0.2740`**, and **`sv-en-par 0.7820`**, `1.325%` adult compute share, **`+0.0274` mean gate `+78%`**).
  * ✅ `Arm 3 (C1_orth_high085)`: **Complete (`0.8550 ± 0.0161` Part 1 Record / `0.8336` comp11**, winning 8 consecutive blocks `Block 7..14` and all 5 Swedish competence domains in Part 1; in Part 2 achieved **`0.8376` mean across all 11 blocks on 11 competence domains**, `Block 21 = 0.8313`, tied #1 on **`en-matte 0.2740`**, and **lowest Part 2 `[adapted]` 8-gram repetition `35.1%`**, `-5.3 pp` below `Arm 1/2`).
  * 🔄 `Arm 4 (C2_orth_low030)`: Part 1 Complete (`0.8596 ± 0.0156`, `c11: 0.8383`, `sv-matte: 0.3540`); running Part 2 on `Labb` (`PID 18586`, done ~14:30 CET), followed by `Arm 5 (D1_parent_gate015)` on `Labb`.
  * 🔄 `Arm 6 (D2_route_floor)`: **Running in parallel on `Woody` (`PID 205736` in isolated `/opt/mini-agi/r3_birth_bench/`, `before: 1.1816 ± 0.0155`, done ~17:45 CET)**!
- **Next Step Immediately After `Birth-Bench` (Step 2b — Pre-R3 Bit-Exact Equivalence & Speed Test, ~10 min):**
  * Verify the three bit-identical memory/sync optimizations discovered during the R4 audit (**Fix A1**: eliminate ~21 redundant GPU→CPU `active` syncs per step in `recur.py:278–286` & `pool.py:374–380`; **Fix A2**: eliminate temporary VRAM tensor allocation in `paged.py:1103` `_own_moments` via direct `copy_(..., non_blocking=True)`; **Fix A3**: `grad is None` guard in `GradSNR.observe`).
  * **Protocol:** (Part A, 2 min) 20 steps at fixed `seed=42` before vs. after requiring **`max_abs_diff == 0.0` (`torch.equal`)** on losses, weights, and gradients; (Part B, 5 min) 200-step throughput & VRAM benchmark before folding into the Round 3 launch fork (`Fork v1.5`).
- **Step 2c (Multi-Variable Combination Benchmark for Phase 1–2 Pioneers on `Labb`, Tom 2026-11-08):**
  * Once all 7 single-variable arms (`Arm 0..6`) complete and Step 2b unlocks the faster `Fork v1.5` loop, run a targeted **multi-variable combination benchmark for Phase 1–2** (`parent count K ∈ {4, 8, 16}` × `orth=0.85` × `B1 energy_rescale` × `winning D1/D2 gate/floor`) to verify empirically that the combined variables synergize cleanly before launching Round 3 Phase 1 on `Woody` (while Phase 4–5 low-angle combinations are tested after Phase 3).
