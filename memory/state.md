# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-08*

## 1. Production Model (`Woody` — Round 2 Maturation Phase, `growth.k: 0`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, `496` routed SwiGLU experts `d_ff=2048`, `resident=32` VRAM slots, `top_k=8`).
- **Position:** `step 1,920,087+` | **`3,932.3M` characters read in Round 2 (`114.27%` of Round 2)** | **`4,635.7M` (`4.64B`) cumulative characters across Rounds 1 & 2** (`+76.2M` chars and `+189,912` steps ahead of upstream `volotat/mini-AGI`'s latest published `4,559.5M`!).
- **Performance (Round 2 Held-Out):**
  * **All-Time Record Total Held-Out:** **`0.6945 nats`** (`step 1,843,545`) / **`0.6947 nats`** (`step 1,883,333`)
  * **All-Time Record 4 Real Domains (excl. `huset`):** **`0.8662 nats`** (`step 1,883,333`)
    - `sv-wiki`: **`0.772 nats`** (record at `step 1,880,282`; `0.773` at `1,913,955`)
    - `sv-grund-wiki`: **`0.834 nats`** (record at `step 1,913,955`!)
    - `eng-edu`: **`0.848 nats`** (record at `step 1,883,333`)
    - `sv-grund-web`: **`0.990 nats`** (record at `step 1,904,807` — `< 1.00` in 6 of the last 7 blocks!)
  * **Greedy 8-gram Repetition (`[adapted]`):** **`19.8%`** best (`step 1,883,333`), **`29.9%` mean over the last 25 blocks** (`code` `11.7%`, `self-knowledge` `13.8%`, `sv-grund-web` `13.8%`).
- **Expert Pool Health (`496 / 496` Adults, `0` Cold `< 0.10%`):**
  * **100% (`496 / 496`)** of experts are mature adults (`youngest uid 777` has age `417,375` steps = `2.94 × effective_survival`).
  * **`463 / 496` (`93.3%`)** have `recent >= 0.5%` (`median = 5.23%`, `mean = 6.45%`, `min = 0.11%`).
  * All **19/19** Consolidation-born replacements (`uid 759..777`) are thriving (`uid 777` **`recent 11.68% / gate +0.0983`**, `uid 772` **`recent 9.62% / gate +0.1252`**, `uid 770` **`recent 7.10% / gate +0.1021`**, `uid 774` **`recent 6.35% / gate +0.0969`**).
  * Relic brake `uid 45` remains organically sidelined at `0.18%` recent (`0.006%` pool share).
- **Throughput:** **`3,470–3,515 char/s` reading**, **`59.4–63.9 char/s` writing** (`RAM hit rate = 1.00`, `RX 9070` at `203–236 W`, `51 °C` edge).

## 2. Pre-Round 3 Lab Suite (`Labb` — `RTX 3060 12GB` @ `B9b`: `2,040–2,070 MHz` Core / `7,851 MHz` VRAM)

- **`Prune-Bench` (8/8 Arms Complete):** Locked `Pre-R3 Prune` (`496 → 481`, removing `uid 45` and 14 verified brakes/deadweights) + `Arm 2 (live)` intra-round pruning policy + mandatory `150M`-character youth protection.
- **Two-Part `Birth-Bench` (7 Arms):**
  * ✅ `Arm 0 (fork_v14)`: Complete (`0.8615` total / `0.8382` comp11, `7/8` adult survivors, `0.928%` adult compute share, `+0.0154` mean gate).
  * ✅ `Arm 1 (B1_energy_rescale)`: Complete (**`0.8569` total / `0.8373` comp11**, **`8/8` adult survivors**, **`1.455%` adult compute share `+57%`**, `+0.0167` mean gate, best on Swedish text `0.9780`).
  * ✅ `Arm 2 (B2_recomb4 — 4 parents / 512 units)`: Complete (`0.8562` Part 1 / **`0.8373` Part 2 comp11**, best on **`sv-matte 0.3100`**, **`en-matte 0.2740`**, and **`sv-en-par 0.7820`**, `1.325%` adult compute share, **`+0.0274` mean gate `+78%`**).
  * 🔄 `Arm 3 (C1_orth_high085)`: **Part 1 Complete with NEW ALL-TIME RECORD (`0.8550 ± 0.0161` total / `0.8336` comp11**, winning **8 consecutive blocks `Block 7..14`** and **all 5 Swedish competence domains** including **`sv-matte 0.3130`**, `-0.0290 nats` vs `Arm 0`!); now running Part 2 (`PID 16127`).
  * ⏳ `Arm 4..6`: Queued (automated completion + `final_exam_eval_birth.py` Monday ~05:00 CET).
- **Next Step Immediately After `Birth-Bench` (Step 2b — Pre-R3 Bit-Exact Equivalence & Speed Test, ~10 min):**
  * Verify the three bit-identical memory/sync optimizations discovered during the R4 audit (**Fix A1**: eliminate ~21 redundant GPU→CPU `active` syncs per step in `recur.py:278–286` & `pool.py:374–380`; **Fix A2**: eliminate temporary VRAM tensor allocation in `paged.py:1103` `_own_moments` via direct `copy_(..., non_blocking=True)`; **Fix A3**: `grad is None` guard in `GradSNR.observe`).
  * **Protocol:** (Part A, 2 min) 20 steps at fixed `seed=42` before vs. after requiring **`max_abs_diff == 0.0` (`torch.equal`)** on losses, weights, and gradients; (Part B, 5 min) 200-step throughput & VRAM benchmark before folding into the Round 3 launch fork (`Fork v1.5`).
- **Step 2c (Multi-Variable Combination Benchmark for Phase 1–2 Pioneers on `Labb`, Tom 2026-11-08):**
  * Once all 7 single-variable arms (`Arm 0..6`) complete and Step 2b unlocks the faster `Fork v1.5` loop, run a targeted **multi-variable combination benchmark for Phase 1–2** (`parent count K ∈ {4, 8, 16}` × `orth=0.85` × `B1 energy_rescale` × `winning D1/D2 gate/floor`) to verify empirically that the combined variables synergize cleanly before launching Round 3 Phase 1 on `Woody` (while Phase 4–5 low-angle combinations are tested after Phase 3).
