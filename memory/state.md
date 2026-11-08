# 📍 Current Model & Project State (`state.md`)

*Last updated: 2026-11-08*

## 1. Production Model (`Woody` — Round 2 Maturation Phase, `growth.k: 0`)

- **Architecture:** Byte-level (`vocab_size=265`) Recurrent PonderNet + Paged Mixture-of-Experts (`d_model=512`, `n_head=8`, `2` dense prelude blocks `d_ff=1408`, `1` weight-shared recurrent block up to `24` steps with mean `12.8`, `496` routed SwiGLU experts `d_ff=2048`, `resident=32` VRAM slots, `top_k=8`).
- **Position:** `step 1,883,333+` | **`3,857.1M` characters read in Round 2 (`112.08%` of Round 2)** | `~4.56B` cumulative characters across Rounds 1 & 2.
- **Performance (Round 2 Held-Out):**
  * **All-Time Record Total Held-Out:** **`0.6945 nats`** (`step 1,843,545`) / **`0.6947 nats`** (`step 1,883,333`)
  * **All-Time Record 4 Real Domains (excl. `huset`):** **`0.8662 nats`** (`step 1,883,333`)
    - `sv-wiki`: **`0.772 nats`** (record at `step 1,880,282`; `0.776` at `1,883,333`)
    - `sv-grund-wiki`: **`0.838 nats`** (record; `0.849` at `1,883,333`)
    - `eng-edu`: **`0.848 nats`** (record; `0.849` at `1,883,333`)
    - `sv-grund-web`: **`0.991 nats`** (record at `step 1,883,333`)
  * **Greedy 8-gram Repetition (`[adapted]`):** **`19.8%`** at `step 1,883,333` (`31.0%` mean over 25 blocks; `code` `11.6%`, `sv-grund-web` `13.7%`).
- **Expert Pool Health (`496 / 496` Adults):**
  * **100% (`496 / 496`)** of experts are mature adults (`youngest uid 777` has age `380,621` steps = `2.68 × effective_survival`).
  * **`463 / 496` (`93.3%`)** have `recent >= 0.5%` (`median = 5.29%`, `mean = 6.45%`).
  * All **19/19** Consolidation-born replacements (`uid 759..777`) are thriving (`uid 772` `recent 6.78% / gate +0.1058`, `uid 777` `recent 9.57% / gate +0.0834`, `uid 774` `recent 8.80% / gate +0.0869`).
- **Throughput:** **`3,470–3,515 char/s` reading**, **`59.4–63.9 char/s` writing** (`RAM hit rate = 1.00`, `RX 9070` at `224–251 W`, `50–53 °C` edge).

## 2. Pre-Round 3 Lab Suite (`Labb` — `RTX 3060 12GB` @ `B9b`: `2,070 MHz` Core / `7,851 MHz` VRAM)

- **`Prune-Bench` (8/8 Arms Complete):** Locked `Pre-R3 Prune` (`496 → 481`, removing `uid 45` and 14 verified brakes/deadweights) + `Arm 2 (live)` intra-round pruning policy + mandatory `150M`-character youth protection.
- **Two-Part `Birth-Bench` (7 Arms):**
  * ✅ `Arm 0 (fork_v14)`: Complete (`0.8615` total / `0.8382` comp11, `7/8` adult survivors, `0.928%` adult compute share, `+0.0154` mean gate).
  * ✅ `Arm 1 (B1_energy_rescale)`: Complete (**`0.8569` total / `0.8373` comp11**, **`8/8` adult survivors**, **`1.455%` adult compute share `+57%`**, `+0.0167` mean gate, best on Swedish text `0.9780`).
  * ✅ `Arm 2 (B2_recomb4 — 4 parents / 512 units)`: Complete (**`0.8562` Part 1 / `0.8373` Part 2 comp11**, best on **`sv-matte 0.3100`**, **`en-matte 0.2740`**, and **`sv-en-par 0.7820`**, `1.325%` adult compute share, **`+0.0274` mean gate `+78%`**).
  * 🔄 `Arm 3 (C1_orth_high085)`: Running Part 1 (`0.9109` mean in Blocks 3–5, #1 ahead of `Arm 2` `0.9211`!).
  * ⏳ `Arm 4..6`: Queued (automated completion + `final_exam_eval_birth.py` Monday ~05:00 CET).
- **Next Step Immediately After `Birth-Bench` (Step 2b — Pre-R3 Bit-Exact Equivalence & Speed Test, ~10 min):**
  * Verify the three bit-identical memory/sync optimizations discovered during the R4 audit (**Fix A1**: eliminate ~21 redundant GPU→CPU `active` syncs per step in `recur.py:278–286` & `pool.py:374–380`; **Fix A2**: eliminate temporary VRAM tensor allocation in `paged.py:1103` `_own_moments` via direct `copy_(..., non_blocking=True)`; **Fix A3**: `grad is None` guard in `GradSNR.observe`).
  * **Protocol:** (Part A, 2 min) 20 steps at fixed `seed=42` before vs. after requiring **`max_abs_diff == 0.0` (`torch.equal`)** on losses, weights, and gradients; (Part B, 5 min) 200-step throughput & VRAM benchmark before folding into the Round 3 launch fork (`Fork v1.5`).
