# Surgical Pre-Round & Mid-Round Expert Pruning (`pre_round_prune.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Complete methodology and empirical results for 15× card-accelerated Per-Lane Slot-Exclusion (`rank_experts_r3.py`), the 8-arm `Prune-Bench` suite (`H11–H12`), surgical `Pre-R3 Prune` (`496 → 481`, `SET_A`), and mid-Round-3 `Pre-Fas4 Prune 1A` (`552 → 542`, `-0.0060 nats` across `11 / 11` competence lanes).

> **Code & Artifacts:** [`benchmarks/prune_bench/`](../benchmarks/prune_bench/) (`rank_experts_r3.py`, `run_stage1_12swaps.py`, `final_exam_eval.py`, `ablate_sets.py`, `ablate_sets.json`).

---

## 1. Why Clean a Mature Expert Pool at Round & Phase Boundaries?

When a paged Mixture-of-Experts finishes a developmental round (such as Round 2 at `496 / 496` adult experts) and enters a new curriculum stage (Round 3 dialogue, translation, and arithmetic), two opposing dynamics occur simultaneously:
1. **Dormant specialists wake up:** Experts rarely called on Round 2 prose (`uid 724` at `2.15%`, `uid 418` at `0.37%`) surge (`3×` to `79×`) as dedicated specialists on the new round's domains.
2. **Coarse infancy relics act as active brakes:** Early Round 1 generalists carrying oversized output gates (`+0.36` to `+0.56`, `10–25×` larger than mature specialists) either drop to `0.00%` admissions or actively **degrade** held-out loss whenever an unfamiliar math or dialogue token accidentally routes to them (`Δloss < 0` when excluded).

Leaving verified brakes and zero-traffic deadweights in the pool degrades step-0 accuracy on new domains and pollutes parent selection during Pioneer Growth (`H37b`). Yet naive pruning is perilous: how do we isolate true brakes with mathematical certainty **without** executing a rare domain specialist or a late-blooming youth?

---

## 2. Three Pitfalls of Naive Pruning (Lessons from `2026-11-04`)

1. **Short 4-block screens sit below determinism resolution:** Across 240 chunks, block-to-block standard deviation is `0.0064 nats`, rendering single-expert deltas of `±0.00003 nats` over 4 blocks indistinguishable from floating-point reduction noise.
2. **Small high-variance lanes (`huset`) distort unweighted means:** A `2.28M`-byte cultural lane with block losses spanning `0.014` to `2.379 nats` made harmless expert `uid 80` appear to be a `-0.0041 nats` brake when its true effect across the **11 Competence Lanes (`comp11`)** was `+0.00037 nats` (helpful). **Standing rule:** Always exclude `huset*` from ablation rankings.
3. **Pre-filtering by `<2%` previous-round `recent` misses the worst brakes:** An expert can hold `>25%` `recent` at the end of Round 2 and still collapse to `0.00%` on Round 3 while severely harming Round 3 arithmetic (`uid 45`).

---

## 3. Our 4-Stage Surgical Verification Pipeline (`Pre-R3 Prune`)

### Stage 1 — 15× Card-Membership-Accelerated Per-Lane Slot-Exclusion (`rank_experts_r3.py`)
In `PagedPool`, each `4,096`-token block admits at most `resident = 32` experts onto the GPU card (`card1`). If candidate expert `u` was **not** among the 32 experts admitted to `card1` on block `b`, masking `pool._exclude_pos = pos(u)` prior to router softmax **cannot alter `card1` or any token's routing weights** — its exact causal `Δloss = loss(without u) - loss(baseline)` on block `b` is **identically `0.000000`** with zero GPU forward pass required.

Evaluating only blocks where `u ∈ card1` accelerated exact causal scoring by **`15×`**, allowing us to evaluate `170` candidates across `8 blocks × 11 competence lanes = 88 blocks` (`14,960` expert-block pairs) with per-lane 95% confidence intervals (`lo95, hi95`) and empirical determinism floors in minutes rather than 50 hours. Any expert with `mean_delta > max(2 * det_floor, 0.0005)` and `lo95 > 0.0` on *any* competence lane is permanently protected (`protected_live`).

### Stage 2 — 8-Arm `Prune-Bench` (`18,000` Steps / `36.9M` Chars per Arm, `H11`)
We ran 8 controlled training arms (`12` `+1/-1` swaps at the `496` ceiling) against a `noswap` counterfactual mirror (`Arm 4`):
- **Run-to-run precision (`Arm 0` vs `Arm 5` replica):** `0.8556` vs `0.8557` (`0.0001 nats` agreement).
- **All five `150M`-protected swap arms beat `Arm 4 (noswap)`** on the disjoint final exam (`0.83086` vs `0.83442`, `-0.00356 nats`, including `-0.0144 nats` on `en-matte-r3`), while **`Arm 2 (live-eval)`** won all three Swedish prose/dialogue lanes with **`0` false-positive deletions** against the `noswap` mirror.
- **Destructive failure of short youth protection (`1.61M` in `Arm 6 & Arm 7`):** Shortening `survival_chars` from `150M` to `1.61M` caused both arms to execute rising Round 2 math star **`uid 724`**, `uid 758`, and `uid 764` — and `Arm 7` even executed **its own newborn child (`uid 768`)** at swap #10.

### Stage 3 — Unfiltered Cross-Tabulation & Discovery of Infancy Brake `uid 45` (`H12`)
Cross-tabulating all `496` experts across `Arm 0..5` without a `<2%` pre-filter surfaced **`uid 45`** (`born = 0`, `gate = +0.5598`): `25.36%` `recent` at Round 2 exit, collapsing to `0.00–0.02%` across all 6 Round 3 arms (and organically decaying `0.652% → 0.008%` token share on `Woody`). Excluding `uid 45` alone improved **`en-matte-r3` by `-0.02590 nats` (`8 / 8` blocks improved)** and **`sv-matte-r3` by `-0.01013 nats`** (`3×` larger than any other brake in the pool).

### Stage 4 — Post-Maturation Re-Verification on Sealed `step 1,961,489` (`SET_A`, `496 → 481`)
Re-running 88-block Per-Lane Slot-Exclusion on the final sealed Round 2 checkpoint (`step 1,961,489`, `+1.085B` maturation chars later; `H20` Step 2d) revealed that **3 earlier `step 1,431k` low-traffic candidates (`uid 167`, `uid 592`, `uid 632`) had blossomed into major `6–9%` adult stars during Maturation** (`+280M` to `+593M` tokens processed). Sparing all three and excising the 15 verified `step 1,961k` brakes/deadweights (**`SET_A`: `[45, 48, 64, 397, 474, 520, 521, 548, 553, 554, 579, 582, 587, 649, 706]`**, including negative-gate outlier `uid 64` at `gate = -0.0287`) improved full 360-block Round 3 step-0 `comp11` from `1.05742` to **`1.05623 nats` (`-0.00119 nats`, `-283 MB` RAM freed)**.

---

## 4. Reproduced Mid-Round Proof: `Pre-Fas4 Prune 1A` (`552 → 542` at `1,505.4M` R3, `H36`)

At the sealed Round 3 Phase 3 midpoint (`step 2,697,009`, `1,505.44M` bytes, `552 / 552` adult experts), we applied the exact same Per-Lane Slot-Exclusion pipeline across `132` disjoint exam blocks (`12 blocks × 11 competence lanes`):
- Excised **10 verified experts** (`4` active brakes `[373, 756, 867, 627]` + `6` zero-impact deadweights `[748, 295, 497, 775, 766, 153]`), cleanly slicing `routers.npz` and all per-expert `MuonAdamW` tensors in `optim.npz`.
- **Result:** Step-0 `comp11` dropped by **`Δcomp11 = -0.006034 ± 0.000707 nats` — improving every single one (`11 / 11`) of Round 3's competence lanes** before Phase 4 `MV4` growth (`542 → 600`) began, directly propelling `Woody` below the `H27` power-law trajectory (`z = -11.33` in Phase 6).
