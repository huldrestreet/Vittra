# Developmental Rounds & The 6-Phase Intra-Round Lifecycle

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Design and empirical rationale of our 8-round developmental curriculum (`Round 1 → Round 8`), the 6-phase biological lifecycle inside every round, and the multi-cohort annual-ring observability lens (*Årsrings-analysen*).

---

## 1. Upbringing vs. Monolithic Pretraining: The 8-Round Ladder

A human child is not handed university textbooks, compiler tracebacks, and formal logic on day one of life. Phonetic rhythm, stories, and everyday concepts come first; dialogue, arithmetic, science, and abstract reasoning build progressively on top of that foundation.

In **Husets mini-AGI**, continual training is organized into **Developmental Rounds (`Round 1 → Round 8`)**. Across rounds, the paged expert pool (`PagedPool`, `18.9 MB` per expert on disk/RAM under single-moment `Muon`) expands stepwise from `64` initial experts toward `1,256+` specialists (`~4.0B+` parameters running comfortably on a single 12–16 GB consumer GPU backed by 32–64 GB system RAM):

- **Round 1 — Infancy: Byte Syntax, Stories & Recurrent Depth (`step 0 → 349,739`, COMPLETE):**
  - Discovered UTF-8 character boundaries, basic English syntax, narrative flow, and adaptive `PonderNet` recurrence depth while growing from `64` to `397` experts under `AdamW`.
- **Round 2 — Swedish Language Explosion & Cultural Grounding (`step 349,739 → 1,961,489`, `4.017B` R2 chars = `116.73%`, SEALED):**
  - Introduced broad Swedish (`sv-wiki`, `sv-grund-wiki`, `sv-grund-web`), bilingual bridges (`sv-en-par`), educational English (`eng-edu`), reasoning, stories, and the House's own texts (`huset`).
  - Transitioned mid-round to `MuonAdamW` + **Husets Lifecycle Fork**, maturing **`496 / 496` active adult experts** with all-time Round 2 records (`0.6935 nats` total held-out, `0.8642 nats` across the 4 unmemorized prose/wiki domains) and **`1.9189 bits/byte` on `PG19 frozen`** (`-0.0761 BPB` better than upstream `volotat/mini-AGI`'s `1.9950 BPB`).
- **Round 3 — Early School (Grades 1–3): Dialogue, Translation & Foundational Arithmetic (`3.033B` bytes / `2.945B` UTF-8 chars, 12 Lanes — `100.28%` PASSED IN PHASE 6 ON `WOODY`):**
  - Shifted from encyclopedic reading to active Swedish & English dialogue (`sv-chatt-r3`, `en-chatt-r3`), bilingual sentence alignment (`sv-en-par-r3`), and foundational arithmetic with `<think>` scratchpads (`sv-matte-r3`, `en-matte-r3`, `en-reasoning-r3`).
  - Executed our full **6-Phase Lifecycle** (`481 → 552 → 542 → 600` experts), reaching **`comp11 = 0.7133 nats`** (`Chk 499`), **`N_eff(Δuse) = 463.0 / 600` (`77.2%` of the pool)**, and `92.5%` self-generated Swedish follow-up arithmetic accuracy.
- **Round 4 — Middle School (*Mellanstadiet*, Grades 4–6 / Lgr22 & KS2, 19 Symmetric Lanes — CORPUS FROZEN `2026-11-20`, `Wave P` VALIDATION LIVE):**
  - Upgrades all 12 Round 3 lanes (`34.9%` net-new corpus material) while adding **7 new symmetric Swedish & English subject lanes** ([`round4_curriculum_and_corpus.md`](round4_curriculum_and_corpus.md)): Social Studies (`sv-so-r4`, `en-so-r4`), Natural Sciences & Technology (`sv-no-r4`, `en-no-r4`), Computer Literacy & Execution-Verified Coding (`sv-kod-r4`, `en-kod-r4`), and Swedish Chain-of-Thought Reasoning (`sv-reasoning-r4`).
  - Expands the active context window smoothly from **`4,096 → 8,192` bytes** on `64 KB` shards (`R-F2` / `R-F3`).
- **Rounds 5–8 — *Högstadiet* (Round 5, Grades 7–9 / Lgr22) → *Gymnasiet* → *Högskola* → *Vuxenexamen*, with Multi-Step Tool Use, Deep Cross-Domain Synthesis & Autonomous Co-Creation:**
  - Introduces explicit expert error-decorrelation telemetry (`N_eff` on error agreement rather than mere routing share), deeper context horizons, and verified tool/code interaction.

---

## 2. The 6-Phase Intra-Round Biological Lifecycle

Leaving `AutoGrow` on a single static growth setting from `0%` to `100%` of a round either starves late-born experts or traps the pool in an endless replacement churn. Instead, every round in **Husets mini-AGI** follows a structured **6-phase lifecycle** preceded by a surgical step-0 prune:

1. **Step 0 — Surgical `Pre-Round Prune` (`496 → 481` entering Round 3):**
   - Using 15× accelerated 88-block Per-Lane Slot-Exclusion ([`pre_round_prune.md`](pre_round_prune.md)), we remove verified active brakes on the incoming round's domains (such as Round 1 relic `uid 45`, which penalized `en-matte-r3` by `+0.0259 nats`) and multi-arm `0.00%` deadweights before birthing new pioneers.
2. **Phase 1 — Pioneer Exploration (`~0–17%` of round, HIGH Orthogonal Angle `orth = 0.85`, `MV3`):**
   - New pioneers (`481 → 552` in R3) are birthed with a wide orthogonal niche angle (`0.85`), 8-parent unit recombination (`256` co-trained units/parent), energy rescaling (`B1`), and in Round 4+, `DynMoE` **Orphan-Token Guidance** (`--birth-orphan-guided 1`). Because brand-new subject lanes have no existing specialist elders, the high angle projects pioneers out of the crowded parent cluster straight into unclaimed representation space. Zero pruning occurs in Phase 1.
3. **Phase 2 — Consolidation 1 (`~17–33%` of round, `+1 / -1` Live Swaps at Mid-Round Ceiling):**
   - At the mid-round expert cap (`552` in R3), `Arm 2 (live)` per-lane GPU ablation (`protected_live`) evaluates the 8 lowest-`recent` adult experts outside the sacred `150M`-character youth protection window, recycling dormant elders and off-target pioneers while sparing rare domain specialists.
4. **Phase 3 — Maturation 1 (`~33–50%` of round, `growth.k: 0`):**
   - Births and swaps are locked to `0`. Every Wave 1 pioneer completes its trial window and matures undisturbed into an unsupported adult specialist, establishing stable routing geometry on the new lanes.
5. **Phase 3b — Mid-Round Freeze & Surgical `Pre-Phase 4 Prune` (`552 → 542` in R3, `-0.0060 nats`):**
   - At the `50%` mark (`1,505.4M` in R3), weights are archived and audited on a disjoint exam. Any remaining active brakes or zero-traffic stragglers are surgically excised before Wave 2 growth begins.
6. **Phase 4 — Directed Niche Refinement (`~50–67%` of round, LOWER Orthogonal Angle `orth = 0.30`, `MV4`):**
   - Now that Wave 1 pioneers have matured into adult masters of the new round's domains, Wave 2 specialists (`542 → 600` in R3) are birthed with 4 parents (`512` coherent units/parent) and a tighter orthogonal angle (`0.30`), spawning *inside* established niches to subdivide and sharpen their parents' capabilities.
7. **Phase 5 & Phase 6 — Consolidation 2 (`~67–83%`, `+1 / -1` Live Swaps) & Final Maturation (`~83–100%+`, `growth.k: 0`):**
   - Phase 5 performs final specialist succession at the round ceiling (`20` swaps at `600` experts in R3), and Phase 6 freezes pool membership (`k: 0`) so all `600 / 600` experts graduate to 100% unsupported adulthood before the round is sealed and benchmarked (`Mellantest`).

---

## 3. Why Developmental Rounds + Two-Speed Niche Geometry Beat Monolithic Training

In monolithic single-pass training (where all domains are mixed from step 0), the initial 32–64 experts partition the entire router hypersphere early on. When new experts are added millions of steps later, **no novel domains are arriving in the data stream** — leaving newborns with no unserved token territory to colonize (`0/22` admissions in upstream `E52`, or `1.5%` combined traffic across `127` late-born experts in upstream `E64`).

Coupling **Developmental Rounds** (fresh curriculum domains in every round) with our **Two-Speed 6-Phase Lifecycle** (`orth = 0.85` + Orphan compass for frontier colonization in Phases 1–2 → Phase 3 adult maturation → `orth = 0.30` + awakened parent meritocracy for niche subdivision in Phases 4–5) gives every round a repeatable biological mechanism to absorb new subjects while keeping pool utilization extraordinarily broad (`N_eff(Δuse) = 463.0 / 600 = 77.2%` in Round 3 Phase 6, with `Top-31` carrying just `19.65%` vs `54%` in upstream).

---

## 4. The Multi-Cohort Annual-Ring Lens (*Årsrings-Analysen*)

Training in discrete developmental rounds provides a clean longitudinal diagnostic lens that flat pretraining cannot offer. Because each round introduces distinct lanes at a known step in the model's biography, held-out evaluation naturally decomposes into **historical age cohorts (*årsringar*)**:

- **Cohort 1 — Round 1 Heritage (`en-chatt`, `en-reasoning`, `en-stories`, `en-wiki`):** Tracks long-horizon retention of the oldest memories. Across both Round 3 (`comp11` down to `0.7133`, `en-reasoning = 0.507`) and Round 4 `F3/F5` (`r3_retention_comp11 = 0.8533` vs `0.9016` un-synergized), Cohort 1 continues to sharpen rather than decay.
- **Cohort 2 — Round 2 Heritage (`sv-wiki`, `sv-web`, `en-edu`):** Tracks retention and deepening of broad Swedish prose and educational English (`en-edu = 0.703`, `sv-wiki = 0.918`, `sv-web = 0.995` in R3).
- **Cohort 3 — Round 3 Frontier (`sv-matte`, `en-matte`, `sv-chatt`, `sv-en-par`):** Demonstrated the compounding **Two-Stage Rocket**: in `Birth-Bench` Part 1, high-angle `orth = 0.85` conquered Cohort 3 fastest (`0.5750` vs `0.5883` at `0.30`); once those Wave 1 pioneers matured into eligible Phase 4 parents in Phase 3, Wave 2 `MV4` (`orth = 0.30`) drove `sv-chatt` down by `-0.0942 nats` (`0.760`) and `sv-en-par` to `0.655`.
- **Cohort 4 — Round 4 Middle-School Frontier (`sv-so`, `en-so`, `sv-no`, `en-no`, `sv-kod`, `en-kod`, `sv-reasoning`):** Evaluated in the 36-arm Round 4 suite (`H37a`, `H40–H44`), where introducing Cohort 4 spontaneously awakened semi-dormant Round 1/2 veterans `10–20×` (`u634: 1.3% → 17.9%`) while relieving overloaded Round 3 generalists (`r = 0.84` reproducible brain remodeling across independent runs).
