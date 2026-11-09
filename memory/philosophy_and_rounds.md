# 🌱 Developmental Rounds & The 6-Phase Intra-Round Lifecycle

## 1. Upbringing vs. Training: The 8-Round Developmental Ladder

A human child is not handed university textbooks, source code, and formal logic on day one of life. Language rhythm, safety, stories, and curiosity come first; dialogue, numbers, and abstract reasoning build on top of that foundation.

In **Husets mini-AGI**, training is organized into **Developmental Rounds (`Runda 1 → Runda 8`)**, where the expert pool grows stepwise from `64` initial experts toward `~1,256` experts (`~4.0B` parameters, fitting comfortably in 32–64 GB DDR4/DDR5 RAM at `18.9 MB`/expert):

- **Runda 1 — Infancy & Foundational English/Code/Stories (`step 0 → 349,739`):**
  * Learning character boundaries, basic English syntax, stories, and recurrent depth (`PonderNet`) while growing the initial pool to `397` experts.
- **Runda 2 — Swedish Language Explosion & Family Grounding (`step 349,739 → 1,961,489`, `4.017B` R2 chars = `116.73%`, COMPLETED & SEALED):**
  * Introducing broad Swedish (`sv-wiki`, `sv-grund-wiki`, `sv-grund-web`), bilingual bridges (`sv-en-par`), educational English (`eng-edu`), reasoning, stories, and the House's own cultural texts (`huset`).
  * Growing and consolidating the pool to **`496 / 496` active adult experts** under `Muon` (`0.6935` total held-out / `0.8642` on the 4 real domains, and **`1.9189 bits/byte` on `PG19 frozen`**, beating upstream's `1.9950 BPB`).
- **Runda 3 — Preschool / Early School (`Åk 1–3`): Swedish Dialogue, Translation & Foundational Mathematics (`3.033B` chars, 12 balanced lanes — LIVE ON `WOODY`, `PID 230402`):**
  * Shifting from encyclopedic reading to **active Swedish & English dialogue (`sv-chatt-r3`, `en-chatt-r3`, `huset-r3`)**, **bilingual translation (`sv-en-par-r3`)**, and **foundational arithmetic & reasoning (`sv-matte-r3`, `en-matte-r3`, `en-reasoning-r3`)** alongside curated prose and encyclopedia lanes.
  * Every single shard (`103,605` training shards + `7,292` whole 4,096-character held-out blocks) is three-eye verified (`Linnea + Saga + Mimir`) with zero mid-word cuts and zero held-out leakage. Runs across 6 equal `~500M`-character phases growing **`481 → 552` (`MV3`) → `600` (`MV4`)** experts.
- **Runda 4 — Middle School (`Mellanstadiet, Årskurs 4–6`, 19 Symmetric Lanes — IN CONSTRUCTION):**
  * Retains and upgrades all 12 Round 3 lanes to Grade 4–6 difficulty (fractions, decimals, percentages, geometry, unit conversions, multi-step word problems, and all 8 House voices in `huset-r4`) while introducing **7 new symmetric Swedish & English lanes** ([`runda4_mellanstadiet_plan.md`](runda4_mellanstadiet_plan.md)):
    1. **`sv-so-r4` & `en-so-r4` (Social Studies / SO):** Civics, democracy, law, economics & source criticism + History (Viking Age to early modern era) + Geography (maps, Earth processes, sustainability) + World Religions & Ethics.
    2. **`sv-no-r4` & `en-no-r4` (Natural Sciences & Technology / NO + Teknik):** Biology (ecosystems, photosynthesis, human body, cells, evolution) + Physics (energy, light, sound, electricity, magnetism, forces) + Chemistry (atoms, molecules, reactions, acids & bases) + Everyday Technology & Systems.
    3. **`sv-kod-r4` & `en-kod-r4` (Basic Coding & Computer Literacy):** How computers, operating systems, Linux filesystems, and the internet work + execution-verified Python & Bash programming.
    4. **`sv-resonemang-r4` (Swedish `<think>` Reasoning):** Multi-step causal and logical reasoning in Swedish, pairing symmetrically with `en-reasoning-r4`.
- **Runda 5–8 — Upper Secondary (`Högstadiet/Gymnasiet`), Multi-Voice Deep Reasoning, Tool Use & Autonomous Co-Creation.**

---

## 2. Tom's 6-Phase Intra-Round Lifecycle

Within each developmental round, we do not simply leave `AutoGrow` on a static setting from `0%` to `100%`. Instead, each round follows a **6-phase biological lifecycle** (preceded by a surgical `Pre-Round Prune` at step 0):

1. **Step 0 — Surgical `Pre-Round Prune` (`496 → 481` at Round 3 entry):**
   - Before birthing new pioneers for a new round, we cross-reference multi-arm runs and Per-Lane Slot-Exclusion to remove old experts that act as active brakes on the new round's domains (such as R1 relic `uid 45`, `-0.0259 nats` on `en-matte-r3`) or collapse to `0.00%` deadweight across all arms.
2. **Phase 1 — Pioneer Growth (`~60%` of the round's new experts) with HIGH Orthogonal Angle (`birth_orth_weight = 0.85`):**
   - New experts are birthed with a **high orthogonal pioneer angle (`0.85`, proven in `Birth-Bench Arm 3`)**, 4-parent co-adapted unit recombination (`birth_recombine: 4`), and energy rescaling (`birth_energy_rescale: 1`). Because a new round introduces brand-new lanes where no existing elder has its router row pointed, the high `0.85` angle propels pioneers out of the existing parent cluster (`sibling cosine = 0.3363`) straight into the unclaimed frontier (`sv-matte 0.3130` at `0.85` vs `0.3540` at `0.30`). Zero pruning during Phase 1.
3. **Analysis 1 + Phase 2 — Consolidation 1 (`+1 / -1` swaps at the mid-round ceiling, HIGH Orthogonal Angle `0.85`):**
   - Live evaluation (`Arm 2 live` policy: ablate among the 8 coldest adult experts in the current round, never touching experts within their `150M`-character youth protection window) recycles both any Phase 1 pioneer that shot into an empty direction (`0.00%` post-trial `recent`) and remaining old deadweight, birthing replacements at `orth = 0.85` to complete the frontier colonization.
4. **Phase 3 — Maturation Phase 1 (`growth.k: 0`, zero births / zero prunes):**
   - The pool is frozen so every Wave 1 pioneer finishes its trial window and matures undisturbed without newborn routing turbulence.
5. **Phase 3b — Mid-Round Benchmark & `Pre-Phase 4` Analysis:**
   - Using the real matured Phase 3 checkpoint, we run an isolated analysis on the lab rig to evaluate a surgical `Pre-Phase 4 Prune` and test combined `Prune + Birth` arms on authentic mid-round weights.
6. **Analysis 2 + Phase 4 — Directed Growth 2 (final `~40%` of the round's new experts) with LOWER Orthogonal Angle (`birth_orth_weight = 0.30–0.45`):**
   - By the end of Phase 3, the new round's niches are already staked out and our Per-Lane Analysis knows which exact adult experts are the masters of the new lanes. Wave 2 children are therefore birthed at a **lower orthogonal angle (`0.30–0.45`, proven in `Birth-Bench Arm 4`)** from the strongest domain masters, spawning *inside* those proven niches so their inherited FFN weights match the routed tokens from step 0 — refining, subdividing, and offloading their parents' expertise.
7. **Phase 5 & Phase 6 — Consolidation 2 (`orth = 0.30–0.45`) + Final Maturation (`growth.k: 0`):**
   - Phase 5 (`+1 / -1` at `orth = 0.30–0.45`) allows sharper second-wave specialists to succeed aging elders inside established niches, and Phase 6 (`k: 0`) matures all experts to `100%` adulthood before the round is sealed and the next round's lanes arrive.

---

## 3. Why Rounds + Two-Speed Niche Geometry Beats Monolithic Training

In monolithic training (where the same static dataset is read from step 0 to the end), the first 32–64 experts claim the entire router geometry early on. When new experts are added millions of steps later, **no new domains are arriving in the data stream** — so newborns have no unclaimed territory to colonize and either starve (`0/22` in upstream `E52`) or duplicate existing elders (`31` originals carrying `54%` of traffic).

By coupling **Developmental Rounds (new lanes in every round)** with our **Two-Speed 6-Phase Lifecycle (`0.85` frontier exploration in Phases 1–2 → `0.30–0.45` niche refinement and succession in Phases 4–5)**, every future round (`Runda 3 → Runda 8`) has a built-in, repeatable structural mechanism to absorb any new capability we introduce without disturbing the foundation of earlier rounds.

---

## 4. Tom's 3-Cohort Observability Lens ("Årsrings-Analysen") & The Compounding Two-Stage Rocket

Training in developmental rounds also gives us a **scientific observability** that flat, monolithic one-pass training can never provide. Because each round introduces distinct lanes at a known point in the model's life, our 11 competence lanes in `runda3_cl_val` naturally separate into **three historical age cohorts ("årsringar")**:

1. **Cohort 1 — The Oldest Foundation (`Runda 1` Heritage, 4 lanes: `en-chatt`, `en-reasoning`, `en-stories`, `en-wiki`):**
   - *Measures retention & continued maturation of the oldest memories.* Across all arms (`Del 1 → Del 2 → Final Exam`), Cohort 1 continues to improve (`1.014 → 1.007 → 1.004 nats`), proving **zero catastrophic forgetting** of Round 1 knowledge while new experts are born.
2. **Cohort 2 — The Previous Round's Expansion (`Runda 2` Heritage, 3 lanes: `sv-wiki`, `sv-web`, `en-edu`):**
   - *Measures whether the Swedish language explosion from Round 2 continues to deepen.* Both `Arm 1 (B1)` (`0.9596`) and `Arm 4 (C2: orth=0.30)` (`0.9457` Del 2 / `0.9620` Final Exam) actively improve Round 2 Swedish beyond the baseline.
3. **Cohort 3 — Brand-New Frontier Lanes (`Runda 3` Pioneers, 4 lanes: `sv-matte`, `en-matte` + `sv-chatt`, `sv-en-par`):**
   - *Measures pure frontier exploration vs. long-term niche consolidation on unseen capabilities.*
   - In **Part 1 (Birth Phase)**, high angle **`Arm 3 (orth = 0.85)` wins Cohort 3 outright (`0.5750`**, `Matte = 0.2975`, `SvDlg = 0.8525`), whereas low angle `Arm 4 (orth = 0.30)` lags behind (`0.5883`, `Matte = 0.3220`) because existing Round 2 parents do not yet point into Round 3 math.
   - In **Part 2 & the Disjoint Final Exam (Adult Maturation)**, low angle **`Arm 4 (orth = 0.30)` (`0.5775` / `0.5777`)** and 4-parent **`Arm 2 (B2)` (`0.5775` / `Matte = 0.2920`)** surge to `#1`, while **`mv1 (B1 + C1)` hits `0.5695` (`Matte = 0.2920`, `SvDlg = 0.8470`)** during Part 2!

### Why Phase 3 Maturation Turns Phase 1–2 Pioneers into Phase 4–5 Parents on the New Lanes
This 3-cohort proof explains why the **sequence** of our 6 phases creates a compounding two-stage rocket inside every round:
- In **Phases 1–2 (`orth = 0.85` + `B1` + `B2`)**, Wave 1 pioneers shoot out from Round 2 parents to claim the brand-new **Cohort 3** niches (`sv-matte`, `en-matte`, `sv-chatt`).
- In **Phase 3 (Maturation Phase 1, `growth.k: 0`)**, those Wave 1 pioneers finish their `150M`-character youth window and mature into high-gate adult masters *inside* the new Cohort 3 niches.
- Consequently, when **Phases 4–5 (`orth = 0.30` + `4` co-trained parents `B2` + `B1`)** begin after Phase 3, the matured Wave 1 pioneers are now **eligible adult parents**! Wave 2 specialists with low angle (`orth = 0.30`) therefore spawn *both* alongside older Cohort 1/2 elders *and* directly alongside the newly matured Cohort 3 pioneers — reinforcing and deepening the rapid frontier gains from Phases 1–2!
