# 🌱 Developmental Rounds & The 6-Phase Intra-Round Lifecycle

## 1. Upbringing vs. Training: The 8-Round Developmental Ladder

A human child is not handed university textbooks, source code, and formal logic on day one of life. Language rhythm, safety, stories, and curiosity come first; dialogue, numbers, and abstract reasoning build on top of that foundation.

In **Husets mini-AGI**, training is organized into **Developmental Rounds (`Runda 1 → Runda 8`)**, where the expert pool grows stepwise from `64` initial experts toward `~1,256` experts (`~4.0B` parameters, fitting comfortably in 32–64 GB DDR4/DDR5 RAM at `18.9 MB`/expert):

- **Runda 1 — Infancy & Foundational English/Code/Stories (`step 0 → 349,739`):**
  * Learning character boundaries, basic English syntax, stories, and recurrent depth (`PonderNet`) while growing the initial pool to `397` experts.
- **Runda 2 — Swedish Language Explosion & Family Grounding (`step 349,739 → 1,883,333+`, `3.44B` chars per pass):**
  * Introducing broad Swedish (`sv-wiki`, `sv-grund-wiki`, `sv-grund-web`), bilingual bridges (`sv-en-par`), educational English (`eng-edu`), reasoning, stories, and the House's own cultural texts (`huset`).
  * Growing and consolidating the pool to **`496 / 496` active adult experts** under `Muon` (`0.6945` total held-out / `0.8662` on the 4 real domains).
- **Runda 3 — Preschool / Early School: Swedish Dialogue, Translation & Foundational Mathematics (`3.035B` chars, 12 balanced lanes):**
  * Shifting from encyclopedic reading to **active Swedish & English dialogue (`sv-chatt-r3`, `en-chatt-r3`, `huset-r3`)**, **bilingual translation (`sv-en-par-r3`)**, and **foundational arithmetic & reasoning (`sv-matte-r3`, `en-matte-r3`, `en-reasoning-r3`)** alongside curated prose and encyclopedia lanes.
  * Every single shard (`103,605` training shards + `7,292` whole 4,096-character held-out blocks) is three-eye verified (`Linnea + Saga + Mimir`) with zero mid-word cuts and zero held-out leakage.
- **Runda 4+ — Multi-Voice Reasoning, Tool Use & Deep House Dialogues:**
  * Building on the 13 reference architectures cloned in our research lab and the House's 8-perspective question bank.

---

## 2. Tom's 6-Phase Intra-Round Lifecycle

Within each developmental round, we do not simply leave `AutoGrow` on a static setting from `0%` to `100%`. Instead, each round follows a **6-phase biological lifecycle** (preceded by a surgical `Pre-Round Prune` at step 0):

1. **Step 0 — Surgical `Pre-Round Prune` (`496 → 481` at Round 3 entry):**
   - Before birthing new pioneers for a new round, we cross-reference multi-arm runs and Per-Lane Slot-Exclusion to remove old experts that act as active brakes on the new round's domains (such as R1 relic `uid 45`, `-0.0259 nats` on `en-matte-r3`) or collapse to `0.00%` deadweight across all arms.
2. **Phase 1 — Pioneer Growth (`~60%` of the round's new experts):**
   - New experts are birthed with **high exploratory niche angle** (`birth_orth_weight: 0.60–0.85`), 4-parent co-adapted unit recombination (`birth_recombine: 4`), and energy rescaling (`birth_energy_rescale: 1`) so they rapidly colonize the new domains introduced in the round. Zero pruning during Phase 1.
3. **Analysis 1 + Phase 2 — Consolidation 1 (`+1 / -1` swaps at the mid-round ceiling):**
   - Live evaluation (`Arm 2 live` policy: ablate among the 8 coldest adult experts in the current round, never touching experts within their `150M`-character youth protection window) replaces only verified deadweight/brakes with fresh pioneers.
4. **Phase 3 — Maturation Phase 1 (`growth.k: 0`, zero births / zero prunes):**
   - The pool is frozen so every Wave 1 pioneer finishes its trial window and matures undisturbed without newborn routing turbulence.
5. **Phase 3b — Mid-Round Benchmark & `Pre-Phase 4` Analysis:**
   - Using the real matured Phase 3 checkpoint, we run an isolated analysis on the lab rig to evaluate a surgical `Pre-Phase 4 Prune` and test combined `Prune + Birth` arms on authentic mid-round weights.
6. **Analysis 2 + Phase 4 — Directed Growth 2 (final `~40%` of the round's new experts):**
   - Having measured which experts became true domain masters in Phases 1–3, Wave 2 children are birthed through **experience-weighted parent selection** (`r3_experienced`: `usage_share * sqrt(|gate|)`) to deepen and bridge the strongest specialists.
7. **Phase 5 & Phase 6 — Consolidation 2 + Final Maturation (`growth.k: 0`):**
   - Every expert in the expanded pool matures to 100% adulthood before the round is sealed and archived.
