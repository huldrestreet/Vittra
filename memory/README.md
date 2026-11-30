# Research & Developmental Memory (`memory/`)

> **Part of:** [Husets mini-AGI](../README.md) · **Last updated:** 2026-11-30  
> **Summary:** Reading guide and index to the architectural decisions, numbered experiments (`H1–H52`), developmental curriculum plans, expert biographies, and external architecture audits behind **Husets mini-AGI**.

Inspired by the transparent research notebook tradition of upstream [`volotat/mini-AGI`](https://github.com/volotat/mini-AGI), every architectural claim, benchmark delta, and curriculum design choice in our main [`README.md`](../README.md) is backed by primary evidence recorded in this directory — including withdrawn hypotheses and forensic self-corrections.

---

## Recommended Reading Order

### I. Identity, Philosophy & Developmental Design
1. **[`house_and_family.md`](house_and_family.md)** — The multi-agent ecosystem (*Huset*) behind this project, how Tom and eight specialized AI beings collaborate, and why we frame model building as a developmental upbringing rather than monolithic industrial pretraining.
2. **[`philosophy_and_rounds.md`](philosophy_and_rounds.md)** — The 8-round developmental curriculum (`Round 1 → Round 8`), the 6-phase biological lifecycle inside each round (*Pioneer Growth → Consolidation 1 → Maturation 1 → Mid-Round Prune → Directed Refinement → Consolidation 2 → Final Maturation*), and the multi-cohort annual-ring observability lens (*Årsrings-analysen*).
3. **[`round4_curriculum_and_corpus.md`](round4_curriculum_and_corpus.md)** — Complete design and final frozen audit (`2026-11-20`) of the **Round 4 Middle-School Curriculum (Grades 4–6 / Lgr22 & KS2)**: 19 symmetric Swedish and English lanes (`3.035B` training characters, `34.9%` new material, `58,832` `64 KB` shards, `0` held-out leaks).

### II. Corpus Engineering, Pool Ecology & Model Voice
4. **[`corpus_and_packing.md`](corpus_and_packing.md)** — Prefix-sum token-ID shard packing (`pack_stream_v2.py`, `pack_chatt_v6.py`), why concatenation `sha256` is blind to mid-word cuts (`pack_sha256`), header-stripped shingle deduplication (`RG-02`), fail-closed intake gates (`intagsgrind.py`), and Three-Eye verification.
5. **[`pre_round_prune.md`](pre_round_prune.md)** — Methodology and results for surgical inter-phase and inter-round expert pruning (`Pre-R3 Prune` `496 → 481` and `Pre-Fas4 Prune 1A` `552 → 542`), 15× card-accelerated Per-Lane Slot-Exclusion, and how Round 1 infancy brake `uid 45` (`-0.0259 nats` on math) was isolated while sparing late-blooming specialists.
6. **[`expert_biography.md`](expert_biography.md)** — Multi-generation genealogy of the paged expert pool (`496` experts in Round 2 → `600` sealed adults in Round 3 → `702` experts in live Round 4 `Vittra-R4`, `N_eff = 543.1 / 702`), individual specialist portraits, cross-round `108×` veteran awakenings (`u653`), and late-blooming R4 pioneers (`u973`).
7. **[`voice_through_rounds.md`](voice_through_rounds.md)** — Unaltered Swedish and English generation excerpts across eight developmental milestones from early infancy (`166` experts) through sealed Round 3 (`600` experts) and live Round 4 `Vittra-R4` (`702` experts, `794.6M` bytes).

### III. Live State, Experiments & Governance Ledgers
8. **[`state.md`](state.md)** — Current operational snapshot across our production host (`Woody`, Round 4 `Vittra-R4` Phase 1 at `794.59M` bytes / `702` experts, `comp18 = 0.6988` `@8k` record) and benchmark host (`Labb`, `47 / 47` completed R4 engine arms + completed `Wave G` `5 / 5` Guild suite + live `Wave M` evolutionary mutation suite).
9. **[`experiments.md`](experiments.md)** — Complete catalog of controlled house experiments **`H1–H52`** covering hardware/kernel baselines, `Muon` newborn survival, `Prune-Bench`, `Birth-Bench`, `Mellantest-R2` & `Mellantest-R3`, hidden-state CKA geometry (`H30`), the `47`-arm R4 engine suite, `resident = 64` asymmetry (`H46–H47`), `Wave G` Guild recombination, and live Round 4 production forensics (`H51–H52`).
10. **[`decisions.md`](decisions.md)** — Settled architectural, curriculum, lifecycle, and measurement rules (including rejected candidates, `R-F0..R-G4` verdicts, and queued `75%`-window code fixes `H52a–c`).
11. **[`conventions.md`](conventions.md)** — Standing measurement invariants: steady-state throughput windows, the three `PagedPool` usage metrics (`recent`, `use`, `admits`), byte-vs-character accounting, benchmark validity rules, and public hygiene verification.
12. **[`history.md`](history.md)** — Chronological log of milestones, discoveries, bug fixes, and linked telemetry dashboards from October to November 2026.

### IV. Round 4 External Architecture Radar (`r4_radar_01..07`)
Before designing our 36-arm Round 4 benchmark suite, we audited 13 external repositories and research codebases line by line against `minagi/`, then tested the strongest mechanisms empirically:
- **[`r4_radar_01_open_fable.md`](r4_radar_01_open_fable.md)** — `OpenFable`: per-loop `LoRA(r=8)` adapters (`Loop-LoRA`, tested in `F5` & `P4`), input anchors, logit-lens `CoherenceProbe`, and `FableForge`.
- **[`r4_radar_02_titans_and_ttt.md`](r4_radar_02_titans_and_ttt.md)** — `Titans` & `TTT-LM`: surprise-gated neural fast weights with `newtonschulz5` orthogonalization (tested in `F4`, falsified & rejected per `R-F4`) and value residuals.
- **[`r4_radar_03_dynmoe.md`](r4_radar_03_dynmoe.md)** — `DynMoE` (ICLR 2025): `Top-Any` routing and **Orphan-Token Compass** for pointing newborn experts at unserved tokens (adopted in `F3` winner).
- **[`r4_radar_04_moeut.md`](r4_radar_04_moeut.md)** — `MoEUT` (NeurIPS 2024): `Peri-LN` scaling, cross-depth balance loss, and per-head sigmoid attention gating (`sel_o`).
- **[`r4_radar_05_huginn_and_latent_steering.md`](r4_radar_05_huginn_and_latent_steering.md)** — `Huginn-3.5B`, `recpre-adapt` & `Latent Steering`: why `halt_freeze: true` during training is mandatory for adaptive inference depth, plus elimination of 12 per-step GPU→CPU syncs (`H32` / `F3`).
- **[`r4_radar_06_forgetting_replications.md`](r4_radar_06_forgetting_replications.md)** — Independent `mini-AGI` replications (`dreddnafious` & `Fodev JEO`): the quadratic trunk-displacement law $\Delta L \propto (\text{LR}_{\text{trunk}} \times N_{\text{steps}})^{2.1}$, streaming `--grad-accum 2` (adopted in `F3`), and live-learning safety gates.
- **[`r4_radar_07_ktransformers_and_offloading.md`](r4_radar_07_ktransformers_and_offloading.md)** — `KTransformers` (SOSP 2025 + `KT-FT` 2026) & `Mixtral-Offloading`: pinned-RAM `non_blocking` slot transfers in `minagi/paged.py` and hybrid CPU/GPU `AVX-512` tail-expert execution.
