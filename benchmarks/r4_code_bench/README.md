# Round 4 Architectural Benchmark Suite (`benchmarks/r4_code_bench/`)

> **Part of:** [Husets mini-AGI](../../README.md) · **Section:** Controlled Benchmarks (`benchmarks/`) · **Last updated:** 2026-11-20  
> **Summary:** Complete runners, candidate modules, `repo_v20` snapshot, and result artifacts for the **36-Arm Round 4 Architectural Benchmark Suite** (`Stages 1–5`, `Stage B`, `Stage C`, and `Finalists F0a–F5` — 100% complete, `H23–H44`) plus the live 5-arm **`Wave P` (`repo_v21`)** parent-selection suite on `Labb` (`RTX 3060 12 GB`).

---

## 1. Scientific Design: Strict Single-Variable Isolation (`H23–H44`)

While `Woody` trained Round 3 in production, `Labb` evaluated every candidate Round 4 architectural and training change across progressive stages anchored to frozen checkpoints (`base_weights_1961k_481` for Stages 1–5/B/C; `base_weights_r3fas3_552` at `1,505.4M` R3 for `F0a–F5` and `Wave P`), obeying the six `H29` benchmark validity rules (`max_logit_diff == 0.0` at step 0, matched learning rate, same-version control, and pre-registered gates `R-F0..R-P4`).

---

## 2. Progression Across Waves (`36` Completed Arms + `5` Live `Wave P` Arms)

1. **Stages 1–5 (`22` Arms, `s1_*.json`, `s2_*.json`, `run_r4_stage5_wave4.py`, `H23–H29`):**
   - Established the `±0.004 nats` replica noise floor (`H29b`), caught and corrected the `FLOOR_JUMP` LR regime confound (`H29a`), proved UTF-8-safe `Loop Practice` cuts hard loops `-76%` to `-90%` at **zero net `comp11` cost** (`+0.0031 nats` at matched LR, while exposing fixed-dose `TP6 = 0.168` collapse), rejected `MoEUT` cross-depth (`+0.0239`), Per-Step Clock (`+0.0086`), Nucleus Routing (`+0.0086`), and Trunk Anchor (`+0.0055`), and reproduced **`DynMoE` Orphan-guided birth (`-0.0093 nats` across `10/11` lanes)**.
2. **Stage B Synergy (`3` Arms, `stageB_synergy_results.json`, `H32`, `H34–H35`):**
   - Fixed the empty-slice `0.0 * NaN` trap under `--skip-train-halt-sync 1` (`H32`) and set a `18,000`-step lifecycle record in **`b_arm3` (`Orphan + LP16/0.35 + skip-halt-sync + --grad-accum 2`: `exam_comp11 = 0.8563`, `-0.0268 nats` vs control, `3/72` loops)**.
3. **Stage C Upstream & Decoding Suite (`4` Arms/Probes, `stageC_upstream_results.json`, `H35`):**
   - Proved **`Sampler(temperature=0.5)` (`E62`)** achieves **`0 / 72` opening loops** without `Loop Practice` while preserving proper-noun recall (`Stockholm`), and validated `--loop-practice-adaptive 1` (`E61` cure).
4. **Extended 24h Finalist Suite (`7` Arms: `F0a–F0b` `4.5k` steps + `F1–F5` `54,000` steps / `110.6M` chars on `repo_v20`, `run_r4_finalists_v20.py`, `H36–H44` — 100% COMPLETE):**
   - **`R-F0` (`F0a` `0.7822` vs `F0b` `0.7982`):** Locked `--passage-joint 0`.
   - **`R-F2` (`f2_ctrl_ctx8192` vs `f1_ctrl_ctx4096`):** Approved smooth `context 4,096 → 8,192` (`-0.3453 nats` @8k, `-23.8%` fewer loops without LP).
   - **`R-F3` (`f3_synergy_ctx8192` — LOCKED FOUNDATION WINNER, `3/3` criteria):** `0.73755` @8k (`-0.03360 nats` across `18/18` lanes), `0.85511` R3 retention (`-0.04652 nats` across `11/11` R3 lanes), `6/72` loops, flat `TP1 → TP6 = 0.694 → 0.721`.
   - **`R-F4` (`f4_titans_mag_ctx8192` — REJECTED):** `0.73889` @8k, `12/72` loops, `+0.00015 nats` cross-8k gain (`0.000` effect).
   - **`R-F5` (`f5_loop_lora_ctx8192` — `#1` ON ALL 6 LOSS AXES):** `0.73533` @8k (`-0.00222` vs `F3`, `18/18` negative LOO), `0.72022` @4k (`-0.00328`), `-0.0040` @8k on the 6 reasoning/math/code focus lanes, `25.51%` `samples_rep8` (`0/16` loops), `0%` speed cost (`1,653 char/s`), and pass-12 `loop_lora_b` peak `rms = 0.01056`.
5. **`Wave P` Awakened Parent-Selection & Real-R4 Confirmation (`5` Arms × `18,000` steps on frozen `64 KB` Round 4 corpus, `run_r4_waveP_v21.py` — LIVE):**
   - Tests `p1_sublinear_voice`, `p2_age_fair_voice`, and `p3_role_quartet` (`0%` dormant parents, replacing `paged.py:1211` `pick[0] = u66`) plus `p4_loop_lora_real_r4` (`1-vs-1` on the real `24.9 MB` `sv-reasoning-r4` `<think>` lane) against `p0_ctrl_seed_u66`.

---

## 3. Key Files in This Directory

- **`practice.py`** — Bilingual UTF-8-safe, adaptive `Loop Practice` module (`H23`, `H35–H36`).
- **`titans.py`** — Causal 1×-ingestion `Titans-MAG` fast-weight memory module (`H25`, `H36`, falsified in `F4` / `H42`).
- **`build_and_verify_repo_v20.py`**, **`setup_r4_frozen19_corpus.py`**, **`run_r4_finalists_v20.py`**, **`launch_finalists_v20.py`** — Builder, 7-gate verifier, hardlink corpus freezer, and orchestrator for the `F0a–F5` finalist suite (`repo_v20/`).
- **`run_r4_waveP_v21.py`** — Orchestrator for the 5-arm `Wave P` suite on the frozen `64 KB` Round 4 corpus (`repo_v21`).
- **`s1_*.json`**, **`s2_*.json`**, **`stageB_synergy_results.json`**, **`stageC_upstream_results.json`** — Frozen JSON evaluation artifacts from Stages 1, 2, B, and C.
