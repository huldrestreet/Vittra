# Round 4 Architectural Benchmark Suite (`benchmarks/r4_code_bench/`)

> **Part of:** [Husets mini-AGI](../../README.md) · **Section:** Controlled Benchmarks (`benchmarks/`) · **Last updated:** 2026-11-30  
> **Summary:** Complete runners, candidate modules, `repo_v20` snapshot, and result artifacts for the **100% Completed 47-Arm Round 4 Engine Suite** (`H23–H50`, locking **`repo_v22`** for `Vittra-R4`), the **100% Completed 5-Arm `Wave G` Phase 4 Guild Recombination Suite** (`stageG_waveG_v26_results.json`, **`g3_guild_k24_m4` winner**, `H52`), and the **Live 5-Arm `Wave M` Evolutionary Mutation Suite** (`run_r4_waveM_v27.py`, `repo_v27`, `H51–H52`) on `Labb`.

---

## 1. Scientific Design: Strict Single-Variable Isolation (`H23–H44`)

While `Woody` trained Round 3 in production, `Labb` evaluated every candidate Round 4 architectural and training change across progressive stages anchored to frozen checkpoints (`base_weights_1961k_481` for Stages 1–5/B/C; `base_weights_r3fas3_552` at `1,505.4M` R3 for `F0a–F5` and `Wave P`), obeying the six `H29` benchmark validity rules (`max_logit_diff == 0.0` at step 0, matched learning rate, same-version control, and pre-registered gates `R-F0..R-P4`).

---

## 2. Progression Across Waves (`47 / 47` Completed Arms — `repo_v22` Locked)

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
5. **`Wave P` Awakened Parent-Selection & Real-R4 Confirmation (`5` Arms × `18,000` steps on frozen `64 KB` Round 4 corpus, `run_r4_waveP_v21.py`, `H45` — 100% COMPLETE):**
   - **`p1_sublinear_voice` (`recent^0.40 * sqrt(|gate|)`, no `u66` override — WINNER):** `15/16` active adults (`1` mute vs `13/16` in `p0`), `gate +63%`, `N_eff = 315.6`, suite-best `R3_ret = 0.8237` (`-0.0056` vs `p0`), `samples_rep8 = 23.25%`. Dominated `p2_age_fair_voice` and `p3_role_quartet`; **`p4_loop_lora_real_r4` rejected** (`11/16` adults / `4` mute, `focus6@8k = 0.6921` vs `0.6862`).
6. **`resident = 64` Probe (`H46`), Completed `Wave Q` (`3 / 3`, `H47`) & Live `q4_p1_quota_24_8` (`repo_v23`):**
   - `run_resident_probe_r4.py` (`CPU max_logit_diff = 0.0`) proved `resident = 32`'s Pass-1 `h = 0` vote clips `78.4%` of later-pass router mass (`88.4%` of newborns), and zero-shot `FolderEvaluator` testing of `p1` at `resident = 64` unlocked **`-0.0235 nats` @8k (`0.7989`) and `-0.0257 nats` R3-retention (`0.7980`)**.
   - `Wave Q` (`stageQ_waveQ_v22_results.json`) completed `3/3`: rejected `q1_awake_uniform` (`12/16` adults < `14/16`) and `q2_p1_recomb16` (`13/16` adults, `0.8354` R3-ret), and proved **`(train 32, eval 64)` (`0.7989` @8k, `0.7980` R3-ret) decisively beats `(train 64, eval 64)` (`q3`: `0.8195` @8k, `0.8359` R3-ret, `-30%` speed)** due to magnitude-invariant `Muon` stepping marginal tail veterans (`1.53×` median weight drift, `2.40×` at `p10`).
   - `q4_p1_quota_24_8` (`stageQ_q4_quota24_8_v23_results.json`, `R-Q4` falsified) regressed `R3_ret` (`0.8349` @32, `0.8144` @64), locking `deep_reserve = 0`. Dress rehearsal `d_auto_p1` (`stageD_auto_v24_results.json`, `H48`) approved `--lane-schedule auto` (`14/16` adults, `1,690.7 char/s`, `R4@8k = 0.8015` @64, `8.4%` `sv-web` floor verified), `r4_step_bottleneck_audit_2026-11-24.json` (`H49`) proved `93.98%` pure GPU compute at `ctx = 8,192` (`0` disk reads at `--ram-capacity 850`), and bonus arm #47 `d2_p1_muon_shield` (`stageD_muon_shield_v25_results.json`, `R-D2` falsified: `13/16` adults, `R3_ret = 0.8271` @32 / `0.8067` @64, `H50`) sealed clean **`repo_v22`** across all `47 / 47` arms.
7. **`Wave G` Phase 4 Guild Recombination Suite (`5 / 5` Arms Complete `2026-11-30`, `run_r4_waveG_v26.py`, `stageG_waveG_v26_results.json`, `H51–H52`) & Live `Wave M` Evolutionary Mutation Suite (`5` Arms, `run_r4_waveM_v27.py`):**
   - Anchored to an atomic live Round 4 snapshot (`base_weights_r4fas1_648` at `381.72M` B, `648` experts, zero-shot `@64 comp18@8k = 0.7084`), `Wave G` proved **`g3_guild_k24_m4` (`guild_voice K=24, m=4, orth=0.30, orphan=0`)** beats global recombination (`g1` `0.7139`, `g2` `0.7130`) and `g0` (`0.7097`, disqualified on `8/16` mute) across `@64` `comp18@8k` (`0.7111`, `13/18` lanes better than `g1`), `focus6@8k` (`0.5220`), `new7@8k` (`0.7415`), `16/16` active adults (`>= 1.0%`), and `N_eff = 439.94`, while `g4` (`m=3`, `0.7115`) exposed sibling router crowding (`max_cos = 0.915`, max `0.967`).
   - `Wave M` (`repo_v27`, `m1..m5`) runs `18,000`-step single-variable arms with `g3` as `r = 0` control, sweeping `Drop-Upcycling` `r ∈ {0.10, 0.25, 0.50}`, Sutton/Dohare top-half protected `r = 0.25` (`m4`), and QR router nullspace fan-out `β = 0.35` (`m5`, ETA `~2026-12-02 22:40 CET`).

---

## 3. Key Files in This Directory

- **`practice.py`** — Bilingual UTF-8-safe, adaptive `Loop Practice` module (`H23`, `H35–H36`).
- **`titans.py`** — Causal 1×-ingestion `Titans-MAG` fast-weight memory module (`H25`, `H36`, falsified in `F4` / `H42`).
- **`build_and_verify_repo_v20.py`**, **`setup_r4_frozen19_corpus.py`**, **`run_r4_finalists_v20.py`**, **`launch_finalists_v20.py`** — Builder, 7-gate verifier, hardlink corpus freezer, and orchestrator for the `F0a–F5` finalist suite (`repo_v20/`).
- **`run_r4_waveP_v21.py`**, **`stageP_waveP_v21_results.json`** — Orchestrator and complete 5-arm results for `Wave P` (`repo_v21`, `H45`).
- **`run_resident_probe_r4.py`**, **`resident_probe_waveP_p1_2026-11-22.json`**, **`run_r4_waveQ_v22.py`**, **`stageQ_waveQ_v22_results.json`**, **`run_r4_waveQ_q4_v23.py`**, **`stageQ_q4_quota24_8_v23_results.json`**, **`run_r4_auto_dress_v24.py`**, **`stageD_auto_v24_results.json`**, **`r4_step_bottleneck_audit_2026-11-24.json`**, **`run_r4_muon_shield_v25.py`**, **`stageD_muon_shield_v25_results.json`** — Depth-starvation probe (`H46`), `Wave Q` (`H47`), `q4` + `auto` dress rehearsal (`H48`), `py-spy`/GPU bottleneck audit (`H49`), and `Muon` veteran tail-shield runner + results (`repo_v25`, `H50`).
- **`run_r4_waveG_v26.py`**, **`stageG_waveG_v26_results.json`**, **`run_r4_waveM_v27.py`** — Phase 4 Guild recombination runner + complete 5-arm `@32`/`@64` results (`repo_v26`, `H51–H52`), and evolutionary birth mutation runner (`repo_v27`, live).
- **`s1_*.json`**, **`s2_*.json`**, **`stageB_synergy_results.json`**, **`stageC_upstream_results.json`** — Frozen JSON evaluation artifacts from Stages 1, 2, B, and C.
