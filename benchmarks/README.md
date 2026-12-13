# Controlled Benchmark Suites (`benchmarks/`)

> **Part of:** [Vittra](../README.md) · **Last updated:** 2026-12-13  
> **Summary:** Reproducible harnesses, frozen evaluation JSON artifacts, behavioral exams, and multi-wave experiment orchestrators (`101` controlled arms, `H1–H56`) used to validate hardware tuning, expert pruning, orthogonal & Guild niche birth, inter-round generalization (`Mellantest-R2/R3/R4a`), behavioral/external benchmarks (`Skolprov v1` & `EuroEval`), and Round 4/5 engine upgrades.

---

## Directory Overview

1. **[`hardware_baseline/`](hardware_baseline/)** — Hardware, power-limit, memory-clock, and `AdamW → Muon` kernel throughput benchmark runner (`labb_baslinje_benchmark.py`, experiments `H1–H3`).
2. **[`prune_bench/`](prune_bench/)** — **8-Arm Pruning & Youth-Protection Suite (`H11–H12`, `36.9M` chars/arm):**
   - `rank_experts_r3.py` — 15× card-membership-accelerated 88-block Per-Lane Slot-Exclusion (`_exclude_pos`), which isolated Round 1 math brake `uid 45` (`-0.0259 nats` on `en-matte-r3`).
   - `run_stage1_12swaps.py` — 8-arm runner comparing `recent`, frozen ablation queues, `Arm 2 (live)` GPU ablation, `noswap` counterfactual mirror, and `150M` vs `1.61M` youth protection.
   - `ablate_sets.py` & `ablate_sets.json` — Cumulative multi-expert step-0 ablation verification (`496 → 481`).
   - `final_exam_eval.py` & `summarize_arms.py` — Disjoint held-out exam (`guard`-separated from ranking blocks).
3. **[`birth_bench/`](birth_bench/)** — **Two-Part 11-Arm Birth & Multi-Variable Suite (`H15–H20`, `Arm 0..6` + `mv1..mv4`):**
   - `run_birth_bench_all.py` — `12,000`-step Birth Phase (`+8` pioneers) followed by `9,000`-step `k=0` unsupported Adult Maturation Phase.
   - `final_exam_eval_birth.py` & `final_exam_all11_results.json` — Complete metrics establishing our Two-Speed Niche Strategy (`MV3: 8p + B1 + orth=0.85` for Phases 1–2 and `MV4: 4p + B1 + orth=0.30` for Phases 4–5, both achieving `8 / 8 = 100%` adult survival).
4. **[`mellantest/`](mellantest/)** — **Locked Inter-Round Generalization Suite (`H22`, `H50`, [`mellantest-R2.json`](mellantest/mellantest-R2.json) & [`mellantest-R3.json`](mellantest/mellantest-R3.json)):**
   - Evaluates sealed end-of-round weights (`R2` at `step 1,961,489` / `496` experts; `R3` at `step 4,007,041` / `600` experts, `@32` & `@64`) with zero test-time weight updates on **100 Victorian books (`PG19 frozen`: R2 `1.9189 BPB`, R3 `@64` `1.9533 BPB` vs upstream `1.9950 BPB`)**, **`enwik9 frozen` (R2 `2.0714 BPB` → R3 `@64` `1.8314 BPB`, `-0.2400 BPB`)**, and frozen round lanes (R3 `comp11 @64 = 0.7013 nats`).
5. **[`r4_code_bench/`](r4_code_bench/)** — **Completed `47`-Arm Round 4 Engine Suite (`repo_v20–v25`, `H23–H50`), Completed `5`-Arm `Wave G` Guild Suite (`repo_v26`, `H52`) & Live `5`-Arm `Wave M` Evolutionary Mutation Suite (`repo_v27`):**
   - Strictly variable-isolated evaluation of `context 4096 → 8192`, `DynMoE` Orphan-guided birth, adaptive UTF-8-safe `Loop Practice`, slot-safe `--grad-accum 2`, zero-sync halting (`--skip-train-halt-sync 1`), `Titans-MAG` (rejected), `Loop-LoRA(r=8)` (rejected in `R4-Wave-P`), `R4-Wave-P` awakened voice-weighting (`p1` winner), `2×2` `(train 32, eval 64)` `Muon` resident asymmetry (`Wave Q`), `d_auto_p1`, `py-spy`/CUDA step profiling (`93.98%` pure GPU compute), **`Wave G` local Guild recombination (`g3_guild_k24_m4` winner)**, and completed **`Wave M/M2/M3` (`16/16` arms → `m5_router_nullspace35` locked for R4 Phase 4–5)**. See [`r4_code_bench/README.md`](r4_code_bench/README.md).
6. **[`r5_code_bench/`](r5_code_bench/)** — **Completed Round 5 Engine Suite (`Wave N + O` `2³` Cube & `R5-Wave-P` Sparrow `2×2`, `14` arms, `H55–H56`):**
   - Environment-parameterized runners (`run_r5_waveN_v28.py`, `run_r5_waveO_v29.py`, `run_r5_waveP_v30.py`) and raw result JSONs locking **`o4_BC@12k + Muon NS5`** (`chunk=4096, grad_accum=1, context_end=12288`, no PID, no Polar Express). See [`r5_code_bench/README.md`](r5_code_bench/README.md).
7. **[`skolprov/`](skolprov/)** — **Frozen Bilingual Behavioral Exam (`Vittra Skolprov v1`, `62` tasks):**
   - Execution-tested Python, cold arithmetic, Swedish↔English translation, 8k context recall, and prose fluency (`--self-test` verified in CI). Raw outputs and summaries live in [`mellantest/`](mellantest/).
8. **[`euroeval/`](euroeval/)** — **Read-Only OpenAI-Compatible EuroEval Bridge (`vittra_openai_server.py`):**
   - Byte-level `/v1/completions` + `/v1/chat/completions` server with `top_logprobs` and special-token (`256..264`) handling (`--self-test` verified in CI). See [`euroeval/README.md`](euroeval/README.md).
