# Controlled Benchmark Suites (`benchmarks/`)

> **Part of:** [Husets mini-AGI](../README.md) · **Last updated:** 2026-11-20  
> **Summary:** Reproducible harnesses, frozen evaluation JSON artifacts, and multi-wave experiment orchestrators used to validate hardware tuning, expert pruning, orthogonal niche birth, inter-round generalization, and Round 4 architectural upgrades.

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
4. **[`mellantest/`](mellantest/)** — **Locked Inter-Round Generalization Suite (`H22`, [`mellantest-R2.json`](mellantest/mellantest-R2.json)):**
   - Evaluates sealed end-of-round weights (`step 1,961,489`, `496` experts) with zero test-time weight updates on **100 Victorian books (`PG19 frozen = 1.9189 bits/byte` vs upstream `1.9950 bits/byte`)**, `enwik9 frozen` (`2.0714 bits/byte`), and the 12 frozen Round 3 lanes (`comp11 = 1.0546 nats`).
5. **[`r4_code_bench/`](r4_code_bench/)** — **36-Arm Round 4 Architectural Suite (`F0a–F5`, 100% Complete, `H23–H44`) & `Wave P` (`repo_v21`, Live):**
   - Strictly variable-isolated evaluation of `context 4096 → 8192`, `DynMoE` Orphan-guided birth, adaptive UTF-8-safe `Loop Practice`, slot-safe `--grad-accum 2`, zero-sync halting (`--skip-train-halt-sync 1`), `Titans-MAG` fast weights, `OpenFable` per-loop `LoRA(r=8)`, and `Wave P` awakened parent-selection policies (`P0..P4`). See [`r4_code_bench/README.md`](r4_code_bench/README.md) for full details and result tables.
