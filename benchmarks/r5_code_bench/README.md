# Round 5 Code Bench (`benchmarks/r5_code_bench/`)

Controlled single-GPU (`RTX 3060 12 GB`) factorial experiments evaluating Round 5 engine candidates against the locked 20-lane Round 5 corpus (`2.97B` chars) starting from `base_weights_r4_fresh_720`.

## Files

- `run_r5_waveN_v28.py` — Runner for **Wave N** (`repo_v28`): `n0_baseline_r5`, `n1_pid_balancer`, `n2_chunk4096`, `n3_ctx16k`, `n4_loop_step_mod`.
- `stageN_waveN_v28_results.json` — Raw results from Wave N (`5` arms).
- `run_r5_waveO_v29.py` — Runner for **Wave O** (`repo_v29`): completes the `2³` factorial cube (`o1_n2c_mat6000`, `o2_AB`, `o3_AC`, `o4_BC`, `o5_ABC`).
- `stageO_waveO_v29_results.json` — Raw results from Wave O (`5` arms).
- `run_r5_waveP_v30.py` — Runner for **`R5-Wave-P`** (`repo_v30`, COMPLETE): `2×2` Sparrow (`arXiv:2611.31513`) × Polar Express matrix on locked `o4_BC@12k`.
- `stageP_waveP_v30_results.json` — Raw results from `R5-Wave-P` (`4` arms: Polar Express rejected `+0.0129 nats`, Sparrow neutral `+0.0007`, **`o4_BC@12k + Muon NS5` LOCKED**).
- `stageQ_waveQ_v30_results.json` — Raw results from **`R5-Wave-Q`** (`5` Phase 1–2 pioneer arms: `q0_m5_control` `0.85132` beat all 4 pioneer variants by `-0.0042` to `-0.0058 nats` → **`m5_router_nullspace35` LOCKED**).
- `stageR_waveR_v31_results.json` — Raw results from **`R5-Wave-R`** (`Answer-Only Weighting` `2×` & `4×`: `2×` neutral breadth `0.85068` & `-0.224 nats` on `sv-matte` answer-only; `4×` rejected at `0.86100`).
- `post_waveR_controls_20261215.json` — Post-Wave-R controls: `q0` baseline `answer_eval` + matched streaming `512 B` / `2048 B` / `4096 B` causal chunk audit (`q0` beats `n0` by `-0.01337 nats` at `512 B`; isolated `o1` beats `n0` by `-0.00377`).
- `stageS_waveS_v230_results.json` — Raw results from **`R5-Wave-S` (Bänk B — Phase 4–5 expert variants on consolidated `v2.3.0`)**: `3/3` arms reached full `context_now = 12,288` (`s1_m5_jitter20 = 0.82347`, `s2_m5_drop05 = 0.82379`, `s3_m5_guild12 = 0.82474`, `~2,250 char/s`, `16/16` awake).
- `needle_R4a_20261215.json` — `R4a-720` (`chunk=2048`, `ctx=8k`) Needle-in-a-Haystack baseline (`512 → 8,000 B`, `2k→4k` cliff `2.45 → 4.15`).
- `ctx12k_audit_20261217.json` — `12k` Context Ladder + Needle-in-a-Haystack (`512 → 12,000 B`) + matched `8192/4096` audit on `s1_m5_jitter20`: `12k` (`0.8481`) beats `8k` (`0.8651`) by `-0.0170 nats`, Needle NLL improves `-0.83 nats` at `6k–8k` (flat through `12k`), and `s1` beats `q0` by `-0.0259 nats` at matched `8192/4096`.
- `part1_parity_causal_grok_20261217.json` — Pre-R5 verification pack: `v2.3.0` vs `repo_v28` parity (`Δ = +0.000173`), strict causal curve down to `chunk = 1` (`s1` beats `n0` by `-0.0178 ± 0.0457` at `chunk=1`), and falsified eval-only `pass ≥ 2` slot reservation (`+0.00552` worse).
- `r5_leakage_audit_20261217.json` — Automated Cross-Round Leakage Audit (`tools/check_cross_round_leakage.py`): `20/20` R5 val lanes PASS (`17/20` at `0.000%`, max `0.610%`).
- `stageT_noisefloor_v230_results.json` — **`R5-Wave-T` 3-seed noise floor** on consolidated `v2.3.0` (`seed 0/1/2` varying both `--seed` and `--shuffle-seed`): `mean = 0.83105 ± σ = 0.00807 nats` (`2σ` decision threshold `= 0.0161 nats`); `Skolprov v2` 3-seed `MC = 52.1% ± 5.5%`.
- `stageU_mattecheck_v230_results.json` — **`R5-Wave-U` 1-arm balanced R5 math diet validation** (`u1_matte_balanced_seed0` vs `s1` at identical `seed=0`): `comp19 = 0.82326` (zero breadth cost), `Skolprov v2` **`Math 36.5% → 58.0%`** (`sub 6% → 56%`, `div 12% → 58%`, `add 94%`) and **`MC 54.2% → 62.5%` (ATH)**.

## Start Pool & Prune Alignment Note

All arms start from `base_weights_r4_fresh_720` (`720` experts). During the `36.86M`-character benchmark window with `--grow-k 0` and active pruning, arms settle at `704` experts (`16` prunes) when maturation matches the `chunk=2048` / `mat=6000` step horizon (`n0`, `n1`, `n3`, `o1–o5`). Arm `n2_chunk4096` ran before `--maturation-after-steps 6000` was halved to match the `2×` larger chunk, resulting in `24` prunes (`696` experts) — which is why `o1_n2c_mat6000` (`704` experts) serves as the clean `B`-corner `(0,1,0)` in the `2³` Yates analysis.

## Running Locally

All runners are parameterized via environment variables (no hardcoded host paths):

```bash
VITTRA_R5_BENCH_DIR=/path/to/r5_code_bench \
VITTRA_R5_VAL_DIR=/path/to/runda5_cl_val \
VITTRA_PYTHON=/path/to/venv/bin/python \
python3 benchmarks/r5_code_bench/run_r5_waveO_v29.py
```
