# 🧪 Round 4 Architectural Benchmark Suite (`benchmarks/r4_code_bench/`)

While `Woody` trains Round 3 in production, `Labb` (`RTX 3060 12GB`) runs a strictly variable-isolated 3-stage scientific evaluation (**Stage A: Single-Variable Isolation → Stage B: Multi-Parameter Synergy → Stage C: Extended Candidate Run**) starting from the frozen Round 3 step-0 pool (`481` adult experts after `SET_A`).

## Included Reference Modules & Completed Result Files

- **`practice.py`** — Bilingual UTF-8-safe `Loop Practice` module (`H23`, adapted from upstream `E56–E59` with guards against cutting mid-multibyte Swedish UTF-8 sequences `å/ä/ö` `0xC3`).
- **`titans.py`** — Zero-initialized `Titans-MAG` chunkwise episodic fast-weight memory `(M, S)` (`H25`, adapted from `Titans` `arXiv:2501.00663` using our `newtonschulz5` orthogonalization on surprise gradients across `4,096`-byte window boundaries).
- **`s1_arm0_baseline_v15.json`** — `3,000`-step frozen-pool (`k=0`) baseline (`comp11 = 0.8636`, `29/72` loops).
- **`s1_arm1_loop_practice_8.json`** — `every=8, lambda=0.50` (`comp11 = 0.8746`, **`3/72` loops = `-90%`**, reversed self-reinforcement slope `0.671 → 0.597`).
- **`s1_arm2_loop_practice_12.json`** — `every=12, lambda=0.50` (`comp11 = 0.8655`, **beats baseline on Cohort 3 New R3 Lanes `0.6024` vs `0.6083`**, **`7/72` loops = `-76%`**, preserves `99.5%` / `99.0%` legitimate variable copying in Swedish/English math).
- **`s1_arm3_ctx8192.json`** — Initial `context 8192` probe on `32 KB` shards (exposed the `FolderEvaluator(cfg.block)` vs `ctx_now` initialization bug fixed in `repo_v17`).
- **`s2_arm0_lifecycle_v15.json`** — `18,000`-step (`36.86M` chars) 3-Phase Lifecycle baseline (`6k` Grow + `6k` Live Swap + `6k` Maturation `k=0`): **`comp11 = 0.8279`**, **`7/8` (`87.5%`) adult survivors** (`4/4` Phase 2 swap replacements survived!), `23/72` loops.
- **`s2_arm1_lifecycle_v16.json`** — `18,000`-step 3-Phase Lifecycle with `every=12, lambda=0.50`: **`8/8` (`100%`) adult survivors (`min_rec = 1.60%`, `gate = +0.0313`)** and **`2/72` loops (`-91.3%`)**, while `comp11 = 0.8853` revealed cumulative gradient-norm pressure invisible at `3,000` steps (`+0.0019`), directly motivating `lambda ∈ {0.25, 0.35}` in Stage 3.
