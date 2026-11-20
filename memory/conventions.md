# Measurement Discipline & Repository Conventions (`conventions.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Standing invariants for throughput measurement, `PagedPool` usage telemetry, byte-vs-character accounting, controlled benchmark validity, cryptographic shard verification, and public repository hygiene.

---

## 1. Throughput & Hardware Telemetry

1. **Steady-State Window Requirement (`>= 30–45 min`):**
   - Never cite a single cherry-picked `reading char/s` log line or a 10-minute cold-cache burst. Always compute wall-clock throughput from `Δread_chars / Δt` across multiple steady-state checkpoints and state explicitly whether `AutoGrow` birth-flushes or live-ablation swaps occurred inside the window (`H4`).
2. **Safe Inspection Alongside Active GPU Training:**
   - Never instantiate a second CPU `build_paged()` or `model(x)` process on a host while GPU training is running; allocating a second expert cache saturates memory bandwidth and risks OOM (`exit -9`). Inspect live runs strictly via read-only parsing of `manifest.json`, `expert_history.jsonl`, `prune_decisions.jsonl`, `routers.npz`, and `samples.txt`. When running sequential standalone GPU exams (`final_exam_eval*.py`), cap `ram_capacity=128` and explicitly clear `pool.tiers.ram.clear()` and `pool._sites = []` between checkpoints.

---

## 2. The Three Expert Usage Metrics in `PagedPool` (`minagi/paged.py`, `minagi/pool.py`)

Never conflate card admission probability, token-pass compute share, and cumulative swap counts:

- **`recent[e]` (Card Admission EMA):** Exponential moving average (`usage_steps = 1000`) of **training forward chunks** that admitted expert `e` onto the 32-slot GPU card (`sum(recent) == 32.0`). Thus `recent[e] * 100` is the per-chunk card-admission probability in percent (`0..100%`), and `recent[e] / 32.0` is expert `e`'s share of the 32 active VRAM slots (`usage_share()`).
- **`use[e]` (Exact Token × Pass Compute):** Cumulative `token × recurrent_pass` evaluations routed through expert `e`. Over any interval `[t0, t1]`, `Δuse[e] / Σ Δuse` measures exact compute share and is completely immune to validation slot swaps. Shannon effective pool breadth `N_eff(Δuse) = exp(H(p))` computed on `Δuse` over a `~60M`-character window is our primary ecological diversity metric (`463.0 / 600` peak in Round 3 Phase 6).
- **`admits[e]` (Cumulative VRAM Loads):** Total times expert `e` was swapped into VRAM (`added`). Note that prior to `repo_v20` (`H36` Bug 4), `_place()` incremented `admits` and updated `last_seen` during `eval()` checks as well; from `repo_v20` onward, `admits`, `ever`, and `last_seen` are strictly guarded under `if self._trains:`.

---

## 3. Units, Loss Aggregates & Sample Diagnostics

1. **Bytes vs. UTF-8 Characters (`H43` Unit Rule):**
   - `train.py`'s `read_chars` counter and `du -sb` measure **raw UTF-8 bytes** (`3,033.27M` bytes in Round 3), whereas Swedish multibyte diacritics (`å, ä, ö` = 2 bytes) make true decoded character count ~3% smaller (`2,945.05M` UTF-8 characters in Round 3 vs `3,035.35M` UTF-8 characters in Round 4). Always verify and state whether a corpus comparison is in `bytes` or `UTF-8 chars` before computing growth percentages.
2. **Primary Competence Aggregate (`comp11` / `comp18` vs. `HO12` / `HO19`):**
   - Small, multi-epoch cultural lanes (`huset-r3` at `2.28M` bytes / `53` epochs; `huset-r4` at `0.57M` chars) exhibit `2.5×` higher block-to-block variance and natural de-memorization swings (`H26c`, `H28f`, `H38`). Always use **`comp11`** (the 11 Round 3 competence lanes excluding `huset`) or **`r4_comp18`** (the 18 Round 4 competence lanes excluding `huset-r4`) as the primary optimization and governor signal; report `HO12` / `HO19` alongside for completeness.
3. **Cold First-Line Argmax vs. Warm Continuation (`H26a`, `H39`, `H43`):**
   - In a 32-slot paged MoE, a short 8-word cold prompt for a `2%`-floor lane may emit its very first token before domain-specialist experts are paged into VRAM (or flip on a knife-edge `argmax` tie when reading shares shift), while self-generated follow-up problems two lines later score `92–96%` accurate at unchanged held-out loss. Always score `first_answer_correct` and `continuation_correct` separately, and never diagnose catastrophic forgetting from a single greedy 1-word prompt without checking the lane's 30-block held-out curve.

---

## 4. Controlled Benchmark Validity Rules (`H29` & `H36`)

1. **Strict Single-Variable Isolation (`Stage A → Stage B → Stage C`):** Every candidate mechanism is first tested as **one isolated change** against a flags-off control on the exact same `repo_vXX` snapshot, corpus hardlink tree, `--shuffle-seed`, `--passage`, and learning-rate trajectory (`--plasticity-fresh 1`).
2. **Zero-Shock Step-0 Equivalence:** New recurrent or routing modules must be zero-initialized (`max_logit_diff == 0.0` at step 0 on a loaded checkpoint) and guarded in `takes_muon` so 1D/gate/low-rank adapters stay on `AdamW`.
3. **Pre-Registered Decision Gates & Noise Floors:** Decision thresholds (`R-F0..R-F5`, `R-P1..R-P4`) are written before launching an arm wave and calibrated against measured replica noise (`rms ≈ 0.0019 nats`, `2σ ≈ ±0.004 nats` on `18k` lifecycle arms; `H29b`). A `3,000`-step frozen-pool run is only a harm screen; benefit of zero-initialized parameters requires `18,000–54,000` steps.
4. **Fixed Prompt Lists Within a Wave:** 8-gram repetition (`samples_rep8`) is only comparable across arms sharing the exact same `samples_extra_*.txt` prompt set (`H36` Bug 7).

---

## 5. Corpus Integrity & Public Hygiene

1. **Dual-Hash Shard Locking (`concat_sha256` + `pack_sha256`) & Fail-Closed Self-Test:**
   - Every frozen lane is locked by both its full-stream digest and the SHA-256 over its ordered per-shard digests, plus `verifiera_lane_r4.py --grind --självtest` (which injects synthetic train/val leaks and arithmetic errors into a writable temp copy to prove the verifier fails closed even when production shards are `chmod a-w`).
2. **Public Hygiene Gate (`tools/check_public_hygiene.py`):**
   - Every commit in this repository must pass `python3 tools/check_public_hygiene.py` with `0` findings: zero internal IPv4 addresses or host octets, zero credentials/tokens, and zero private vault or local home paths.
