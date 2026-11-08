# 📏 Measurement Discipline & Repository Conventions (`conventions.md`)

1. **Speed Measurements Require a Known Window (`>= 30–45 min`) and Checkpoint Control:**
   - Never cite a single cherry-picked `reading char/s` line or a 10-minute cold-cache burst. Derive wall-clock throughput from `Δread_chars / Δt` across steady-state checkpoints and report whether `AutoGrow` birth-flushes occurred during the window (`H4`).
2. **Distinguish the Three Usage Metrics in `PagedPool` (`paged.py`, `pool.py`):**
   - `recent[e]`: EMA (`usage_steps = 1000`) of **training forwards** that admitted expert `e` onto the 32-slot GPU card (`sum(recent) = 32.0`). `recent[e] * 100` is the per-chunk card-admission probability in percent; `recent[e] / 32.0` is the share of the 32 card slots (`usage_share()`).
   - `use[e]`: Cumulative **`token × pass` evaluations** routed through expert `e`. `Δuse[e] / Δuse_pool` is the exact compute share over any step interval, completely immune to held-out `check()` slot swaps.
   - `admits[e]`: Cumulative VRAM slot swaps (`added`), which also increment during `check()` held-out evaluations because `_place()` updates `admits` outside `if self._trains:`.
3. **Never Run CPU `build_paged()` or `model(x)` on a 32 GB Rig While GPU Training Is Active:**
   - Instantiating a second `PagedPool` on CPU saturates AVX2 threads and allocates a second expert cache, risking OOM (`exit=-9`). Read `manifest.json`, `expert_history.jsonl`, `routers.npz`, and `experts/e*.npz` directly with `json` / `numpy`, and run full GPU exams (`final_exam_eval*.py`) sequentially with `ram_capacity=128` + explicit `pool.tiers.ram.clear()` and `pool._sites = []`.
4. **Public Hygiene Gate (`tools/check_public_hygiene.py`):**
   - Every commit in this repository must pass `python3 tools/check_public_hygiene.py` with `0` findings (no internal IPv4 addresses, no credentials/keys, no private system paths, and no raw personal texts).
