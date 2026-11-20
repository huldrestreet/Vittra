# Diagnostic, Corpus & Telemetry Tools (`tools/`)

> **Part of:** [Husets mini-AGI](../README.md) · **Last updated:** 2026-11-20  
> **Summary:** Guide to the evaluation scripts, expert-pool probes, corpus hygiene gates, curriculum meters, phase watchers, and plotting utilities in `tools/`.

*(Note: Script filenames created during active Round 3/4 operations retain their original names for backward compatibility with existing benchmark runners and automation logs.)*

---

## 1. Benchmark & Standard Evaluation Harnesses
- **`eval_pg19.py`** — Frozen-weight out-of-distribution evaluation over 100 `PG19` books (`41.29M` bytes, `bits/byte`).
- **`measure_enwik9.py`**, **`measure_enwik9_adapt.py`**, **`measure_enwik9_gpt2.py`** — Frozen and online-adapting `enwik9` byte-level compression benchmarks plus GPT-2 baseline comparison.
- **`measure_heldout.py`**, **`cl_control.py`**, **`chess_legality.py`** — Continual-learning domain rotation and structural legality probes.
- **`ab_pool.py`** — Short paired A/B pool probe inherited from upstream.

## 2. Expert Pool Anatomy, Routing & Lifecycle Operations
- **`expert_anatomy.py`**, **`expert_similarity.py`**, **`expert_grid.py`**, **`birth_probe.py`** — Inspect per-expert router row norms, pairwise cosine geometry (`routers.npz`), output gates, and newborn admission trajectories.
- **`trunk_anatomy.py`**, **`trunk_diagram.py`**, **`latent_flow.py`**, **`depth_proposal.py`**, **`capture_routing.py`** — Recurrent trunk hidden-state trajectory, PonderNet halting-depth distribution, and per-loop routing analysis across passes `1..24`.
- **`fasvakt_runda3.py`** — Fail-closed, `flock`-guarded daemon managing atomic `config.yaml` phase transitions (`Phase 2 → Phase 3 k:0`, `Phase 5 → Phase 6 k:0`) on live `read_chars` thresholds without restarting `train.py`.
- **`frys_r3_fas3.py`** — Three-way SHA-256 checkpoint archiver (`weights/`, `experts/`, `optim.npz`, `manifest.json`, `SHA256SUMS.txt`, `chmod a-w`).
- **`vram_probe.py`**, **`grad_memory.py`**, **`clip_probe.py`**, **`device_check.py`** — Worst-case 24-loop VRAM stress testing, gradient-norm diagnostics, and CUDA/ROCm device verification.

## 3. Corpus Hygiene, Readability & Curriculum Gates
- **`intagsgrind.py`** — Fail-closed corpus intake gate v2 enforcing `MIN_SHARD = 8,192 B`, positional `(moment, register)` held-out stratification (`>= 30` whole `4,096`-token blocks), zero train/val overlap, and atomic no-glob directory replacement.
- **`niva_meter.py`** & **`niva_lint.py`** — Readability and developmental grade-band meters (`LIX` & `OVIX` + abstract-noun density for Swedish; `Flesch-Kincaid Grade` for English; `10/10` built-in self-test) calibrated against easy-to-read Swedish benchmarks (*8 Sidor*).
- **`amnes_tackning.py`** & **`laroplan/`** — Curriculum coverage matrices measuring training and `cl_val` coverage against Swedish `Lgr22` (Grades 4–6) and UK `KS2` (`en_ks2_maths.json`, `en_ks2_science.json`, `en_ks2_computing.json`, `en_ks2_hist_geo.json`).
- **`mal_uppfyllnad.py`**, **`mal_uppfyllnad2.py`**, **`utvardera_lane.py`** — Per-lane character/byte counters and `INDEX.jsonl` provenance auditors (`r3-*` vs net-new Round 4 material).
- **`dedup_lane.py`**, **`ompack_eot.py`**, **`sla_ihop_paket.py`**, **`aterstall_clval.py`**, **`synka_rapport_heldout.py`**, **`gallra_niva.py`**, **`stada_svso.py`**, **`ta_bort_aritmetik.py`**, **`html_avkoda_lane.py`**, **`leta_think.py`**, **`reasoning_extrakt.py`** — Stream cleaners, `<|endoftext|>` repackers, camelCase navigation splitters, and `<think>` special-token normalizers.
- **`svwiki_till_lane.py`**, **`svwiki_web.py`**, **`simplewiki_edu.py`**, **`standard_ebooks.py`**, **`oasst2_chatt.py`**, **`smoltalk_chatt.py`**, **`ell_chatt.py`**, **`ell_amne.py`**, **`dolci_amne.py`** — Source extractors and formatters for open encyclopedic, literary, educational, and dialogue datasets.

## 4. Telemetry Visualization & Repository Hygiene
- **`plot_dashboard.py`**, **`plot_fork_v12_evolution.py`**, **`plot_experts.py`**, **`plot_expert_similarity.py`**, **`plot_routing.py`**, **`plot_progress.py`**, **`plot_run.py`**, **`plot_scaling.py`**, **`plot_training.py`**, **`draw_layers.py`**, **`animate_*.py`** — Telemetry chart and routing animation generators.
- **`export_history.py`**, **`run_history.py`**, **`rebuild_self_knowledge.py`**, **`refresh_readme.py`** — Run-log exporters and summary utilities.
- **`check_public_hygiene.py`** — Mandatory pre-commit scanner verifying zero internal IPv4 addresses/octets, zero local host/private vault paths, and zero credentials across all tracked text files (`--sanitize` supported).
