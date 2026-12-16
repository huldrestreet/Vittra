# Vittra Version & Provenance Map (`VERSION.md`)

> **Last updated:** 2026-12-15  
> Maps the repository's packaging version, root reference engine, production lifecycle fork revisions, and sealed checkpoints so external readers can trace which engine produced each published result.

## Engine & Fork Provenance

| Artifact / Label | Version | Location / Host | Scope & What It Produced |
|---|---|---|---|
| **Python package (`pyproject.toml`)** | `2.3.0` | Repo root (`minagi/`, `train.py`, `serve.py`) | **Consolidated Round 5 Production Engine** (`o4_BC@12k`, `Muon NS5`, `m5_router_nullspace35`, `Loop Practice`, `--answer-loss-weight`, `--eval-chunk`, `IncrementalByteDecoder` UTF-8 streaming in `serve.py`, `configs/r5_production.yaml`). |
| **Round 3 Sealed Production Engine** | `v1.5` | Repo root + `configs/r3_production.yaml` | Produced sealed `archive-runda3-final-4007041` (`step 4,007,041`, `600` adult experts, `138.08%`, `Mellantest-R3`). |
| **Round 4 Code Bench Snapshot** | `repo_v20` | `benchmarks/r4_code_bench/repo_v20/` | Frozen R4 benchmark snapshot (`minagi/practice.py`, `Loop Practice`, `ctx 8192`). |
| **Round 4 Phases 1–3 Production** | `repo_v22` (`v2.2`) | `Woody` + `configs/r4_phase3_sealed.yaml` | Produced sealed `archive-runda4-fas3-75pct-step5156645` (`step 5,156,645`, `720` experts, `75.05%`, `Mellantest-R4a`). |
| **Round 4 Phase 4–5 Production (LIVE)** | `repo_v28` (`v2.8`) | `Woody` + `configs/r4_phase4_live.yaml` | Active Phase 4 run (`720 → 800` experts) with locked `m5_router_nullspace35` (`guild_voice K=24, m=4, orth=0.30, jitter=0.35`) and H52a–c fixes. |
| **Round 5 Engine Bench — Wave N / O** | `repo_v28` / `repo_v29` | `Labb` + `benchmarks/r5_code_bench/` | Completed `2³` factorial cube (`n0–n4`, `o1–o5`), locking `o4_BC@12k` (`--chunk 4096 --grad-accum 1 --context-end 12288`, no PID). |
| **Round 5 Optimizer Bench — `R5-Wave-P`** | `repo_v30` | `Labb` + `benchmarks/r5_code_bench/run_r5_waveP_v30.py` | Complete `2×2` Sparrow × Polar Express matrix (`4/4` done): Polar Express rejected (`+0.0129 nats`), Sparrow neutral (`+0.0007`), **`o4_BC@12k + Muon NS5` LOCKED**. |

## Sealed Checkpoint Anchors

| Milestone | Archive Name | Step | Experts | Key Hash |
|---|---|---:|---:|---|
| **Round 3 Final** | `archive-runda3-final-4007041` | `4,007,041` | `600` | Archive SHA-256 `c17396d52355cf4ec7d56e8237370c16ac22dd2f635589b31dd7856754398d45` |
| **Round 4 Phase 1–3 (`R4a`)** | `archive-runda4-fas3-75pct-step5156645` | `5,156,645` | `720` | `weights/core.npz` SHA-256 `fb0e04ab8a5e71bee4d630eeee3b8265493277754713996bde77332c2b419da3` |

## Note on Root Code vs. Active Lab/Production Forks

The root `minagi/` and `train.py` now contain the **consolidated Round 5 production engine (`v2.3.0`, tagged `v2.3.0-r5-engine`)**, verified by CPU CI (`pytest`, `check_public_hygiene.py`, `run_skolprov_v1.py --self-test`, `vittra_openai_server.py --self-test`) and GPU smoke tests. The prior Round 3/4 reference engine is preserved via Git tag `v2.2.0-r4-ref`; `Woody` completes Round 4 Phases 5–6 on its existing `repo_v28` snapshot without mid-round code changes.
