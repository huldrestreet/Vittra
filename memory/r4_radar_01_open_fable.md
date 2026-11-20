# Round 4 Research Radar #1: `OpenFable` (`OpenCoven/open-fable`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **Origin:** Valentina Alexander (`@BunsDev` / `OpenCoven`, MIT License), building on `OpenMythos` (Recurrent-Depth Transformer), `Huginn-3.5B` (`arXiv:2502.05171`), *"Thinking Deeper, Not Longer"* (`arXiv:2603.21676`), and `LoopFormer` (`ICLR 2026`).  
> **Summary:** Line-by-line architectural comparison of `OpenFable` against `minagi/recur.py`, introducing per-loop `LoRA(r=8)` adapters (`Loop-LoRA`), residual input anchors (`B * e`), parameter-free logit-lens `CoherenceProbe`, and `FableForge` — followed by our empirical Round 4 benchmark verdict (`H25`, `H42`, `H44`).

---

## 1. What `OpenFable` Is — And the Crucial Reality Check

Reading `OpenFable`'s codebase (`main.py`, `memory.py`, `depth.py`, `probe.py`, `data/fable_forge.py`, `~1,800` lines of Python) immediately highlights a stark operational difference:
- **`OpenFable` is an untrained architectural prototype:** It contains no training loop (`train.py`) and no trained weights, verifying only that `forward()` and `backward()` execute on random tensors alongside a stdlib synthetic task generator (`FableForge`).
- **`Husets mini-AGI` is a continuously trained production system:** Over `7.7B+` characters read across Rounds 1–3, `600` matured experts paged across Disk/RAM/VRAM under `MuonAdamW`, and `36+` controlled benchmark arms.

Despite being untrained, `OpenFable` contributes **five concrete, lightweight recurrent-depth ideas** directly applicable to our weight-shared `PonderNet` trunk.

---

## 2. How `OpenFable` Works Compared to `minagi/`

### 2.1 Shared Skeleton: `Prelude → Recurrent Block (×T loops) → Coda`
Like `minagi/recur.py` and `Huginn-3.5B`, `OpenFable` partitions the network into:
1. **`Prelude` (`n_prelude` layers, run once):** Encodes tokens into an input embedding `e` (`[B, S, D]`).
2. **`RecurrentBlock` (1 weight-shared block looped `T` times):** Iteratively refines latent state `h_t` across depth.
3. **`Coda` (`n_coda` layers, run once) + weight-tied `lm_head`:** Projects the final latent state to logits. *(In `Husets mini-AGI`, `n_prelude = 2`, `n_recur = 1`, `n_coda = 0`.)*

### 2.2 Per-Loop `LoRA` Adapters & Input Anchoring (`main.py:479–488`)
Whereas `minagi/recur.py` uses a static additive vector `depth_emb` (`512` parameters), `OpenFable` combines an **input-anchored residual update** (`arXiv:2603.21676`) with **loop-indexed `LoRA(rank=8)` adapters**:
```python
h_new = self.layer(h, freqs_cis, mask)
h_new = self.A * h + self.B * e + self.C * m_broadcast + h_new
h_new = self.lora_adapters[t](h_new)   # h_new + B_t(A_t(h_new)), rank=8, B_t init=0
```
- **`B * e` (Input Anchor):** Injects a learned scalar fraction `B` of the Prelude output `e` at every recurrent step `t`, preventing deep loops (`t = 16..24`) from drifting away from the literal input tokens.
- **`LoRAAdapter[t]` (`dim → rank 8 → dim`, `B_t = 0` at step 0):** Costs just `2 × 512 × 8 = 8,192` parameters per pass (`196,608` parameters = `0.39 MB` across all 24 passes, `<0.05%` of the model) and initializes to exact zero (`max_logit_diff == 0.0` on existing checkpoints), allowing early passes (`t = 1..4`) to specialize in orthography/syntax while middle and deep passes (`t = 10..16`) specialize in multi-step deduction using the exact same shared core weights.

### 2.3 `FableMemory` (`memory.py`), `CoherenceProbe` (`probe.py`) & `FableForge`
- **`FableMemory`:** External EMA entity/world state bank (`CharacterState` + `WorldState`) updated every `128` tokens and read via `C * m_broadcast` across context-window boundaries.
- **`CoherenceProbe` (Zero-Parameter Logit-Lens):** Projects `h_t` through the weight-tied `lm_head` under `torch.no_grad()` at every pass `t = 1..T` to measure top-`k` entropy reduction and **entity/concept drift** across recurrence depth.
- **`FableForge` (`fable_forge.py`):** Pure-Python generator producing synthetic multi-scene entity-tracking (`character_trace`) and contradiction-detection (`coherence_challenge`) tasks whose required reasoning depth scales deterministically with scene/entity count.

---

## 3. Head-to-Head Comparison

| Dimension | `OpenFable` | `Husets mini-AGI` | Assessment |
|---|---|---|---|
| **Training & Optimizer** | Untrained prototype; untested under `Muon`. | `7.7B+` chars read, `MuonAdamW` + `Governor` + `Plasticity`. | Production-proven in `Husets mini-AGI`. |
| **MoE Architecture** | Naive Python double loop with all experts in VRAM + `n_shared_experts`. | 3-tier `PagedPool` (`Disk ↔ RAM ↔ 32 VRAM slots`), `600` SwiGLU experts (`d_ff=2048`). | `PagedPool` scales two orders of magnitude further on consumer VRAM. |
| **Tokenization** | Subword (`vocab_size = 32,000`). | Raw UTF-8 byte-level (`vocab_size = 265`). | Byte-level gives artifact-free bilingual morphology & arithmetic digits. |
| **Recurrent Step (`h_{t+1}`)** | `A*h + B*e + C*m + Layer(h) + LoRA_t(h)`. | `h + Layer(h + depth_emb)` + PonderNet halting. | `Loop-LoRA(r=8)` and `CoherenceProbe` directly enrich our recurrent trunk. |

---

## 4. Empirical Outcome in Our Round 4 Benchmark Suite (`H25`, `H29`, `H42`, `H44`)

We implemented both `Value/Input Anchor` (`s4_arm4`) and **`Loop-LoRA(r=8)` (`--use-loop-lora 1`, `196k` params kept on `AdamW`)** in `minagi/recur.py` with verified bit-identical step-0 equivalence (`max_logit_diff = 0.0`):

1. **Short `3,000`-Step Harm Screen (`Stage 4`, `H29b`):** Both zero-initialized modules passed with zero harm (`loop_lora` `-0.0015 nats`, `input_anchor` `+0.0027 nats`), confirming that `3,000` steps is too short for `B_t = 0` matrices to differentiate (`rms = 0.0006`).
2. **Full `54,000`-Step (`110.6M`-Char) Finalist Run (`f5_loop_lora_ctx8192`, `H42` & `H44`):**
   - **#1 across all 6 aggregate loss metrics** at **`0%` throughput cost** (`1,653` vs `1,637 char/s` in `F3`): `r4_comp18@8192 = 0.73533` (`-0.00222` vs `F3`, `18/18` negative leave-one-out subsets), `r4_comp18@4096 = 0.72022` (`-0.00328`), `e63_boundary = 0.68945` (`-0.01082`), `r3_retention = 0.85328`, and **`-0.0040` @8k / `-0.0049` @4k across the 6 reasoning/math/code focus lanes** (`en-reasoning = 0.5005` record, cold `en-matte` `38.6% → 57.1%`, suite-best `samples_rep8 = 25.51%` with `0/16` sample loops).
   - **Bell-Shaped Depth Differentiation:** `loop_lora_b[n]` spontaneously formed a smooth bell curve across `n = 0..23` peaking **at recurrent pass 12 (`rms = 0.01056`, `> 2.1×` our pre-registered `0.0050` threshold)** — matching PonderNet's mean halting depth (`12.8` passes).
   - **Next Gate (`Wave P` Arm `p4_loop_lora_real_r4`):** Currently validating `Loop-LoRA` 1-vs-1 on the frozen `64 KB` Round 4 corpus containing the full `24.9 MB` canonical `sv-reasoning-r4` `<think>` traces (`R-P4`).
