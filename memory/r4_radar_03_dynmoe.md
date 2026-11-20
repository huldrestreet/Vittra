# Round 4 Research Radar #3: `DynMoE` (`ICLR 2025`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **Reference:** Guo et al. (Westlake Univ.), *"Dynamic Mixture of Experts: An Auto-Tuning Approach for Efficient Transformer Models"*, `arXiv:2405.14297`, **ICLR 2025**.  
> **Summary:** Code-level audit of `DynMoE`'s adaptive `Top-Any` gating and **Orphan-Token Birth Compass** — leading directly to **`--birth-orphan-guided 1`**, a reproduced Round 4 winner adopted into our locked `F3` production architecture (`H29`, `H34`, `H42`, `H44`).

---

## 1. Core Mechanisms in `DynMoE` (`sharded_moe.py` & `losses.py`)

`DynMoE` addresses two classic sparse-MoE questions: (1) how many experts each token should activate, and (2) where new experts should point when added mid-training:

### 1.1 `Top-Any` Threshold Gating (`GAMoEGateT`)
Instead of fixed `topk(softmax(logits), k)`, `DynMoE` computes cosine similarity between L2-normalized token states `x` and normalized router rows `sim_matrix`, activating every expert whose score exceeds its learnable per-expert threshold `gates[e]` via a Straight-Through Estimator (falling back to `top-1` if `0` experts clear threshold).

### 1.2 The Orphan-Token Birth Compass (`samples_not_routing`)
During a recording window, `DynMoE` accumulates the hidden states of **orphan tokens** — tokens that failed to clear the routing threshold of any existing expert (`sample_routing == 0`):
```python
samples_not_routing = input_fp32[sample_routing == 0]
self.sample_records += torch.sum(samples_not_routing, dim=0)
```
When `add_experts()` spawns a new expert, **its router row is initialized directly to the L2-normalized centroid of those unserved tokens**:
```python
normalized_sample_records = self.gate.sample_records / torch.norm(self.gate.sample_records)
self.gate.wg.sim_matrix.data[:, new_expert_index] = normalized_sample_records.data
```
In plain terms: **instead of guessing where a niche might be, the newborn router row points straight at the center of mass of the tokens the existing pool handles worst.**

### 1.3 Gram-Matrix Orthogonality Penalty
`losses.py` penalizes off-diagonal cosine similarity $\|W_{\text{norm}}^\top W_{\text{norm}} - I\|_F$ to discourage router row collapse.

---

## 2. Comparison Against `Husets mini-AGI` (`PagedPool`)

| Dimension | `DynMoE` | `Husets mini-AGI` | Synthesis |
|---|---|---|---|
| **Scale & Memory** | `4–16` experts resident in VRAM via binary mask. | 3-tier `PagedPool` (`600+` real SwiGLU experts paged across Disk/RAM/32 VRAM slots). | `PagedPool` scales to hundreds/thousands of large (`d_ff=2048`) experts. |
| **Newborn FFN Weights (`w1, w3, w2`)** | Random/unused initialization (no weight inheritance). | Co-adapted unit recombination from `4–8` parents (`B2`) + energy rescaling (`B1`). | Random FFN weights cannot compete against 550+ mature experts; parent unit inheritance is essential. |
| **Newborn Router Direction** | **Centroid of unserved ("orphan") tokens.** | Orthogonal vector between top parents (`w_base * r_avg + w_orth * diff_orth`, `H7`). | **Directly complementary:** inherit FFN units from parents, steer the orthogonal router component toward the orphan-token centroid! |
| **Pruning Safety** | Immediate mask-off at `0` hits (no youth window). | Sacred `150M`-char youth window (`H11`) + `Arm 2 live` Per-Lane Slot-Exclusion (`H12`). | Our pruning prevents premature execution of rising specialists. |

---

## 3. Empirical Outcome in Our Round 4 Benchmark Suite (`H25`, `H29`, `H34`, `H42`, `H44`)

We tested both `DynMoE` ideas as isolated single-variable arms:

1. **Nucleus / Adaptive Routing (`--nucleus-routing 0.90`, `s4_arm2`):** **Rejected (`H29c`).** Truncating tail experts degraded `comp11` by `+0.0086 nats` (of which `+0.0043 nats` appeared immediately at step 0). Fixed `top_k = 8` within our 32 loaded card slots remains superior.
2. **Orphan-Guided Niche Birth (`--birth-orphan-guided 1`, `s5_arm4`, `b_arm2/3`, `F3–F5`):** **ADOPTED WINNER (`R-F3`).**
   - In rate-matched `18,000`-step lifecycle testing (`Stage 5`, `s5_arm4` vs `s5_arm2`), Orphan-guided birth beat control by **`-0.0093 nats` across `10 of 11` competence lanes** while placing newborns in genuinely uncrowded router territory (**`mean max_cos = 0.538–0.547`** vs `0.705–0.723` in standard `MV3/F2`).
   - Combined with adaptive `Loop Practice` and `--grad-accum 2` in `54,000`-step finalist **`f3_synergy_ctx8192` (`H42`)**, it beat `F2` by **`-0.0336 nats` at `@8192` across `18 / 18` competence lanes** and cut Round 3 retention loss by **`-0.0465 nats` across `11 / 11` R3 lanes** (because orthogonal Orphan pioneers absorbed new Grade 4–6 subjects without overwriting Round 3 elders!).
   - **Follow-Up Discovery (`H44` → `Wave P`):** Source audit revealed `Orphan` steered only the *router row* (`paged.py:1340`) while `paged.py:1211` still forced dormant `u66` into `pick[0]` of the *FFN weights*, explaining why `5–6 / 24` (`21–25%`) Orphan children went silent. `Wave P` (`repo_v21`, live) pairs `Orphan` router steering with awakened parent selection (`recent >= 0.50%`).
