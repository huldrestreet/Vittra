# Round 4 Research Radar #6: Independent `mini-AGI` Replications & Forgetting Audits

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **References:** Jason Matthews (`dreddnafious`, Sept 2026), *"Does mini-AGI forget? A small-scale replication (rev. 2)"* (`38` arms across `2` seeds); and Jang Young Jeong (`Fodev JEO`, Sept/Oct 2026), *"mini-AGI's forgetting fix is measured on reading, not on chat — A Source Audit of mini-AGI"*.  
> **Summary:** Independent community audits of `volotat/mini-AGI` establishing the **Quadratic Trunk-Displacement Law** $\Delta L_{\text{forget}} \propto (\text{LR}_{\text{trunk}} \times N_{\text{steps}})^{2.1}$, motivating our **slot-safe `--grad-accum 2`** (`H34`, `H36`, `R-F3` winner) and fail-closed `serve.py` / dry-read safety rules.

---

## 1. `dreddnafious` (`38` Arms, `2` Seeds): The Quadratic Trunk-Displacement Law

Jason Matthews built an open harness replicating `volotat`'s `524,288`-character single-domain chess continual-learning probe across 38 controlled arms:

1. **Why `trunk_lr_mult = 0.1` Prevents Short-Horizon Forgetting:**
   - At `256` optimizer steps (`524k` chars at `chunk = 2,048`), `trunk_lr_mult = 0.1` yields near-zero forgetting (`+0.030 / +0.022 nats`), whereas `trunk_lr_mult = 1.0` causes `+0.87 / +0.80 nats` forgetting (`~30×` worse).
   - Crucially, setting *both* trunk and experts to `0.1×` (`E1_swap_all0.1`) produced the exact same low forgetting (`+0.026 / +0.016`), and freezing vs. swapping VRAM experts made no difference on single-topic sequential reading. **Forgetting on a single-topic streak is governed by how far the shared `8.3M`-parameter trunk moves.**
2. **The Quadratic Law ($\Delta L_{\text{unseen}} \propto (\text{LR}_{\text{trunk}} \times N_{\text{steps}})^{2.1}$):**
   - Because `AdamW` and `Muon` normalize per-step update magnitude proportionally to `LR`, cumulative trunk displacement scales as $\delta \propto \text{LR}_{\text{trunk}} \times N_{\text{steps}}$. Near a minimum on previously learned domains ($\nabla L_{\text{old}} \approx 0$), second-order Taylor expansion gives $\Delta L_{\text{old}} \approx \frac{1}{2} \delta^\top H \delta \propto (\text{LR}_{\text{trunk}} \times N_{\text{steps}})^2$ (measured log-log slope **`2.1` across both seeds**):
     - Taking **`4×` more optimizer steps** per character (`chunk = 512` vs `2,048` without gradient accumulation) increases forgetting **`~25×`** (`+0.03 → +0.73 nats`).
     - Conversely, **halving optimizer steps via `--grad-accum 2`** cuts trunk displacement in half and reduces quadratic forgetting pressure **`~4×`** while cancelling batch-1 chunk noise *before* `Muon` Newton-Schulz normalization!
3. **Displacement vs. Destruction (`~80%` Fast Recovery):** Resuming multi-domain rotation recovers `77–79%` of lost held-out performance within `65k` characters (`~32` steps), plateauing at `80–86%` if trunk displacement was extreme.

---

## 2. `Fodev JEO`: Source Audit of `serve.py` & `minagi/live.py`

Jang Young Jeong audited `volotat/mini-AGI`'s interactive chat path and highlighted three operational hazards:
1. **`serve.py` learns online by default (`lr = 3e-4`) and overwrites `weights/` every `2,048` chat characters** without held-out verification or rollback, despite `live.py`'s docstring warning that self-generated batch-1 chat updates previously cost `+0.65 nats` on held-out.
2. **`train.py read` uses `config.yaml`'s `3.0e-4` rather than the `5e-5` fallback** whenever `training.lr` is present.
3. **Three distinct continual-learning regimes must never be conflated:** (Path 1) rotated multi-lane corpus reading, (Path 2) sequential single-folder document ingestion, and (Path 3) self-generated interactive chat learning.

---

## 3. Empirical Outcome & Adoption in `Husets mini-AGI` (`H29`, `H34–H36`, `H42`, `9807e40`)

1. **Mathematical Confirmation of Short-Passage Multi-Lane Rotation:** In Round 3 (`passage = 32,768` = `16` steps/visit) and Round 4 `Wave P` (`passage = 24,576` = `12` steps/visit across 19 lanes), the reader switches domains at **`1/16` to `1/21` of Matthews' `256`-step horizon**, keeping the shared `8.3M` trunk anchored in the joint basin before quadratic drift can start.
2. **Trunk Anchor L2 Regularization (`s3_arm5_trunk_anchor`, `H29c`):** **Rejected for rotated training (`+0.0055 nats` cost).** Under rapid 12–19 lane rotation, an explicit L2 anchor restricts legitimate trunk adaptation (`H30` showed post-`recur` hidden states legitimately shift to `CKA = 0.64` when entering a new round). Reserved strictly for future single-topic Path-2 reading if ever needed.
3. **Slot-Safe `--grad-accum 2` (`H34`, `H36` Bug 5, `b_arm3`, `F3/F5` — ADOPTED IN `R-F3`):**
   - Naive `--grad-accum 2` initially hid a paging bug (`H34` / `H36` Bug 5): evicting a VRAM slot on odd micro-steps left Expert A's unstepped gradient on Expert B's slot. Once made **slot-safe** (preferring clean slots during eviction and zeroing `p.grad[s]` on swap), `--grad-accum 2` set the Stage B record (`b_arm3 = 0.8563`, `-0.0208 nats` over `b_arm2`) and cut **Round 3 retention loss in `F3` by `-0.0465 nats` across `11 / 11` R3 lanes (`0.8551` vs `0.9016` in `F2`)** — directly confirming Matthews' displacement law in a `110.6M`-character multi-round transition!
4. **Hardlink Dry-Read & Weight Protection:** Merged upstream `9807e40` `_dry_read_dir` (`6/6 PASS` in `repo_v21`) so `train.py read` without `--save` never mutates a live weights directory on expert eviction, and mandated `--no-learn` / isolated copies for any interactive `serve.py` session.
