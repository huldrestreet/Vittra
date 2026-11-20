# Round 4 Research Radar #5: `Huginn-3.5B`, `recpre-adapt` & `Latent Steering`

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **References:** Geiping, Goldstein et al., *Huginn-0125* (`arXiv:2502.05171`); Yu & Xiong, *Exploring Adaptive Compute with Recurrent Depth Transformers* (`recpre-adapt`); and *Linear Reasoning Features in Recurrent Latent Space* (`arXiv:2503.23084`).  
> **Summary:** Audit of `mini-AGI`'s closest recurrent-trunk ancestor (`Huginn`), empirical proof of why `halt_freeze: true` during training is non-negotiable, and the code inspection that uncovered **12–24 hidden per-step GPU→CPU sync stalls** in `minagi/recur.py` — eliminated in `F3` (`+9%` net training speed alongside `H32`'s empty-slice `NaN` guard).

---

## 1. `Huginn-0125` (`arXiv:2502.05171`) vs. `minagi/recur.py`

`volotat` modeled `mini-AGI`'s recurrent trunk (`Prelude → adapter(cat([h, x])) → Recurrent Block → Coda → ln_f → lm_head`) directly on `Huginn-0125`. Comparing `raven_modeling_minimal.py` against `minagi/recur.py` highlights three structural contrasts:

1. **`SandwichBlock` (Pre- + Post-Residual RMSNorm):** `Huginn` wraps both attention and MLP sublayers in dual RMSNorms (`norm_1..norm_4`), pinning `||x|| ≈ sqrt(d_model)` up to `128` passes, whereas `mini-AGI` uses standard Pre-RMSNorm up to `24` passes.
2. **Latent State Initialization & Test-Time Noise (`_maybe_inject_noise`):** `Huginn` initializes `h_0 ~ TruncNormal(0, std)` and supports decaying latent noise across passes (`n / sqrt(step + 1)`) for latent-space Best-of-N exploration; `mini-AGI` initializes `h_0 = zeros_like(x)`.
3. **Full vs. Truncated BPTT:** `Huginn` backpropagates only through the final `8` of `32` passes (`no_grad` warm-up), whereas `Husets mini-AGI` runs **full `24 / 24` BPTT** (`bptt_window = 24` with `grad_checkpoint = True`, verified mandatory in `H20` Step 2b to hold Peak VRAM at `5.0 GiB` instead of `15.9 GiB` OOM).

---

## 2. The Scientific Warning in `recpre-adapt`: Why `halt_freeze: true` Must Stay On

`recpre-adapt` trained an RL early-exit policy on top of pretrained `Huginn-0125` so easy tokens exit at `4` passes and hard tokens run `16–32` passes. On teacher-forced validation (uniform depth per sequence), `E[r] = 14.79` beat fixed `r = 15`. **Yet during autoregressive generation on `ARC-Easy` and `HellaSwag`, accuracy collapsed from `64.27%` to `37.46%`!** Even alternating `8` and `12` passes (`52.44%`) scored *worse* than running just `4` passes uniformly (`52.82%`).

- **Why `Huginn` collapsed:** `Huginn` was pretrained with **100% uniform depth per batch** — its attention heads had never seen a pass-12 Query attend to a Key/Value frozen at pass 4.
- **Why `Husets mini-AGI` succeeds:** In `minagi/recur.py` (`halt_freeze: true`), individual tokens freeze their state `h` mid-forward **during training** as soon as cumulative halting probability crosses `halt_thresh = 0.90`, so deeper tokens continuously attend to earlier-halted `(K, V)` pairs. *"You get what you trained for"* — `halt_freeze: true` must never be disabled during training.

---

## 3. Linear Reasoning Steering (`arXiv:2503.23084`)

By recording mean recurrent hidden states `h_t` (`t = 1..24`) in `float64` on multi-step reasoning prompts vs. rote recall prompts, the unit difference vector `u_t = normalize(mean(h_reason, t) - mean(h_memo, t))` defines a parameter-free test-time steering direction (`h_t ← h_t + α (h_t · u_t) u_t`).

---

## 4. Direct Code Discovery & Empirical Outcome in Round 4 (`H25`, `H32`, `H42`, `H44`)

Inspecting `minagi/recur.py:278–288` while comparing `halt_freeze` against `recpre-adapt` uncovered a major hidden GPU→CPU synchronization stall inside the `for n in range(n_steps):` training loop:
```python
active = (~halted).squeeze(-1) if freeze and n else None
if active is not None:
    live = int(active.sum())   # <-- SYNCHRONOUS GPU->CPU STREAM STALL ON EVERY PASS n = 1..23!
```
During training (`targets is not None`), the loop *never* breaks early on `live == 0` — it computes `hn` and masks via `torch.where(active.unsqueeze(-1), hn, h)` regardless! Thus `int(active.sum())` stalled the GPU command queue `12–23` times per training step for nothing.

**Benchmark Verdict (`--skip-train-halt-sync 1` + `H32` Guard — ADOPTED IN `R-F3`):**
1. **The `0.0 * NaN` Empty-Slice Trap (`H32`):** Skipping `int(active.sum())` exposed a subtle IEEE/PyTorch edge case: on deep passes (`n >= 15`) where all `2,048` tokens had halted, `active` selected `0` tokens (`shape [1, 0, 512]`), causing `w.sum(-1).mean()` inside `PooledMLP._route` to evaluate to `NaN`; `0.0 * NaN = NaN` then poisoned scalar `float(loss)` and silently blocked `AutoGrow` (`_may_grow`).
2. **Surgical Fix & Production Win (`F3` & `F5`, `H42` / `H44`):** Adding a zero-sync shape guard `if B * T == 0: return torch.zeros_like(x)` at the top of `PooledMLP._route` eliminated all `NaN`s (`0` across `54,000 × 3` steps) and raised end-to-end training throughput in `F3`/`F5` (`1,637–1,653 char/s` *with* `Loop Practice`) **`+9%` above `F2` (`1,499 char/s` *without* `Loop Practice`)**. Locked into Round 4 production code.
