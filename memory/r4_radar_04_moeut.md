# Round 4 Research Radar #4: `MoEUT` (`NeurIPS 2024`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **Reference:** Róbert Csordás, Kazuki Irie, Jürgen Schmidhuber, Christopher Potts & Christopher D. Manning (IDSIA / Stanford), *"MoEUT: Mixture-of-Experts Universal Transformers"*, `arXiv:2405.16039`, **NeurIPS 2024**.  
> **Summary:** Analysis of `MoEUT` — the closest published relative to `mini-AGI`'s weight-shared recurrent MoE — covering `Peri-LayerNorm`, cross-depth router balancing (`sel_hist`), and per-head sigmoid attention gating (`sel_o`), plus our controlled Round 4 benchmark results (`H25`, `H29`).

---

## 1. Why `MoEUT` Is a Close Architectural Relative

A *Universal Transformer* (Dehghani et al., 2018) is a **Recurrent-Depth Transformer** that shares parameters across sequential depth passes. Historically, Universal Transformers lagged parameter-matched standard Transformers until Csordás, Schmidhuber, and Manning (`MoEUT`, NeurIPS 2024) demonstrated that pairing weight-shared recurrence with a large Mixture-of-Experts pool outperforms dense Transformers at equal compute and parameter budgets.

Inspecting `moeut.py` (`480` lines) reveals five design mechanisms addressing recurrent depth scaling:

### 1.1 `Peri-LayerNorm` (`moeut.py:384–390`): Normalize Selectors (`Q, K, router`), Never `V` or Expert Input `x`
```python
xnorm = self.ln1(x)
att, kv_cache = self.attention(q_src=xnorm, k_src=xnorm, v_src=x, mask=mask, kv_cache=kv_cache)
x = x + self.drop(att)
upd = self.ffn(input=x, sel_input=self.ln2(x))
return x + upd, kv_cache
```
In standard Pre-LN recurrence (`x = x + f(LN(x))`), residual norm `||x||` grows across passes `t = 1..24` while `LN(x)` rescales sublayer input back to unit norm — shrinking relative update step sizes at deep passes (`t = 15..24`). By feeding `LN(x)` into `Q, K` and `router` (which enter bounded nonlinearities) while passing unnormalized `x` into linear `V` and expert projections, `Peri-LN` scales updates proportionally with `||x||`. *(Note: requires training from scratch; retrofitting onto a `4.7B`-char Pre-LN trunk breaks existing weight geometry.)*

### 1.2 Cross-Depth Router Balancing (`sel_hist`, `moeut.py:76–81`)
In `minagi/pool.py:468`, the Switch balance auxiliary loss `note_balance()` is recorded only on pass `0` (`p.balance_term() is None`). `MoEUT` instead accumulates routing probabilities across **all tokens × all recurrent passes `r = 1..n_repeats`** before computing entropy regularization — theoretically permitting Expert A to specialize in early orthographic passes (`t = 1..3`) and Expert B in deep deductive passes (`t = 14..24`).

### 1.3 Per-Head Sigmoid Attention Output Gate (`sel_o`, `moeut.py:249, 282`)
Even with dense attention (`att_n_experts = 1`), `MoEUT` gates each attention head via `o_gate = sigmoid(Linear(q_src, sel_o))` (`512 × 8 = 4,096` parameters), allowing specific heads to quiet down on deep passes.

### 1.4 Row-Norm Initialization (`renorm_keep_std`)
`moeut.py:68–73` normalizes every expert's router row to identical L2 norm at initialization — independently corroborating the parent L2-norm rescaling (`target_norm`) we built into `Husets Lifecycle Fork v1.2` (`H7`).

---

## 2. Structural Comparison Against `Husets mini-AGI`

| Dimension | `MoEUT` | `Husets mini-AGI` | Comparison |
|---|---|---|---|
| **Expert Granularity & Memory** | `155–565` tiny experts (`d_ff = 128`) all resident in VRAM via Triton `CVMM`. | `600+` full-size SwiGLU experts (`d_ff = 2,048`, `16×` wider) paged across Disk/RAM/32 VRAM slots. | `PagedPool` supports full-capacity experts on consumer GPUs. |
| **Continual Lifecycle** | Static expert count from step 0; no birth, no pruning, no `Muon`. | Dynamic two-speed niche birth, `150M` youth protection, surgical `Pre-Round Prune`, `MuonAdamW`. | `Husets mini-AGI` solves continual expert neurogenesis. |
| **Adaptive Halting** | Fixed `8–9` repeats by default (optional ACT). | Live PonderNet halting (`halt_freeze: true`, Poisson `mean = 12.8`, `max = 24`). | Active in production since Round 1. |

---

## 3. Empirical Outcome in Our Round 4 Benchmark Suite (`H25`, `H29` — **NOT ADOPTED**)

We implemented and tested both retrofit-safe `MoEUT` candidates in isolated single-variable arms against our frozen Round 3 baseline:

1. **Cross-Depth Router Balancing (`s3_arm4_moeut_cross_depth`, `H29c`):** **Rejected (`+0.0239 nats` degradation on `comp11`).** Changing `note_balance()` from pass-0 to a 24-pass mean on an already matured `481`-expert Pre-LN trunk altered router balance pressure across all admitted slots and cost `+0.0239 nats` — the largest regression in Stage 3.
2. **Per-Head Attention Output Gate (`s4_arm5_sel_o`, `H29b–c`):** **Neutral / Dropped (`+0.0012 nats`, inside `±0.004` replica noise).** Zero-initialized around identity (`bias = +2.0`), `sel_o` moved to `rms = 0.0019` at `3k` steps without measurable benefit, whereas `Loop-LoRA(r=8)` (`F5`, `H44`) later delivered depth specialization directly on the full `512D` residual stream (`#1` on `6/6` loss metrics). Both `MoEUT` hooks were omitted from Round 4 production code to preserve architectural parsimony; `Peri-LN` is recorded as reference knowledge for any future from-scratch trunk design.
