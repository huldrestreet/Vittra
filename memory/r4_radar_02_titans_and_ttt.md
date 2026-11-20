# Round 4 Research Radar #2: `Titans` & `TTT-LM` (`Neural Long-Term Memory`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **References:** Google Research *Titans* (`arXiv:2501.00663`) & *Titans Revisited* (`arXiv:2510.09551`), `lucidrains/titans-pytorch` (*ATLAS* / `newtonschulz5` surprise orthogonalization & `Value Residual Learning` `arXiv:2410.17897`), and Stanford/UCSD/Meta *TTT-LM* (`arXiv:2407.04620`).  
> **Summary:** Architectural audit of surprise-gated fast-weight episodic memory (`Titans-MAG`) across context-window boundaries — followed by our critical `H36` causal double-ingestion bug discovery and our `54,000`-step `F4` falsification (`+0.00015 nats` null cross-8k gain, rejected per `R-F4`).

---

## 1. Core Mechanism: Test-Time Training & Surprise-Gated Fast Weights

Standard sliding-window Transformers have exact attention *within* their context window (`4,096` or `8,192` bytes), but lose prior state whenever the KV cache rolls over. `TTT-LM` and `Titans` replace passive RNN state vectors with a small **fast-weight `MemoryMLP` (`M_t`)** updated online via gradient descent on surprise — even during evaluation:

1. **Associative Memory Loss:** Project hidden state `x_t` to key `k_t = L2Norm(SiLU(Conv1d(W_k x_t)))` and value `v_t = SiLU(Conv1d(W_v x_t))`, measuring reconstruction surprise $\ell(M_{t-1}; x_t) = \|M_{t-1}(k_t) - v_t\|^2$.
2. **Surprise Momentum (`S_t`):**
   $$S_t = \eta_t S_{t-1} - \theta_t \nabla_M \ell(M_{t-1}; x_t)$$
   Large unexpected gradients keep writing context on subsequent steps via momentum $\eta_t$.
3. **Adaptive Forgetting / Weight Decay (`M_t`):**
   $$M_t = (1 - \alpha_t) M_{t-1} + S_t$$
   where decay $\alpha_t$, step size $\theta_t$, and momentum $\eta_t$ are data-dependent sigmoid projections of $x_t$.

Among `Titans`' three integration modes — **`MAC`** (Memory as Context), **`MAG`** (Memory as Gate, parallel branch $o = \text{Attn}(x) \otimes M_t(x)$), and **`MAL`** (Memory as Layer) — **`MAG`** requires no sequence segmentation and adds minimal streaming latency.

---

## 2. Key Engineering Details Identified in Reference Codebases

1. **`newtonschulz5` Orthogonalization on Surprise Updates (`lucidrains/titans-pytorch`):** Applies the exact same 5-step Newton-Schulz polynomial `(3.4445, -4.7750, 2.0315)` used in our `minagi/muon.py` directly to `S_t` (`spectral_norm_surprises = True`), preventing repetitive tokens from collapsing `M_t` along a rank-1 direction.
2. **Byte-Level Compatibility (`num_tokens = 256` on `enwik8`):** Directly compatible with our `vocab_size = 265` byte stream via chunkwise associative updates.
3. **Independent Confirmation of `.item()` Sync Stalls:** Reference `2a` explicitly disabled a kernel path with `# .item() calls cause CPU-GPU sync slowdown` — independently matching the scalar sync bottleneck we eliminated in `Fork v1.3/v1.4` (`H4`).

---

## 3. Cognitive Three-Tier Framing vs. `Husets mini-AGI`

| Memory Horizon | `Titans` | `Husets mini-AGI` | Hypothesis Tested in Round 4 |
|---|---|---|---|
| **1. Exact Working Window** | Sliding-window attention | Causal RoPE attention (`4k → 8k`) + 24 PonderNet passes | Stronger in-window compute in `mini-AGI`. |
| **2. Permanent Semantic Memory** | `4–16` static tokens (`~10k` params) + dense FFN | **3-tier `PagedPool` (`600+` growing SwiGLU experts = `~3B+` params)** | Vastly higher lifelong capacity in `mini-AGI`. |
| **3. Cross-Window Episodic State** | **`NeuralMemory` (`M_t, S_t`)** carried across windows | Reset at window/EOT boundaries | **Candidate `Titans-MAG` (`benchmarks/r4_code_bench/titans.py`)** tested to bridge multi-window documents. |

---

## 4. Empirical Outcome in Our Round 4 Benchmark Suite (`H25`, `H29`, `H36`, `H42` — **REJECTED**)

Testing `Titans-MAG` (`dim=512, hidden=256`, `newtonschulz5` surprise, `reset_on_eot=True`) produced two important methodological lessons and a clear, decisive negative verdict:

1. **The `128 KB` Shard Confound (`H29h` & Stage 5 `s5_arm1`):** Our initial `3,000`-step probe (`s4_arm7_titans_mag`, `0.8962`) appeared `+0.0326 nats` worse than the `32 KB` baseline (`0.8636`). Running a matched `128 KB` control *without* Titans (`s5_arm1_128k_control = 0.8970`) proved the entire shift came from shard geometry; `Titans` itself was `-0.0008 nats` (null effect at `3k` steps).
2. **The Sliding-Window Double-Ingestion Bug (`H36` Bug 1):** Line-by-line audit before the 24h finalists caught a subtle trap: `FileReader.step(learn=True)` re-forwards its entire `[start:end]` window for gradient reach, causing naive `Titans` integration to ingest every chunk **2–4× during training** vs **1× during `eval()`** (plus 6 synthetic repetitions during `practice()`). Fixing state advancement via `advance_titans_no_grad()` and `try/finally` state restoration reduced train-vs-eval drift to **`max |M_train − M_eval| = 2.90e-03`** (`< 1 bf16 ULP`).
3. **Final `54,000`-Step (`110.6M`-Char) Verdict (`f4_titans_mag_ctx8192`, `H42` — Rejected per `R-F4`):**
   - Even with causal 1× ingestion and `titans_w_out_rms` actively training to `0.00421`, `F4` finished at `r4_comp18@8192 = 0.73889` (`+0.00135 nats` worse than `F3`'s `0.73755`), doubled hard opening loops (`12 / 72` vs `6 / 72` in `F3`), and yielded **zero cross-boundary benefit**: carrying `(M_t, S_t)` across an `8,192`-character boundary scored `0.74279` vs `0.74264` when reset (**`+0.00015 nats`**, vs the `R-F4` threshold `< -0.0050 nats`).
   - **Why:** Once the context window expanded from `4,096` to **`8,192` bytes** under `--passage-joint 0` (`reset_on_eot=True`), nearly all Grade 4–6 documents fit inside a single causal attention window. Rejecting `Titans-MAG` keeps the Round 4 production engine leaner, faster (`22.5` vs `21.2 char/s` writing), and simpler.
