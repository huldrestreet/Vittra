# Round 4 Research Radar #7: `KTransformers` (`SOSP 2025` + `KT-FT 2026`) & `Mixtral-Offloading`

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Architecture Radar (`memory/`) · **Last updated:** 2026-11-20  
> **Reviewed:** `2026-11-08` · **References:** Tsinghua MADSys / Approaching.AI, *KTransformers* (**ACM SOSP 2025**) & *KTransformers-FineTune (`KT-FT`, Oct 2026)*; and Mazur, Glukhov & Eliseev, *Fast Inference of Mixture-of-Experts Language Models with Offloading* (`arXiv:2312.17238`).  
> **Summary:** Systems-level audit of PCIe DMA offloading and heterogeneous CPU+GPU MoE execution against `minagi/paged.py` — yielding our `Fork v1.5` `_own_moments` zero-temp-allocation speedup (`H20` Step 2b: `+35.1 char/s`, `-6.38 ms/step` paging) and our Round 5+ roadmap for `AVX-512 BF16` tail-expert co-execution.

---

## 1. Two Complementary Approaches to Out-of-VRAM MoE Execution

Both codebases tackle the exact systems problem solved by `minagi/paged.py` (`PagedPool`): **running and training an MoE pool far larger than GPU VRAM**.

### 1.1 `Mixtral-Offloading` (`arXiv:2312.17238`): Contiguous Pinned `UntypedStorage` & Async Ring Buffers
1. **Single Contiguous `UntypedStorage` per Expert:** Packs `w1`, `w2`, and `w3` as zero-copy views into one contiguous memory slab, turning 3–6 separate PCIe transfers per expert swap into a single DMA burst.
2. **Page-Locked (`pin_memory`) CPU RAM Cache:** Storing offloaded experts in pinned host memory lets the GPU DMA engine transfer slabs directly over PCIe without CPU staging copies.
3. **Compute-Transfer Overlap (`unordered=True`):** Immediately dispatches tokens routed to already-resident VRAM experts while streaming missing RAM experts asynchronously (`non_blocking=True`) into a small device ring buffer.

### 1.2 `KTransformers` (`SOSP 2025`) & `KT-FT` (`Oct 2026`): *"Move Compute to Data, Not Data to Compute"*
- **The Bandwidth Asymmetry:** Under single-moment `Muon` (`H5`), one `mini-AGI` expert weighs **`18.9 MB`** in training (`12.6 MB` `fp32` weights + `6.3 MB` `bf16` momentum) or **`6.3 MB`** in `bf16` inference — whereas a single token's activation vector `x` (`512` `bf16` values) is **just `1 KB`** (`>6,000×` smaller!).
- When a cold specialist expert is requested by only a handful of tail tokens in a chunk, shipping the `1 KB` activation to CPU DDR5 RAM, evaluating `SwiGLU(x)` on **Zen 5 `AVX-512 BF16` cores**, and returning `1 KB` to the GPU avoids evicting a hot VRAM slot altogether (`KT-FT` demonstrates `2.5–21.2×` heterogeneous fine-tuning speedups by pairing GPU hot-expert execution with scheduled `AVX-512` tail-expert execution).
- **Frequency Pinning:** High-frequency backbone experts (`70–95%` chunk presence) stay pinned in VRAM while remaining slots rotate dynamically.

---

## 2. Direct Code Inspection of `minagi/paged.py` & Immediate Optimization (`H20` Step 2b)

Inspecting `minagi/paged.py` (`_rearrange`, `_entry`, `_own_moments`) through this lens revealed an immediate temporary-VRAM allocation bottleneck on every slot swap prior to `opt.step()`:
```python
# Before (allocates a temporary bf16 VRAM tensor on every swapped tensor & slot):
o["exp_avg"][s].copy_(src[nm + "_m"].to(dev))

# Fix A1+A3 in Husets Fork v1.5 (direct in-place cast/copy without temporary VRAM allocation):
o["exp_avg"][s].copy_(src[nm + "_m"], non_blocking=True)
```

---

## 3. Empirical Outcome & Roadmap (`H20` Step 2b & Round 5+ Scaling)

1. **Adopted in `Husets Fork v1.5` (`H20` Step 2b — Production on `Woody` & `Labb`):**
   - Verified across `4 windows × 45 steps` (`110,287` stack samples @ `1,000 Hz`): eliminating the redundant `.to(dev)` temporary VRAM allocation and tightening slot rearrangement (`Fix A1+A3`) won **4 / 4 windows (`+35.1 char/s`, `-7.47 ms/step` total, `-6.38 ms/step` in paging)** at bit-identical `5,005 MB` Peak VRAM.
2. **Roadmap for `1,256+` Experts in Rounds 5–8 (`Woody` Ryzen 9 9900X + `64 GB` DDR5):**
   - On `Woody`, `ram_capacity = 640` currently holds the entire `600`-expert Round 3 pool (`11.33 GB`) in DDR5 RAM at a **`1.00` (`100%`) RAM hit rate** (`0` SSD reads after warm-up).
   - As the pool expands toward `1,256+` experts in Rounds 5–8 (and for zero-latency multi-domain chat in `serve.py`), `Woody`'s 12-core Zen 5 CPU (`22` idle threads with native 512-bit `AVX-512 BF16` units) is ideally suited for `KTransformers`-style hybrid tail-expert execution alongside pinned-RAM `UntypedStorage` slabs.
