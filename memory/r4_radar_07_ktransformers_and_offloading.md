# 🔭 Runda 4 Research Radar #7: `KTransformers` (`7a`, SOSP 2025 + `KT-FT` 2026) & `Mixtral-Offloading` (`7b`)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod & artiklar på disk:**  
> - `7a_ktransformers/` (MADSys Lab @ Tsinghua Univ. / Approaching.AI — *KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models*, **ACM SOSP 2025**, samt *KTransformers-FineTune (KT-FT): Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning*, okt 2026: `kt-kernel/operators/moe-sft-tp.hpp`, `kt-kernel/python/experts_base.py`, `papers/kt-ft/`)  
> - `7b_mixtral-offloading/` (Denis Mazur, Vsevolod Glukhov & Artyom Eliseev — *Fast Inference of Mixture-of-Experts Language Models with Offloading*, `arXiv:2312.17238`: `src/expert_cache.py`, `src/expert_wrapper.py`, `src/custom_layers.py`, `src/triton_kernels.py`)

---

## 1. Vad `7b_mixtral-offloading` och `7a_ktransformers` gör

Båda projekten angriper exakt den systemutmaning som vår `PagedPool` (`minagi/paged.py`) löser på ett konsumentkort: **hur man kör och tränar en MoE-modell vars expertpool är mycket större än GPU:ns VRAM**. Men de gör det på två helt olika (och komplementära) nivåer:

### 1.1 `7b_mixtral-offloading`: Pinned `UntypedStorage` + Asynkrona dubbelbuffrade DMA-swappar
När man läser `src/expert_wrapper.py` (rad 35–75) och `src/expert_cache.py` (rad 55–199) i `7b` ser man tre eleganta hårdvarugrepp:
1. **En sammanhängande `torch.UntypedStorage` per expert (`replace_layer_storage`, rad 35–75):**
   - I stället för att lagra `w1`, `w2` och `w3` som tre separata tensorer (som kräver 3–6 separata PCIe-anrop vid varje swap) packar `replace_layer_storage()` in alla expertens tensorer i **ett enda sammanhängande minnesblock (`UntypedStorage`)**, där `w1, w2, w3` bara är zero-copy-vyer (`storage[start:end].view(shape)`)!
2. **Page-locked (`pin_memory`) RAM-cache (`expert_cache.py:67–74`):**
   - Alla experter som ligger i CPU-RAM (`offloaded_storages`) och i swap-buffertarna ligger i **pinned memory (`torch.UntypedStorage(size).pin_memory(device)`)**. Det gör att GPU:ns DMA-motor kan kopiera en hel expert över PCIe utan att CPU:n först måste mellanlagra datan i en staging-buffert!
3. **`unordered=True` + Asynkron bakgrundsladdning (`expert_cache.py:135–194`):**
   - När ett lager behöver t.ex. 8 experter, varav 6 redan finns i VRAM (`pre_loaded_experts`) och 2 ligger i RAM (`infos_to_load`), **börjar GPU:n omedelbart räkna på de 6 experterna som redan finns i VRAM** medan de 2 saknade experterna kopieras in i bakgrunden med `copy_(..., non_blocking=True)` till en liten ringbuffert (`device_expert_buffers`)!

### 1.2 `7a_ktransformers` (SOSP 2025) & `KTransformers-FineTune` (`KT-FT`, okt 2026): *"Flytta beräkningen till datan — inte datan till beräkningen!"*
`KTransformers` och den nya träningsartikeln `KT-FT` (`papers/kt-ft/README.md` & `kt-kernel/operators/moe-sft-tp.hpp`) tar steget bortom ren PCIe-offloading:
1. **Det fundamentala räkneexemplet i `KTransformers`:**
   - En enskild expert i vår `mini-AGI` väger **`18,9 MB`** på kortet under träning (`w1+w3+w2 = 12,6 MB` i `fp32` + `exp_avg = 6,3 MB` i `bf16`), eller **`6,3 MB`** i `bf16` vid inferens.
   - Men **aktiveringsvektorn `x`** för ett token är bara `512` `bf16`-tal = **`1 KB`**!
   - Om en "kall" specialist-expert bara behövs av en handfull tokens i en chunk (eller under `serve.py`-chatt), är det `>1 000×` mindre data att skicka **`1 KB`-aktiveringen till CPU:n**, låta CPU:ns **AVX-512 BF16-kärnor** räkna ut `SwiGLU(x)` direkt i DDR5-RAM, och skicka tillbaka `1 KB`-svaret till GPU:n — samtidigt som GPU:n räknar de 32 "heta" experterna i VRAM!
2. **`KT-FT` (`moe-sft-tp.hpp`, okt 2026): Heterogen CPU+GPU-träning med `2,5–21,2×` högre genomströmning:**
   - `KT-FT` visar att detta fungerar även för **träning (forward + backward)**: de "heta" experterna (och eventuella delade LoRA-adaptrar) körs på GPU:n, medan svans-experter körs direkt på CPU:n med AVX-512 i en schemalagd pipeline (`submit_with_cuda_stream`).
3. **Frekvens-baserad expertplacering (`experts-sched-Tutorial.md`):**
   - De mest högfrekventa bas-experterna ("ryggradsexperterna") nålas fast permanent i VRAM (`frequency` strategy), medan övriga kortplatser roterar dynamiskt.

---

## 2. Jämförelse mot vår `minagi/paged.py` (`PagedPool`) — och ett direkt fynd i vår kod!

När jag läste vår egen `minagi/paged.py` (rad 242–252 och 1014–1106) med `7b` och `7a` som lins upptäckte jag exakt hur våra CPU↔GPU-kopior fungerar idag:

```python
# I minagi/paged.py rad 1018–1019 (_rearrange, inladdning RAM -> VRAM):
for p, nm in tensors:
    p.data[s].copy_(src[nm])

# I minagi/paged.py rad 1041–1048 (_entry, utparkering VRAM -> RAM):
ent = {nm: p.data[s].detach().to("cpu", copy=True) for p, nm in tensors}
...
ent[nm + "_m"] = o["exp_avg"][s].to(torch.bfloat16).to("cpu", copy=True)

# I minagi/paged.py rad 1103 (_own_moments, före opt.step()):
o["exp_avg"][s].copy_(src[nm + "_m"].to(dev))
```

### Titta på vad som händer i de tre kodblocken ovan i `minagi/paged.py`:
1. **Ingen `pin_memory()` i `self.tiers.ram`:**
   Tensorerna i `self.tiers.ram` skapas med `torch.from_numpy(z[k])` eller `.to("cpu", copy=True)` — alltså i **vanligt, icke-låst (pageable) CPU-minne**!
2. **Synkrona PCIe-kopior utan `non_blocking=True`:**
   Eftersom käll-/måltensorerna i RAM inte är pinnade (`pin_memory()`), och `.copy_()` / `.to("cpu")` anropas utan `non_blocking=True`, blir varje enskild tensor-kopia (`w1, w3, w2, w1_m, w3_m, w2_m` = **6 separata anrop per utbytt expert!**) en **blockerande synkronisering** mellan CPU och GPU!
3. **Dubbel-allokering i `_own_moments()` (rad 1103):**
   `o["exp_avg"][s].copy_(src[nm + "_m"].to(dev))` allokerar *först* en temporär `bf16`-tensor `src[nm + "_m"].to(dev)` i VRAM, kopierar `bf16`-datan dit, konverterar + kopierar sedan in i `o["exp_avg"][s]` (`fp32`), och frigör därefter den temporära VRAM-tensorn — i stället för `o["exp_avg"][s].copy_(src[nm + "_m"], non_blocking=True)`!

---

## 3. 💎 Vad vi tar med oss (Direkt till Runda 3-forken & Indirekt till Runda 4!)

1. **⚡ DIREKT OPTIMERING (kan läggas in direkt i vår nya Runda 3-fork!): Pinned RAM + `non_blocking=True` + direkt `copy_` i `_own_moments` i `minagi/paged.py`:**
   - I `_own_moments()` (rad 1103): byt `o["exp_avg"][s].copy_(src[nm + "_m"].to(dev))` mot direkt `o["exp_avg"][s].copy_(src[nm + "_m"], non_blocking=True)` (slipper en hel temporär VRAM-allokering per moment och per slot vid varje swap!).
   - I `Tiers` (`paged.py`): om vi pinnar tensorerna i `self.tiers.ram` (eller håller en liten pool av pinnade CPU-buffertar som i `7b`) och kör `non_blocking=True`, kan PCIe-bussen skyffla `w1, w3, w2` i en enda asynkron ström!
2. **🔥 INDIREKT NYTTA FÖR RUNDA 4 / RUNDA 5 (från `7a_ktransformers` + `KT-FT`): Utnyttja `Woody`:s 12-kärniga Ryzen 9 9900X (`AVX-512 BF16`) för kalla experter!**
   - `Woody` har en **AMD Ryzen 9 9900X (Zen 5 med äkta 512-bitars `AVX-512 BF16`-hårdvara och 64 GB DDR5 RAM)** där 22 av 24 trådar står helt sysslolösa under träning!
   - När vår expertpool i Runda 4–5 växer till `1 256+` experter (eller vid blixtsnabb inferens i `serve.py`), visar `KTransformers` att vi **inte ens behöver begränsa en forward till `resident = 32` experter på kortet**:
     * De 32 hetaste experterna körs på RX 9070 i VRAM,
     * Och om ett ovanligt ord eller en smal fråga vill åt 1–2 kalla specialist-experter i `tiers.ram`, kan Ryzen 9 9900X köra deras `SwiGLU` direkt i DDR5-RAM med `AVX-512 BF16` utan att någonsin vräka en enda expert ur VRAM!
3. **Nålning av "Ryggradsexperter" (`Frequency Pinning` ur `7a`):**
   - Vi vet från vår egen biografi-analys på `Woody` att `~6–8` ryggradsexperter (som `uid 611` och `uid 48`) används i nästan varje chunk (`70–95 %` av tiden). Genom att låsa en liten kärna av de mest frekventa experterna i VRAM slipper de någonsin åka ut och in vid tillfälliga domänbyten!
