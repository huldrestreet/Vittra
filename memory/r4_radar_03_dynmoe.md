# 🔭 Runda 4 Research Radar #3: `DynMoE` (`3_DynMoE` — ICLR 2025)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod på disk:** `/opt/data/mini-agi-referensrepon/3_DynMoE/` (`DeepSpeed-0.9.5/deepspeed/moe/sharded_moe.py`, `EMoE/tutel/tutel/gates/gated_multi_gate_t.py`, `EMoE/tutel/tutel/impls/moe_layer.py`, `EMoE/tutel/tutel/impls/losses.py`)  
> **Papper:** Guo et al. (LINs-lab, Westlake Univ.), *"Dynamic Mixture of Experts: An Auto-Tuning Approach for Efficient Transformer Models"*, `arXiv:2405.14297`, accepterad på **ICLR 2025**.

---

## 1. Vad `DynMoE` gör & hur deras kod fungerar

`DynMoE` försöker lösa två klassiska hyperparametrar i vanliga Sparse MoE-modeller:
1. **Hur många experter (`top_k`) ska varje enskild token aktivera?** (En enkel punkt eller ett mellanslag kanske bara behöver 1 expert, medan ett svårt matte- eller resonemangssteg behöver 8–12 experter).
2. **Hur ska poolen automatiskt lägga till och ta bort experter under träning?**

I koden (`sharded_moe.py:500–555, 658–809` och `losses.py:27–42`) löser de detta med tre mekanismer:

### 1.1 `Top-Any Gating` (`GAMoEGateT` i `sharded_moe.py:500–555`)
I stället för att ta `topk(softmax(logits), k)` med ett fast `k`, beräknar `GAMoEGateT` cosinus-likheten mellan en L2-normaliserad token `x` och L2-normaliserade router-rader `sim_matrix`, och jämför mot en **lärbar tröskel `gates[e]` per expert**:
```python
logit_scale = torch.clamp(self.temperature, max=self.clamp_max).exp()
logits = torch.sigmoid(torch.matmul(F.normalize(x, dim=1), F.normalize(sim_matrix, dim=0)) * logit_scale) * self.experts_mask
gates  = torch.sigmoid(self.gates * logit_scale)     # en lärbar tröskel per expert!
active = GAMoEGateBackward.apply(F.relu(logits - gates))  # Straight-Through Estimator (STE) för sign()
top_k  = torch.sum(active > 0, dim=1)
```
- Varje token aktiverar **alla experter där `logits[t, e] > gates[e]`** (`0, 1, 2 ... E` experter!).
- Om en token under inferens hamnar under tröskeln för *alla* experter (`top_k == 0`) faller den tillbaka på `argmax(logits)` (`top_k = 1`).

### 1.2 "Föräldralösa tokens" (*Orphan Tokens*) styr var nya experter föds (`sharded_moe.py:673–680, 780–800`)
Det här är den mest intressanta koddetaljen i hela `DynMoE`-repot:
- Under ett registreringsfönster (`record_routing = True`) sparar routern alla tokens `x` som **inte klarade tröskeln hos någon enda befintlig expert** (`sample_routing == 0`):
  ```python
  sample_routing = torch.sum(torch.sign(logits), dim=1)
  samples_not_routing = input_fp32[sample_routing == 0]
  self.sample_records += torch.sum(samples_not_routing, dim=0)
  ```
- När `add_experts()` sedan anropas (`sharded_moe.py:780–800`), aktiveras en ny expert ur `experts_mask` och **dess router-rad (`sim_matrix[:, new_expert_index]`) sätts direkt till den L2-normaliserade summan av dessa "föräldralösa tokens" (`normalized_sample_records`)**:
  ```python
  normalized_sample_records = self.gate.sample_records / torch.norm(self.gate.sample_records)
  self.gate.wg.sim_matrix.data[:, new_expert_index] = normalized_sample_records.data
  self.gate.wg.gates.data[new_expert_index] = 0.0
  ```
- Med andra ord: **den nya expertens router-rad pekas rakt mot tyngdpunkten av de tokens som ingen befintlig expert ville kännas vid!**

### 1.3 Gram-matris-ortogonalitetsförlust (`diverse_and_simple_gate_loss` i `losses.py:27–42`)
För att hindra att alla experters router-rader klumpar ihop sig lägger `DynMoE` till en hjälpförlust:
```python
sims = torch.matmul(F.normalize(gates, dim=0).T, F.normalize(gates, dim=0))
sim_loss = torch.norm(sims * sim_mask - torch.eye(E) * sim_mask)
```
som straffar cosinus-likhet mellan olika experters router-rader och håller `sim_matrix` nära ortogonal.

---

## 2. Jämförelse: `DynMoE` vs. Vår `Husets mini-AGI` (`Fork v1.4`)

När man granskar `DynMoE`:s faktiska kod mot vår `PagedPool` ser man både var vi redan har löst deras svagheter och var deras idéer kan berika oss:

| Dimension | `DynMoE` (`3_DynMoE`) | `Husets mini-AGI` (`Fork v1.4`) | Analys & Jämförelse |
|---|---|---|---|
| **Skala & Minnesarkitektur** | Alla experter ligger i VRAM samtidigt (`max_expert_num = 4..16` per lager!). "Tillväxt" är bara att slå på en mask-bit (`0 → 1`) för en redan allokerad expert i VRAM. | **3-tier `PagedPool` (`Disk ↔ RAM ↔ 32 VRAM-slots`)** med `496` (snart `1 256`) verkliga experter på ett enda konsumentkort. | **Vi är i en helt annan klass på skalbarhet.** Deras mask-trick fungerar bara för en handfull experter i VRAM. |
| **Hur en ny expert får sina FFN-vikter (`w1, w3, w2`)** | **Ingen viktärvning alls!** Den "nya" experten har bara slumpmässiga startvikter (eller gamla oanvända vikter). | **Enhets-rekombination från 4 samtränade föräldrar (`B2_recomb4`) + energi-reskalning (`B1`)** — barnet föds med 2 048 färdigtränade features! | **Vår födelse-mekanik är överlägsen.** En slumpmässigt initierad expert mitt i träningen (som i `DynMoE`) har noll chans mot mogna experter i en 500-experts pool. |
| **Hur en ny expert får sin router-riktning** | Sätts till **tyngdpunkten av "föräldralösa tokens"** (`samples_not_routing` — tokens där ingen befintlig expert nådde över sin tröskel). | Sätts till **ortogonal nisch mellan de 2 starkaste föräldrarna** (`w_base * r_avg + w_orth * diff_orth`, `H7`). | **Båda är smarta — och de går att kombinera!** Vår vinkel utgår från *föräldrarna*; deras vinkel utgår från *de svåra/hemlösa tokensen i datan*! |
| **Hur en expert gallras (`remove_experts`)** | Om en expert har exakt `0` träffar under ett kort fönster sätts `experts_mask = 0` direkt — **inget ungdomsskydd, ingen Per-Lane Slot-Exclusion!** | **`150M`-teckens ungdomsskydd** (`H11`), **88-blocks Per-Lane Slot-Exclusion** (`H12`), och `Arm 2 (live)`-ablation bland de 8 kallaste vuxna. | **Vår gallring är mycket säkrare.** Deras naiva 0-träffsregel hade skjutit ihjäl både unga och smala specialister. |
| **Antal experter per token (`top_k`)** | **Adaptiv `Top-Any` (`k = 1..E` per token)** via lärbara trösklar `gates[e]`. | Fast `top_k = 8` per token (men vi mäter redan `want = (cum < 0.90).sum() + 1` i `pool.py:542`!). | **Här har `DynMoE` en mycket intressant idé för Runda 4:** att låta lätta tokens ta färre experter (t.ex. `k = 2..4`) och svåra tokens ta fler (`k = 8..12`) inom de 32 kortplatserna! |

---

## 3. 💎 Vad vi tar med oss (Direkt & Indirekt inför Runda 4)

1. **Kombinationen av vår Ortogonala Föräldra-Nisch + `DynMoE`:s "Hemlösa Token-Kompass" (`Orphan-Guided Niche Birth` för Runda 4):**
   - Titta på vad vi redan har i `minagi/pool.py:532–542`: i varje forward-pass räknar vår router redan ut `kept = w.sum(-1)` (hur stor andel av routerns sannolikhetsmassa som fångades av `top_k`)!
   - Om vi i en rullande 512D-buffer (`orphan_centroid`) samlar ett exponentiellt glidande medelvärde av de dolda tillstånden `x` för de tokens som har **lägst `kept` (eller högst token-loss)**, vet vi exakt *var i 512D-rymden modellen just nu känner sig mest osäker*!
   - När en ny pionjär-expert föds i Runda 4 kan vi välja dess 4 föräldrar bland de experter som ligger närmast `orphan_centroid`, och rikta den ortogonala komponenten `diff_orth` **mot `orphan_centroid`**! Då får barnet både **512 samtränade enheter per förälder (från vår `Arm 2`)** *och* **en router-rad som pekar rakt mot de tokens där poolen behöver hjälp (från `DynMoE`)**!
2. **Adaptiv `Top-Any` / Kumulativ Sannolikhetströskel (`nucleus routing`, `cum < 0.90`) inuti de 32 VRAM-slottarna:**
   - Eftersom vårt kort redan har 32 experter inladdade i VRAM för hela 4 096-chunken, och `pool.py:540–542` *redan* räknar ut `srt = sort(probs)` och `cum = srt.cumsum(-1)`, kan vi i Runda 4 testa att låta varje token routa till bara de experter som krävs för att nå t.ex. `90 %` kumulativ massa (eller `probs > gate_threshold`, klampat till `k ∈ [2, 12]`) istället för att tvinga in brus från svaga svans-experter på enkla tecken!
3. **Gram-matris-måttet som diagnostik i vår telemetri:**
   - Vi mäter redan cosinus till närmaste granne i `routers.npz`, men vi kan även logga `||W_norm @ W_norm^T - I||_F` (från `losses.py:37`) i våra diagnosskript för att följa hur ortogonal hela 496-poolen är över tid.
