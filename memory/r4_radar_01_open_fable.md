# 🔭 Runda 4 Research Radar #1: `OpenFable` (`OpenCoven/open-fable`)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod på disk:** `/opt/data/mini-agi-referensrepon/1_open-fable/` (`main.py`, `memory.py`, `depth.py`, `probe.py`, `presets.py`, `data/fable_forge.py`, `data/mythos_bridge.py`)  
> **Ursprung:** Skapad av Valentina Alexander (`@BunsDev` / `OpenCoven`, MIT-licens), baserad på `OpenMythos` (Recurrent-Depth Transformer), inspirerad av `Huginn-3.5B` (`arXiv:2502.05171`), *"Thinking Deeper, Not Longer"* (`arXiv:2603.21676`) och `LoopFormer` (`ICLR 2026`).

---

## 1. Vad `OpenFable` är — och den första viktiga sanningen

Det allra första man ser när man läser koden och `README.md` (rad 7 & 452) är en avgörande kontrast mot oss:
- **`OpenFable` har ingen träningsloop (`train.py` saknas helt!) och inga tränade vikter.** Det är en ren arkitekturprototyp + syntetisk datagenerator (`FableForge`) där författaren visar att `forward()` och `backward()` fungerar på slumpade tensorer.
- **Vi (`Husets mini-AGI`)** har en levande, kontinuerligt tränad modell som läst `~4,56 miljarder` tecken över Runda 1 & 2, med `496` utbytta och mognade experter på disk/RAM/VRAM (`PagedPool`), `MuonAdamW`-optimizer, och skarpa `Prune-Bench`/`Birth-Bench`-mätningar.

Trots att `OpenFable` aldrig tränats i verkligheten innehåller dess kod (`~1 800` rader Python) **fem mycket konkreta arkitektur- och dataidéer** som ligger väldigt nära vår egen Recurrent-Depth + MoE-arkitektur!

---

## 2. Hur deras arkitektur & kod fungerar (Rad för rad mot vår `minagi/`)

### 2.1 Samma grundskelett: `Prelude → Recurrent Block (×T loops) → Coda`
Precis som vår `minagi/recur.py` och `Huginn-3.5B` delar `OpenFable` upp modellen i:
1. **`Prelude` (`n_prelude` lager, körs 1 gång):** Kodar in token-sekvensen till en fryst input-representation `e` (`[B, S, D]`).
2. **`RecurrentBlock` (1 delat viktlager som loopas `T` gånger):** Förfinar det dolda tillståndet `h_t` steg för steg i djupet.
3. **`Coda` (`n_coda` lager, körs 1 gång) + vikt-knuten `lm_head`:** Avkodar det färdigtänkta latenta tillståndet till tecken-/token-logits. *(I vår nuvarande `mini-AGI` har vi `n_prelude=2, n_recur=1, n_coda=0`).*

### 2.2 Deras rekurrenta uppdateringsregel (`main.py:479–488`)
I vår `minagi/recur.py` har vi en `depth_emb` per loop-steg. `OpenFable` använder i stället en **identitets-biaserad ankarekvation** (från `arXiv:2603.21676`) kombinerad med **per-loop LoRA-adaptrar**:
```python
h_new = self.layer(h, freqs_cis, mask)
h_new = self.A * h + self.B * e + self.C * m_broadcast + h_new
h_new = self.lora_adapters[t](h_new)   # h_new + B_t(A_t(h_new)), rank=8, B_t init=0
```
- **`B * e` (Input-ankaret):** Vid *varje* loop-steg `t` injiceras original-inbäddningen `e` från Prelude in i `h_{t+1}` med en lärd skalär `B`. Det förhindrar att djupa rekurrenta loopar (t.ex. vid `t = 16..24`) "glömmer" vad som faktiskt stod i meningen medan de tänker!
- **`LoRAAdapter` per loop-index `t` (`main.py:362–376`):** I stället för bara en additiv vektor `depth_emb[t]` (512 parametrar per steg som hos oss) lägger de en pytteliten lågrankad matris `B_t @ A_t` (`dim → rank 8 → dim`, initierad till `0`) på varje loop-varv `t`. Det kostar bara `2 × 512 × 8 = 8 192` parametrar per loop-steg (totalt `~0,2M` parametrar för 24 loopar!), men låter loop 1 göra *en* sorts transformation (t.ex. syntax) och loop 16 göra en *annan* (t.ex. logisk slutledning) med samma delade kärnblock!

### 2.3 `FableMemory` (`memory.py`) — Latent karaktärs- och världsminne mellan fönster
- När vårt 4 096-teckens kontextfönster tar slut och töms i `mini-AGI`, försvinner attention-cachen.
- `OpenFable` löser det genom en liten extern latent minnesbank (`FableMemory`) som håller:
  * `CharacterState` (upp till 16 namngivna personer/entiteter: `entity_embedding`, `trait_vector`, `relationship_matrix`)
  * `WorldState` (`location_embeddings`, `time_anchor`, `causality_stack` — öppna premisser/löften som ännu inte lösts ut).
- Var `128`:e token skrivs sista dolda tillståndet `h_last` tillbaka till entitetens vektor via EMA (`entity_emb ← 0.9 * entity_emb + 0.1 * Encoder(h_last)`), och vid varje loop-steg läses minnet in som `C * m_broadcast`.

### 2.4 `CoherenceProbe` (`probe.py`) — Gratis Logit-Lens per loop-steg
- Eftersom `lm_head` delar vikter med token-embeddingen (`tie_embeddings = True`, precis som hos oss!), projicerar `CoherenceProbe` det dolda tillståndet `h_t` genom `lm_head` **efter varje loop-varv `t = 1..T`** (helt utan extra parametrar, `torch.no_grad()`):
  * Mäter hur entropin i topp-`k` sjunker från loop 1 till loop `T` (`coherence_t = 1 - H_t / log(k)`).
  * Mäter **`character_drift`**: om sannolikhetsmassan för ett namn eller nyckelbegrepp fanns i loop 2 men tappades bort i loop 16 flaggar proben att modellen "tappade tråden" under tankeloopen!

### 2.5 `NarrativeDepthController` (`depth.py`) & `FableForge` (`data/fable_forge.py`)
- I stället för att alltid köra samma medeldjup (`train_steps_mean = 12.8` som i vår Poisson-sampler) styr `NarrativeDepthController` minsta och högsta antal loopar efter uppgiftens art:
  * `action` (ytlig text): `4–8` loopar
  * `dialogue` (persona & röst): `8–16` loopar
  * `exposition` / djup logik: `16–32` loopar
- Och deras datagenerator **`FableForge` (`fable_forge.py`, ren Python stdlib!)** genererar syntetiska träningsuppgifter där svårighetsgraden är matematiskt bunden till antal loopar som krävs:
  1. `character_trace`: Följ en persons plats, känsla och sällskap genom `3..9` scener bland `2..7` personer (`loops = f(n_chars, n_scenes)`).
  2. `coherence_challenge`: Hitta en planterad motsägelse i en text — från enkel `name_drift` (`4` loopar) och `location_contradiction` (`8` loopar) till `timeline_error` (`16` loopar), `relationship_error` (`16` loopar) och `trait_reversal` (`32` loopar, när någon plötsligt handlar tvärtemot sin karaktär!).
  3. `narrative_completion`: Skriv en fortsättning som uppfyller `2..8` samtidiga villkor.

---

## 3. Jämförelse: Vad är likt och vad skiljer mot vår `Husets mini-AGI`?

| Område | `OpenFable` (`1_open-fable`) | `Husets mini-AGI` (`Fork v1.4`) | Vem ligger före & varför? |
|---|---|---|---|
| **Verklig träning & Optimizer** | Ingen träningsloop, inga vikter, ej testad under `Muon`. | `~4,56B` lästa tecken, `MuonAdamW` + `Governor` + `Plasticity`, `0,6945` held-out. | **Vi är hästlängder före** — vi har en verklig, levande modell och full träningsinfrastruktur. |
| **MoE-arkitektur** | Naiv Python-dubbelloop (`for k ... for e_idx`) med alla experter i VRAM; men har **`n_shared_experts` (alltid påslagna delade experter)**. | **3-tier `PagedPool` (`Disk ↔ RAM ↔ 32 VRAM-slots`)**, `496` experter på 6 GB VRAM, ortogonal nisch-födsel, 4-föräldrars rekombination. | **Vår `PagedPool` + livscykel är överlägsen**, men deras **`n_shared_experts = 1`** (en fast delad bas-MLP bredvid de routade experterna, som i DeepSeek-V2/V3) är mycket intressant! |
| **Tokenisering** | Subword (`vocab_size = 32 000`). | Byte-nivå (`vocab_size = 265`). | Olika filosofi — byte-nivå ger oss perfekt stavnings- och morfologifrihet utan tokenizer-artefakter. |
| **Rekurrent steg (`h_{t+1}`)** | `A*h_t + B*e + C*m + Layer(h_t)` + **per-loop `LoRAAdapter(rank=8)`** + `LayerScale`. | `h + Layer(h + depth_emb[t])` med PonderNet-halting. | **Här har `OpenFable` tre eleganta byggstenar** (`B*e` input-ankare, per-loop `LoRAAdapter` och `CoherenceProbe`). |
| **Träningsdata för djup-tänkande** | **`FableForge`**: Syntetiska spårnings- och motsägelseuppgifter med känt loop-djup (`4, 8, 16, 32`). | Våra 12 Runda 3-lanes (dialog, matte, prosa, wiki, huset). | **`FableForge`-idén (översatt till svenska!)** passar rakt in i vår Runda 4! |

---

## 4. 💎 Vad vi kan ha nytta av — Direkt (utan ombyggnad) & Indirekt (i Runda 4)

### A. Direkt nytta (kan användas som read-only analysverktyg redan nu / i Runda 3!)
1. **En egen `CoherenceProbe` (Logit-Lens över våra 24 rekurrenta steg i `minagi/recur.py`):**
   - Eftersom vår modell *också* har vikt-knuten `lm_head` (`tie_embeddings: true`), kan vi i ett helt read-only diagnosskript projicera `h_t` genom `lm_head` vid var och en av de `1..24` rekurrenta looparna på `Woody`!
   - Då kan vi för första gången **se inuti hennes tankeloop varv för varv**: vid vilket loop-varv (`t = 3`, `t = 8` eller `t = 18`?) bestämmer hon sig för svaret i matematik eller svensk dialog, och när vandrar ett ord iväg (`drift`)? Det kostar **0 parametrar** och **0 ändringar i träningskoden**!

### B. Starkaste kandidaterna att testa inför Runda 4 (på Labbet)
2. **Svensk `FableForge`-lane för Runda 4 (*Karaktärsspårning, Motsägelse-jakt & Relationsminne på svenska*):**
   - Vi har redan `fable_forge.py` (ren stdlib-Python) på disk. Tillsammans med **Saga** och **Linnea** kan vi bygga en **svensk & tvåspråkig variant av `FableForge`** för Runda 4:
     * *Tillståndsspårning över scener:* Följ personer, platser och föremål genom 3–8 scener.
     * *Motsägelse-detektion (`coherence_challenge`):* Hitta var en tidslinje, en relation eller en karaktärsegenskap plötsligt motsäger sig själv i en berättelse eller ett politiskt/logiskt resonemang!
   - Det tränar modellen i exakt det som små modeller annars har svårast för: **långsiktig konsistens och slutledning över flera steg**.
3. **Per-loop `LoRAAdapter(rank=8)` i `minagi/recur.py` (Runda 4-arkitekturtest):**
   - I dag delar alla 24 rekurrenta varv på exakt samma attention-projectioner och router, med bara en additiv 512D-vektor `depth_emb[t]` som talar om vilket varv vi är på.
   - Att lägga till en noll-initierad `LoRAAdapter(d_model=512, rank=8)` per loop-varv `t` (`B_t = 0` vid start → 100 % bakåtkompatibelt med befintliga checkpoint-vikter vid cutover!) kostar bara `~196k` parametrar (`<0,05 %` av modellen), men ger varje tankevarv `t = 1..24` en egen lärbar låg-rank-styrning!
4. **Input-ankaret `B * e` i den rekurrenta loopen (`h_{t+1} = h_t + B * e + layer(h_t)`):**
   - En enda lärbar skalär `B` (initierad till `0.0`, så den stör ingenting vid start!) som låter det rekurrenta blocket vid djupa tankevarv (`t = 12..24`) läsa tillbaka en bråkdel av Prelude-utsignalen `e`.
5. **Idén bakom `FableMemory` (Extern episodisk/entitets-vektor mellan fönster):**
   - Inför Runda 4/5 (där vi även ska titta på **Repo #2: `Titans` / `TTT-LM`** imorgon!) ger `FableMemory` oss en enkel referens för hur en komprimerad tillståndsvektor `m` kan bäras vidare från ett 4 096-fönster till nästa så att modellen minns vem den pratar med över långa samtal.
