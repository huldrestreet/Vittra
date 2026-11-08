# 🔭 Runda 4 Research Radar #2: `Titans` & `TTT-LM` (`2a`, `2b`, `2c`)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod på disk:**  
> - `2a_titans-pytorch-mlx/` (Delanoe Pirard / Aedelon — komplett PyTorch + MLX-implementation av Google Research *Titans*, `arXiv:2501.00663` & *Titans Revisited*, `arXiv:2510.09551`, med `MAC`, `MAG`, `MAL`, `LMM` och 105 enhetstester)  
> - `2b_titans-pytorch-lucidrains/` (Phil Wang / `lucidrains` — `titans-pytorch` med `AssocScan`, `Muon`-inspirerad `newtonschulz5` på överrasknings-uppdateringen från *ATLAS* / *TTT Done Right*, `Value Residual Learning`, och byte-nivåträning på `enwik8` `num_tokens=256`)  
> - `2c_ttt-lm-pytorch/` (Yu Sun et al., Stanford/UCSD/Meta — officiell PyTorch-referens för *Learning to (Learn at Test Time): RNNs with Expressive Hidden States*, `arXiv:2407.04620`, `TTT-Linear` & `TTT-MLP`)

---

## 1. Grundidén i `TTT-LM` (`2c`) och `Titans` (`2a`, `2b`): Vad gör de?

Alla tre repona angriper samma fundamentala begränsning i vanliga Transformers:
- **Problemet:** Attention har exakt minne *inuti* sitt kontextfönster (t.ex. `4 096` tecken), men så fort fönstret tar slut och KV-cachen töms glömmer modellen allt den just läst.
- **Lösningen (*Test-Time Training / Neural Long-Term Memory*):** I stället för en passiv vektor som dolda tillstånd i en RNN, låter man **det dolda tillståndet över fönstergränserna vara ett eget litet neuralt nätverk (`MemoryMLP`, 1–2 lager)** vars vikter `M_t` **uppdateras live med gradient-nedstigning medan modellen läser texten** — även under inferens/evaluering (`with torch.enable_grad():`)!

### De tre ekvationerna i `Titans` (`2a/src/titans/memory.py` & `2b/titans_pytorch/neural_memory.py`):
1. **Associativ minnesförlust (Eq. 12):**
   Modellen projicerar inkommande tillstånd `x_t` till nyckel `k_t = L2Norm(SiLU(Conv1d(W_k x_t)))` och värde `v_t = SiLU(Conv1d(W_v x_t))`, och mäter hur väl minnes-MLP:n `M_{t-1}` kan återskapa `v_t` från `k_t`:
   `ℓ(M_{t-1}; x_t) = ||M_{t-1}(k_t) - v_t||²`
2. **Överraskning (*Surprise*) med Momentum (Eq. 14):**
   Om något oväntat händer i texten blir gradienten `∇ℓ` stor (= hög *surprise*). Genom att ha **momentum `S_t`** på gradienten fortsätter minnet att skriva in sammanhanget även på stegen *efter* chocken (precis som mänskligt episodiskt minne minns detaljerna runt en oväntad händelse!):
   `S_t = η_t · S_{t-1} - θ_t · ∇_M ℓ(M_{t-1}; x_t)`
3. **Minnesuppdatering med adaptiv glömska / Weight Decay (Eq. 13):**
   `M_t = (1 - α_t) · M_{t-1} + S_t`
   där glömske-gaten `α_t`, inlärningstakten `θ_t` och momentum-gaten `η_t` alla är **databeroende** (beräknas ur `x_t` via `Sigmoid(Linear(x_t))`).

---

## 2. De tre sätten att koppla ihop Minne och Attention i `Titans` (`2a`)

I `2a_titans-pytorch-mlx/src/titans/models.py` är alla tre varianterna från Google-pappret implementerade:
1. **`MAC` (*Memory as Context* — Bäst på lång kontext / BABILong 97,95 %):**
   - Före varje attention-segment hämtar modellen minnes-tokens `h_t = M_{t-1}(q_t)` ur det neurala långtidsminnet, klistrar in dem före segmentets vanliga tokens tillsammans med fasta `persistent_tokens` (`[persistent || h_t || x_t]`), kör vanlig causal Attention, och uppdaterar sedan `M_t` med utsignalen `y_t`.
2. **`MAG` (*Memory as Gate* — Snabbast vid streaming & lägst perplexitet på språkmodellering):**
   - Två parallella grenar: Gren A kör vanlig Sliding-Window Attention `y = Attn(x)`, Gren B kör det neurala långtidsminnet `m = M_t(x)`, och utsignalerna kombineras med elementvis gating `o = y ⊗ m`. Ingen uppdelning i segment krävs!
3. **`MAL` (*Memory as Layer*):**
   - Kör först det neurala minnet `y = M_t(x)` som ett eget lager och därefter Attention `o = Attn(y)` ovanpå.

---

## 3. Fem guldkorn i `2b_titans-pytorch-lucidrains` (`lucidrains`) & `2a`

När man läser koden i `2b_titans-pytorch-lucidrains/titans_pytorch/neural_memory.py` och `train_mac.py` hittar man fem tekniska detaljer av högsta klass:

1. **`newtonschulz5` på överrasknings-uppdateringen (`neural_memory.py:164, 809` — `spectral_norm_surprises = True`):**
   - `lucidrains` har lagt in fyndet från 2025 års uppföljningspapper *ATLAS* och *Test-Time Training Done Right*: han kör **exakt samma 5-stegs Newton-Schulz-polynom `(3.4445, -4.7750, 2.0315)` som vi använder i `minagi/muon.py`** på själva överrasknings-matrisen `S_t` innan den adderas till minnet `M_t`!
   - **Varför?** Utan spektral-normalisering kan en serie likartade tokens få snabbtidsminnet `M_t` att explodera längs en enda rank-1-riktning och radera äldre minnen i matrisen. Med `newtonschulz5(update)` tvingas varje ny minnesinskrivning bli ortogonal/isometrisk — **exakt samma matematiska grundprincip som i vår `Muon`-optimizer, nu använd inuti arbetsminnet under läsning!**
2. **Byte-nivåträning (`num_tokens = 256` på `enwik8` i `train_mac.py`):**
   - `2b` tränar direkt på råa bytes (`0..255`), exakt som vår `mini-AGI` (`vocab_size = 265`), och använder `AssocScan` (parallell associativ scan över chunks) så att momentum- och decay-ekvationerna kan beräknas parallellt på GPU i stället för sekventiellt token för token.
3. **Sakana AI:s `store_with_lookahead_value` (`neural_memory.py:707`):**
   - I stället för att lära minnet att associera `k_t → v_t` (samma tidssteg) kan minnet lagra `k_t → v_{t+1}` (nästa tidssteg), så att långtidsminnet lär sig *vad som brukar följa på* en händelse i stället för bara vad händelsen var!
4. **`neural_mem_weight_residual` (`train_mac.py:61` & `Value Residual Learning` `arXiv:2410.17897`):**
   - Låter minnesvikterna (och attention-värdena `V`) i ett djupare lager få en lärd residual-koppling från föregående lagers vikter/värden.
5. **Oberoende bekräftelse av vår GPU→CPU-synk-upptäckt (`2a/src/titans/memory.py:439`):**
   - På rad 439 i `2a` står kommentaren: `# Note: Triton path disabled - .item() calls cause CPU-GPU sync slowdown` — exakt samma fälla som vi hittade i `_f()` och `usage_share()` i vår `Fork v1.3/v1.4` (`H4`)!

---

## 4. Jämförelse: `Titans / TTT-LM` vs. Vår `Husets mini-AGI`

Det vackra när man jämför `Titans` med vår `mini-AGI` är att vi redan har **2 av `Titans` 3 minneslager**, men löst på ett annat (och i långtidsledet mycket mer skalbart) sätt:

| Minnesnivå (Kognitiv modell) | I `Titans` (`2a / 2b`) | I vår `Husets mini-AGI` (`Fork v1.4`) | Vem är starkast & var finns luckan? |
|---|---|---|---|
| **1. Korttidsminne (Exakt kontext)** | Causal / Sliding-Window Attention inom segmentet. | Causal RoPE-Attention inom `4 096`-teckensfönstret + 24 rekurrenta tankevarv. | **Lika i fönstret, vi starkare i djupet** (våra 24 PonderNet-varv ger mer beräkning per tecken). |
| **2. Permanent / Semantiskt Långtidsminne (Färdigheter & Världsbild)** | Bara 4–16 fasta `persistent_mem_tokens` (`~10k` parametrar) + vanliga täta FFN-lager. | **Vår 3-tier `PagedPool` med `496` (snart `1 256`) växande SwiGLU-experter (`~2,6B–4,0B` parametrar)** + `LiveLearner` som uppdaterar vikterna med `Muon`. | **Vi är överlägsna på permanent kapacitet** — vår modell kan växa sin hjärna med hundratals specialister på disk/RAM. |
| **3. Episodiskt Arbetsminne *mellan* 4 096-fönster (under `eval` / samtal utan full viktuppdatering)** | **`NeuralMemory` (`M_t`)**: En liten snabbvikts-MLP som uppdateras per chunk med `newtonschulz5`-överraskning och bärs vidare från fönster till fönster även under `eval()`! | **Vår lucka idag:** När `r.pos` passerar `4 096` tecken i `FileReader` eller `FolderEvaluator` töms KV-cachen (`caches = None`), och det föregående fönstret glöms! | **Här har `Titans` (`MAG` / `MAC` med `newtonschulz5`-snabbvikter) precis den pusselbit vi saknar!** |

---

## 5. 💎 Vad vi kan ha nytta av inför Runda 4 (Direkt & Indirekt)

1. **Vår starkaste Runda 4-arkitekturkandidat: Ett `Titans-MAG` + `Muon`-snabbviktsminne mellan 4 096-fönster (`Fast Episodic Memory`):**
   - Tänk dig vad som händer om vi i Runda 4 behåller hela vår snabba `PagedPool` (`496+` experter för permanent kunskap) och våra 24 rekurrenta varv, men lägger till **en enda lättviktig `NeuralMemory`-modul (`MAG`-stil, `dim=512`, `hidden=256`, `~0,25M` parametrar)** vars tillstånd `(M_t, S_t)` **inte nollställs** när 4 096-fönstret rullar över i `FileReader`!
   - Och eftersom vi *redan* har `newtonschulz5` i `minagi/muon.py`, kan vi använda `lucidrains` `spectral_norm_surprises = True` (`newtonschulz5` på överrasknings-gradienten `S_t`) direkt ur vår egen kodbas utan ett enda externt bibliotek!
   - Då får vår modell alla tre mänskliga minneslagren:
     * **Korttidsminne:** Attention + 24 tankevarv inom `4 096` tecken.
     * **Episodiskt arbetsminne (timmar/kapitel):** `Titans` `M_t`-snabbvikter (med `newtonschulz5`-surprise) som bär tråden från fönster till fönster genom en hel bok eller ett långt samtal — även i `eval()`!
     * **Permanent långtidsminne (livstid):** Våra hundratals växande `PagedPool`-experter!
2. **Enkel A/B-kandidat i stammen (`Value Residual Learning` från `2b`):**
   - Att skicka med en lärd skalär residual från första Prelude-lagrets `V`-tensor (`v_0`) till det rekurrenta blockets `V`-tensor (`v_t = v_t + λ * v_0`, med `λ = 0` vid start → 100 % bakåtkompatibelt med frysta R3-vikter!). Det är 3 rader kod och har i både `Titans-lucidrains` och `arXiv:2410.17897` gett lägre loss helt gratis.
