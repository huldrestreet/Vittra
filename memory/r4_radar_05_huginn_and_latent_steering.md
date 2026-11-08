# 🔭 Runda 4 Research Radar #5: `Huginn-3.5B`, `recpre-adapt` & `steering-latent-reasoning` (`5a`, `5b`, `5c`)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod på disk:**  
> - `5a_huginn-recurrent-pretraining/` (Jonas Geiping, Tom Goldstein et al., Univ. of Maryland / LLNL — `Huginn-0125` 3.5B tränad på 4 096 AMD MI250X GPU:er, `arXiv:2502.05171`, `recpre/raven_modeling_minimal.py`, `recpre/model_dynamic.py`, `recpre/optim.py`)  
> - `5b_recpre-adapt/` (Max Yu & Zheyang Xiong — *"Exploring Adaptive Compute with Recurrent Depth Transformers"*, RL-tränad early-exit-policy och det kritiska fyndet om *Mixed-Depth Attention*)  
> - `5c_steering-latent-reasoning/` (Linear Reasoning Features i rekurrent latent rymd, `arXiv:2503.23084` applicerat på `Huginn-0125`: `compute_candidate_directions.py`, `compute_directions.py`, `projection_hook/`)

---

## 1. `5a_huginn-recurrent-pretraining`: Den direkta förebilden till `mini-AGI`:s rekurrenta stam

När man läser `recpre/raven_modeling_minimal.py` i `5a` ser man omedelbart släktskapet med vår `minagi/recur.py`:
- `volotat` byggde `mini-AGI`:s rekurrenta stam (`Prelude → adapter(cat([h, x])) → Recurrent Block → Coda → ln_f → lm_head`) med direkt inspiration från `Huginn-0125`!
- Men när vi jämför `raven_modeling_minimal.py` rad för rad med vår `minagi/recur.py` framträder **fyra viktiga arkitekturskillnader**:

1. **`SandwichBlock` (`norm_1, norm_2, norm_3, norm_4` i `raven_modeling_minimal.py:512–536`):**
   ```python
   attn_out = self.attn(self.norm_1(x), freqs_cis, step_idx, mask, past_key_values)
   x = self.norm_2(attn_out + x)
   x = self.norm_4(self.mlp(self.norm_3(x)) + x)
   ```
   `Huginn` använder **både Pre-RMSNorm (`norm_1`, `norm_3`) och Post-Residual RMSNorm (`norm_2`, `norm_4`)** runt varje sublager! Det tvingar det rekurrenta tillståndet `x` att ligga kvar på exakt samma sfär (`||x|| ≈ sqrt(d_model)`) oavsett om modellen kör `4`, `32` eller `128` loop-varv — och förhindrar helt att normen av `x` driver iväg med djupet.
2. **Slumpad startvektor `initialize_state` (`trunc_normal_`) & Test-Time Noise (`_maybe_inject_noise`, rad 804–837):**
   - Hos oss startar det rekurrenta tillståndet `h` som `torch.zeros_like(x)` (`recur.py:248`).
   - I `Huginn` initieras `x_0` med trunkerat normalfördelat brus `N(0, std)`, och under inferens kan modellen injicera avklingande brus (`n / (step + 1)` eller `n / sqrt(step + 1)`) i varje varv för att utforska olika tankebanor på samma fråga (*Best-of-N i latent rymd utan att sampla olika ord!*).
3. **KV-cache-delning över rekurrenta varv (`HuginnDynamicCache.update`, rad 380–421):**
   `Huginn` testar fyra strategier för hur varv `t` läser tidigare tokens KV-cache (`full`, `latest-m4` modulo-4, `skip`, `randomized`).
4. **Trunkerad BPTT i `Huginn` (`mean_backprop_depth = 8` av `32` varv) vs. Full BPTT i `mini-AGI` (`bptt_window = 24` av `24`):**
   `Huginn` körde de första ~24 varven under `torch.no_grad()` och backpropagerade bara genom de sista 8 varven. Vår `mini-AGI` har `bptt_window: 24` (= `max_steps: 24`), så gradienten hos oss når hela vägen tillbaka till varv 1!

---

## 2. `5b_recpre-adapt`: Den stora vetenskapliga lärdomen — *"Mixed-Depth Attention fungerar bara om modellen tränats med det!"*

`5b_recpre-adapt` (`docs/index.md`) är en guldgruva därför att författarna ärligt dokumenterar ett **misslyckande som avslöjar en djup sanning om rekurrenta Transformers**:
- De tränade en RL-baserad early-exit-modul (`raven_exit_model.py` / `predict_loops.py`) ovanpå den färdigtränade `Huginn-0125` för att låta lätta tokens stanna vid t.ex. `4` varv och svåra tokens köra `16–32` varv.
- På teacher-forced valideringsförlust (där alla tokens i sekvensen körde samma djup) såg det lysande ut (`E[r] = 14,79` slog fast `r = 15`).
- **Men vid riktig autoregressiv generering på `ARC-Easy` och `HellaSwag` kollapsade träffsäkerheten från `64,27 %` till `37,46 %`!**
- När de testade att varva djup varannan token (`8/12-alt`: udda tokens kör 8 varv, jämna kör 12 varv) fick modellen **`52,44 %`** — alltså *sämre* än att bara köra `4` varv på alla tokens (`52,82 %`), trots 2,5× mer beräkning!
- **Varför kollapsade `Huginn` vid blandade djup — och varför klarar sig VÅR `mini-AGI`?**
  * `Huginn` förtränades med **100 % uniformt djup per batch** (alla 4 096 tokens i en träningssekvens körde alltid exakt samma `r`). Därför hade `Huginn`:s attention-huvuden aldrig någonsin under träning sett en Query från varv 12 titta på en Key/Value som stannat på varv 4!
  * **Titta nu på vår `minagi/recur.py` (rad 257–264, 332–335 — `FREEZE AND CARRY`, `halt_freeze: true`):**
    I vår `mini-AGI` är `halt_freeze: true` påslaget **under själva träningen**! Varje tecken som når `1 - cum >= halt_thresh` (`0.90`) fryser sitt tillstånd `h` mitt under tränings-forwarden, och alla efterföljande tecken som fortsätter till djupare varv läser det frysta tecknets `(K, V)`!
  * **Slutsats:** `"You get what you trained for"` — `5b` bevisar empiriskt varför vår `halt_freeze: true` *under träning* är helt nödvändig för att adaptivt per-token-djup ska fungera vid skrivning!

---

## 3. `5c_steering-latent-reasoning`: Styrning av "Resonemang vs. Memorering" med linjära vektorer i tankeloopen

`5c` implementerar metoden från *Linear Reasoning Features* (`arXiv:2503.23084`) på `Huginn-0125`:
1. **Hur de hittar tankevektorn (`compute_candidate_directions.py` & `compute_directions.py`):**
   - De kör frågor ur MMLU-Pro som kräver **flerstegs-resonemang** (`positive_label = reasoning`) respektive **ren faktamemorering** (`negative_label = memorizing`) genom modellen och sparar medelvärdet av de dolda tillstånden `h_t` vid varje rekurrent loop-varv `t` (i `float64` för numerisk precision).
   - Skillnadsvektorn `d_t = mean(h_reason, t) - mean(h_memo, t)` (normaliserad till enhetsvektor `u_t = d_t / ||d_t||`) definierar **resonemangs-riktningen vid tankevarv `t`**.
2. **Hur de styr modellen under inferens (`projection_hook/compute_projection.py`):**
   - Med en forward-hook i loop-varv `t` adderar (eller subtraherar) de projektionen längs `u_t`:
     `h_t ← h_t + α · (h_t · u_t) · u_t`
   - Genom att vrida på en enda skalär `α` kan man tvinga modellen att koppla på djupare logisk slutledning (eller dämpa över-tänkande på enkla faktafrågor) **utan att ändra en enda vikt i modellen**!

---

## 4. 💎 Vad vi tar med oss (Direkt & Indirekt inför Runda 3 / Runda 4)

1. **🔥 DIREKT FYND I VÅR EGEN KOD (`minagi/recur.py:284`): En dold GPU→CPU-synk på *varje* rekurrent tankevarv (`12×` per steg!) som vi kan eliminera!**
   - När jag läste `minagi/recur.py:278–288` för att jämföra vår `halt_freeze` med `5b` hittade jag följande rad inuti `for n in range(n_steps):`-loopen (rad 284):
     ```python
     active = (~halted).squeeze(-1) if freeze and n else None
     if active is not None:
         live = int(active.sum())   # <-- SYNKRON GPU->CPU STREAM-WAIT PÅ VARJE TANKEVARV n = 1..23!
     ```
   - Under träning (`targets is not None`) bryter loopen *aldrig* tidigt vid `live == 0` (eftersom `if targets is None: continue` bara gäller vid inferens!), utan beräknar ändå `hn` och maskar med `torch.where(active.unsqueeze(-1), hn, h)`!
   - Det betyder att under *varje träningssteg* gör `live = int(active.sum())` **~12 helt onödiga synkrona GPU→CPU-avläsningar** mitt i de rekurrenta tankevarven! Om vi under träning (`targets is not None`) hoppar över `int(active.sum())` på CPU och bara kör `torch.where(active.unsqueeze(-1), hn, h)` direkt på GPU (eller bara kollar `int(active.sum())` när `targets is None`), slipper GPU-strömmen stanna och vänta på CPU:n 12 gånger per träningssteg!
2. **DIREKT / RUNDA 3-VERKTYG (från `5c`): Extrahera "Svenska vs. Engelska"- och "Matematik/Resonemang vs. Småprat"-styrvektorer (`u_t`) ur `Woody`:**
   - Med exakt 30 rader kod (enligt `5c/utils/compute_directions.py`) kan vi mata in våra 12 Runda 3 `cl_val`-domäner genom `Woody`, spara medelvektorn per domän och per tankevarv `t = 1..24`, och se:
     * Hur ser **matematik-/resonemangsvektorn `u_math(t)`** ut över varven `1..24`?
     * Och vad händer om vi förstärker `+α · u_math(t)` under inferens när modellen löser mattetal eller kluriga gåtor?
3. **INDIREKT (Kunskap för Runda 4 från `5a` & `5b`):**
   - Behåll alltid `halt_freeze: true` under träning (`5b` bevisar att man aldrig får stänga av per-token-frysning under träning om man vill använda adaptivt djup vid inferens!).
   - Testa **avklingande latent brus (`_maybe_inject_noise` ur `5a`)** vid inferens när vi i framtiden vill låta modellen generera flera olika tankekedjor (*Best-of-N i latent rymd*) på svåra resonemangsfrågor!
