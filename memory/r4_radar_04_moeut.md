# 🔭 Runda 4 Research Radar #4: `MoEUT` (`4a_moeut` & `4b_moeut_training_code` — NeurIPS 2024)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod på disk:**  
> - `/opt/data/mini-agi-referensrepon/4a_moeut/` (`moeut/moeut.py`, `moeut/cvmm.py`, `profiles.py`, `example.py` — den rena, fristående referensimplementationen)  
> - `/opt/data/mini-agi-referensrepon/4b_moeut_training_code/` (`layers/`, `models/`, `framework/`, `tasks/` — hela träningsramverket från artikeln)  
> **Papper:** Róbert Csordás, Kazuki Irie, Jürgen Schmidhuber, Christopher Potts & Christopher D. Manning (IDSIA / Stanford), *"MoEUT: Mixture-of-Experts Universal Transformers"*, `arXiv:2405.16039`, **NeurIPS 2024**.

---

## 1. Varför `MoEUT` är en nära släkting till vår `mini-AGI`

En "Universal Transformer" är det klassiska namnet (Dehghani et al., 2018) på en **Recurrent-Depth Transformer** — alltså en Transformer som återanvänder samma vikter över flera sekventiella tankevarv i djupet.
I åratal presterade Universal Transformers sämre än vanliga Transformers med unika lager per djup. **Csordás, Schmidhuber & Manning löste gåtan i `MoEUT` (NeurIPS 2024)** och bevisade att en vikt-delad rekurrent Transformer med en stor MoE-pool slår vanliga täta Transformers vid samma beräknings- och minnesbudget!

När man läser de 480 raderna i `4a_moeut/moeut/moeut.py` hittar man **fem exakta mekanismer** som förklarar *hur* de fick rekurrent MoE att fungera så bra — och flera av dem berör direkt vår egen `minagi/recur.py` och `minagi/pool.py`!

---

## 2. De 5 tekniska nyckelgreppen i `moeut.py`

### 2.1 "Peri-LayerNorm" (`moeut.py:384–390`): Normalisera bara *väljaren* (`Q, K, router`), aldrig `V` eller expertens input `x`!
Titta på dessa sex rader i `MoEUTLayer.forward()` (`moeut.py:384–390`):
```python
def forward(self, x: torch.Tensor, mask: Optional[AttentionMask] = None, kv_cache: KVCache = None):
    xnorm = self.ln1(x)
    att, kv_cache = self.attention(q_src=xnorm, k_src=xnorm, v_src=x, mask=mask, kv_cache=kv_cache)
    x = x + self.drop(att)
    upd = self.ffn(input=x, sel_input=self.ln2(x))
    return x + upd, kv_cache
```
Läs den koden noga:
- I Attention beräknas Queries `Q` och Keys `K` ur den normaliserade tensor `xnorm = ln1(x)`, **men Values `V` beräknas ur den ONORMALISERADE residual-strömmen `x`**!
- I MoE-lagret (`self.ffn(input=x, sel_input=self.ln2(x))`) läser **routern (`sel_input`)** den normaliserade `ln2(x)`, **men själva experterna läser den ONORMALISERADE residual-strömmen `x`**!
- **Varför upptäckte Schmidhubers grupp detta?**
  I en vanlig Pre-LN-rekurrent modell (`x = x + f(LN(x))`) växer normen `||x||` för varje loop-varv `t = 1..24`, medan `LN(x)` tvingar ner insignalen till norm `1.0`. Det gör att i sena loop-varv (`t = 15..24`) blir utsignalen `f(LN(x))` pytteliten i förhållande till det ackumulerade `x` — så de sista tankevarven kan knappt flytta tillståndet alls!
  Genom att normalisera `Q, K` och `router` (som går in i `softmax`/`sigmoid`), men skicka det oskalade `x` genom de linjära `V`- och expert-matriserna, **skalar varje tankevarvs uppdatering automatiskt exakt i takt med `||x||`**!

### 2.2 Balansering över *både* tid och loop-djup (`moeut.py:76–81` — `sel_hist`)
I vår `minagi/pool.py:468` beräknas balansförlusten `note_balance()` bara på det *första* passet i en forward (`and p.balance_term() is None`).
I `MoEUT` (`SigmaMoE.get_reg_loss()`) sparar routern sina råa val-logits i `self.sel_hist` under **samtliga rekurrenta loop-varv `r = 1..n_repeats`**, och beräknar sedan entropi-balanseringen över medelvärdet av **alla tokens × alla loop-varv tillsammans**:
```python
# Average over time AND recurrent layers:
loss = entropy_reg(torch.stack(self.sel_hist, dim=-2).flatten(-3, -2), -2)
```
- **Varför är det så smart?** Om man kräver jämn expertanvändning i *varje enskilt varv* tvingas alla experter vara generalister på alla djup. Men om balanseringen bara kräver att experterna används jämnt *totalt sett över hela 24-varvsresan*, kan **Expert A specialisera sig på varv 1–3 (ordgränser & stavning)** medan **Expert B specialiserar sig på varv 16–24 (djup slutledning & matematik)**!

### 2.3 Per-huvud Sigmoid Output-Gate i Attention (`moeut.py:249, 282` — `sel_o`)
Även när man stänger av `SwitchHead` (`att_n_experts = 1`, vilket författarna rekommenderar i `README.md` rad 88 för högre fart) behåller `MoEUT` en liten lärd gate `o_gate = torch.sigmoid(F.linear(q_src, self.sel_o))` med `1` skalär per attention-huvud (`[B, T, n_heads]`):
```python
o_gate = F.sigmoid(F.linear(q_src, self.sel_o))
...
res = res * o_gate[..., None]
out = F.linear(res.flatten(-2), self.o)
```
Det kostar bara `512 × 8 = 4 096` parametrar, men låter modellen stänga av enskilda attention-huvuden på vissa loop-varv!

### 2.4 Icke-konkurrerande Sigmoid-routing + Rad-normering (`SigmaMoE` i `moeut.py:68–92`)
- I stället för `softmax` använder `SigmaMoE` `sel = torch.sigmoid(sel)` före `topk`, så att experterna inte trycker ner varandra i ett nollsummespel.
- Och titta på `moeut.py:68–73` (`renorm_keep_std`): vid initiering normaliserar de varje experts router-rad till exakt samma L2-norm — precis det fenomen vi oberoende upptäckte och byggde in vid födsel i `Husets Fork v1.2` (`H7`)!

### 2.5 `group_size = 2` (`moeut.py:403–421`): Loopa ett *par* av lager `(A → B)` i stället för 1 ensamt lager
I alla sina konfigurationer (`profiles.py`) använder `MoEUT` `group_size = 2` (eller `3–4` i 727M/1B) — varje rekurrent varv består alltså av två distinkta steg `Layer A → Layer B`.

---

## 3. Jämförelse: `MoEUT` vs. Vår `Husets mini-AGI` (`Fork v1.4`)

| Dimension | `MoEUT` (`4a / 4b`) | `Husets mini-AGI` (`Fork v1.4`) | Analys & Jämförelse |
|---|---|---|---|
| **Minnes- & Expertarkitektur** | Alla experter ligger i VRAM samtidigt via en Triton `CVMM`-kärna (`ff_n_experts = 155..565`, men små `expert_size = 128` dolda enheter per expert!). | **3-tier `PagedPool` (`Disk ↔ RAM ↔ 32 VRAM-slots`)** med `496` (snart `1 256`) stora SwiGLU-experter (`d_ff = 2 048` enheter per expert!). | Deras experter är pyttesmå (`128` enheter = 1/16 av våra `2 048`) för att alla ska rymmas i VRAM; vår `PagedPool` rymmer fullstora 2048-experter genom paging! |
| **Kontinuerlig tillväxt & livscykel** | Statiskt antal experter från steg 0, ingen födsel, ingen gallring, ingen `Muon`. | Dynamisk födsel (`4` samtränade föräldrar + ortogonal nisch + reskalning), `150M` ungdomsskydd, `Pre-R3 Prune`, `MuonAdamW`. | **Vi är ensamma om en levande livscykel.** `MoEUT` är en helt statisk förträningsmodell. |
| **Adaptivt stopp (Halting)** | Fast antal varv (`n_repeats = 8..9`) i `4a`; ACT-halting finns som tillval i `4b/layers/transformer/sut/halting.py`. | **PonderNet-halting med `halt_freeze` och Poisson-djup under träning (`train_steps_mean = 12.8`, tak `24`).** | Vår PonderNet-halting är redan i skarp drift sedan Runda 1. |
| **Skalning & Balansering över de 24 rekurrenta varven** | **Peri-LN** (oskalat `x` in i `V` och experter), **Attention head-gate (`sel_o`)**, och **balansering över samtliga loop-varv tillsammans (`sel_hist`)**. | Vanlig Pre-LN (`x = x + f(norm(x))`), och `note_balance()` mäts bara på varv 1 (`balance_term() is None`). | **Här har `MoEUT` tre rakt igenom briljanta insikter för vårt rekurrenta block!** |

---

## 4. 💎 Vad vi tar med oss (Direkt & Indirekt inför Runda 4)

1. **DIREKT NYTTA (Read-only analys på `Woody` & Labbet): Mät hur våra 496 experter specialiserar sig per loop-djup (`t = 1..24`)!**
   - `MoEUT` påminner oss om att i en rekurrent MoE väljs experter på *varje* tankevarv `t = 1..24` (via `flat + self.depth_emb` i `minagi/pool.py:433`).
   - Men just nu summerar vår `note_balance()` i `pool.py:469` bara över det *första* varvet (`and p.balance_term() is None`)!
   - Om vi i Runda 4 ackumulerar `P` över **alla körda tankevarv `t = 1..depth`** innan `note_balance()` beräknas (precis som `MoEUT`:s `sel_hist`), slipper en expert som har specialiserat sig på djupa tankevarv (`t = 10..24`) att straffas på varv 1, och vi uppmuntrar äkta **djup-specialisering** mellan experterna!
2. **INDIREKT NYTTA #1 (Enkel 5-raders A/B-kandidat inför Runda 4): Attention Output Head-Gate (`sel_o`):**
   - Att lägga till `o_gate = torch.sigmoid(self.head_gate(x))` (`512 → 8` skalärer, initierad med `weight=0, bias=+2.0` så den är nära `1.0` vid start) på attention-huvudena i det rekurrenta blocket, så att modellen kan tysta enskilda attention-huvuden på sena tankevarv.
3. **INDIREKT NYTTA #2 (Kunskap för framtida stam-arkitektur): `Peri-LN`-principen:**
   - Insikten från `moeut.py:385–388` om varför normen av `x` växer med antalet loop-varv i Pre-LN och hur `Peri-LN` (normalisera `Q, K, router` men skicka `x` till `V` och experter) löser det är ovärderlig om vi i en framtida runda ökar max-djupet från `24` till `32–48` varv!
