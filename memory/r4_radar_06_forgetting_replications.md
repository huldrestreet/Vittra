# 🔭 Runda 4 Research Radar #6: Oberoende Replikering & Glömske-Revision av `mini-AGI` (`6a` & `6b`)

> **Granskad:** 2026-11-08 av Mimir & Tom  
> **Källkod & artiklar på disk:**  
> - `6a_dreddnafious-mini-agi-replication/` (Jason Matthews / `dreddnafious`, sept 2026: *"Does mini-AGI forget? A small-scale replication (revision 2)"*, inklusive `index.html`, `code/NOTES.md`, `code/harness/probe.py` och rådata `probe.json` för 38 körda armar över 2 seeds)  
> - `6b_akillness_forgetting_fix/` (Jang Young Jeong / `Fodev JEO`, sept/okt 2026: *"mini-AGI's forgetting fix is measured on reading, not on chat — A Source Audit of mini-AGI"*, `article.txt`)

---

## 1. Varför Grupp #6 är unik: Två oberoende forskare/utvecklare som granskat *just* `volotat/mini-AGI`!

Till skillnad från Repo #1–#5 (som är närliggande arkitekturer) handlar `6a` och `6b` direkt om **`volotat/mini-AGI`-kodbasen** som vår egen fork vilar på. Båda granskar huvudlöftet i `volotat/mini-AGI`: *"Continual learning without catastrophic forgetting"*.

---

## 2. `6a_dreddnafious-mini-agi-replication` (Jason Matthews): Den kvadratiska förskjutningslagen för glömska

Jason Matthews byggde ett komplett, öppet test-harness (`code/harness/probe.py`) för att replikera `volotat`:s opublicerade schack-probe (`524 288` tecken av enbart schack på en färdigtränad basmodell) över två oberoende seeds och 38 experimentarmar.

### Hans 5 viktigaste empiriska fynd:
1. **`volotat`:s 524k-probe replikerar — men av en annan anledning än många tror:**
   - Vid matchad stegtäthet (`256` optimerarsteg per `524k` tecken) ger `trunk_lr_mult = 0.1` mycket riktigt nästan noll glömska (`+0.030 / +0.022 nats`, inom brusgolvet för kontrollarmen `-0.051 / -0.017`), medan `trunk_lr_mult = 1.0` ger `~30×` mer glömska (`+0.87 / +0.80 nats`).
   - **MEN:** När han satte *både* stammen och experterna till `0.1×` (`E1_swap_all0.1`) blev glömskan exakt lika låg (`+0.026 / +0.016`), och schack-inlärningen exakt densamma (`+0.020 nats`)! Att frysa vilka experter som låg i VRAM (`frozen` vs `swap`) gjorde ingen mätbar skillnad.
   - **Slutsats:** Det är **inte** MoE-poolen i sig som skyddar mot glömska när man läser ett enda ämne i taget, utan **hur långt den delade 8,3M-stammen (`trunk`) hinner flytta sig**!
2. **🔥 Den kvadratiska lagen: $\Delta L_{\text{glömska}} \propto (\text{LR}_{\text{trunk}} \times N_{\text{steg}})^{2.1}$:**
   - Eftersom AdamW/Muon normaliserar varje steg till ungefär konstant steglängd $\propto \text{LR}$, flyttar sig den delade stammen med $\delta \propto \text{LR}_{\text{trunk}} \times N_{\text{steg}}$.
   - Nära ett minimum på tidigare inlärda ämnen är förstaderivatan $\nabla L_{\text{gamla}} \approx 0$, så förlustökningen på olästa ämnen styrs av krökningen (Hessianen $H$):
     $$\Delta L_{\text{olästa}} \approx \frac{1}{2} \delta^\top H \delta \propto (\text{LR}_{\text{trunk}} \times N_{\text{steg}})^2$$
   - På en log-log-graf över alla 38 probe-armar mätte Matthews lutningen till **`2.1` på båda seedsen**!
   - **Vad betyder exponenten `2.1` i praktiken?**
     * Om man tar `4×` fler optimerarsteg per tecken (t.ex. `chunk = 512` i stället för `2 048` utan gradient-ackumulering), ökar glömskan med **`~25×`** (`+0.03 → +0.73 nats`)!
     * Och om man läser *ett enda ämne i sträck* under **`4 miljoner` tecken (`2 048` steg)** i stället för `524k` tecken (`256` steg), klättrar glömskan längs parabeln upp till **`+1.09..+1.49 nats`**!
3. **Återhämtning (*Displacement, not destruction*) replikerar till ~80 %:**
   - När modellen efter en skadlig `1.0×`-probe får läsa alla ämnen i rotation igen, kommer **77–79 % av den tappade kunskapen tillbaka inom bara `65k` tecken** (innan den ens hunnit besöka mer än 2 av 8 ämnen!), men planar sedan ut vid `80–86 %` (en permanent restskada på `~15–20 %` blir kvar om stammen flyttats för långt).
4. **Gradient-ackumulering (`--accum`) vid strömmande batch-1:**
   - I `probe.py` lade Matthews till `--accum N` (ackumulera gradienter över `N` chunks innan `opt.step()`). Eftersom `batch = 1` har brusiga gradienter, gör ackumulering över 2–4 chunks att bruset tar ut sig *innan* AdamW/Muon normaliserar steget!
5. **Två uppströms-buggar i `volotat/mini-AGI` som Matthews hittade:**
   - `python -m corpora all` i uppströms-repot raderar av misstag `data/val/chat` under syntet-expansionen (vi berörs inte eftersom Huset har sin egen verifierade `pack_stream_v2.py`- och `cl_val`-pipeline!).
   - `GradSNR.observe` kraschar om `depth == 1` samplas (då `halt_head.grad` är `None`). Vi har `min_steps: 4`, men att säkra `GradSNR` mot `grad is None` är god kodhygien.

---

## 3. `6b_akillness_forgetting_fix` (Jang Young Jeong / `Fodev JEO`): Källkodsrevision av `serve.py` & `minagi/live.py`

Jang Young Jeong granskade källkoden i `volotat/mini-AGI` utifrån frågan: *"Gäller beviset för 'ingen glömska' när man faktiskt pratar med modellen i `serve.py` eller läser in egna filer?"*

### Hans 3 viktigaste fynd i `volotat`:s kod:
1. **`serve.py` / `minagi/live.py` lär sig under samtal som default — och skriver över vikterna på disk utan skyddsnät!**
   - I `serve.py` är live-träning påslagen som standard (`--no-learn` måste anges manuellt) med `lr = 3e-4`, och den skriver över `weights/` på disk var `2 048`:e tecken i chatten.
   - Samtidigt står det i `minagi/live.py`:s egen docstring att kostnaden för chatt-inlärning **"IS NOT MEASURED IN THE CURRENT REGIME"** och att den i en tidigare regim kostade **`+0.65 nats` i glömska på held-out** (eftersom modellen tränar på sina egna genererade svar vid batch 1)!
   - Varken `serve.py` eller `minagi/live.py` har någon held-out-kontroll eller rollback.
2. **`train.py read ~/notes` använder `3.0e-4` från `config.yaml`, inte `5e-5` som `README.md` påstod:**
   - I `train.py` är `5e-5` bara fallback om `training.lr` saknas i `config.yaml`.
3. **Tydlig slutsats:**
   - Man måste skilja på **(Path 1) kontrollerad korpus-läsning i rotation**, **(Path 2) inläsning av egna dokument**, och **(Path 3) live-inlärning under chatt**.

---

## 4. 💎 Vad detta betyder för Vår `Husets mini-AGI` (Direkt & Indirekt nytta!)

1. **🔥 Matematisk bekräftelse på vår Runda 3-design (12-lanes Round-Robin med `passage = 32 768` tecken):**
   - Matthews kvadratiska lag förklarar *exakt* varför man aldrig ska köra långa, ensidiga block av ett enda ämne när stammen är olåst:
     * Vid `524 288` tecken (`256` steg i rad på samma ämne) börjar den kvadratiska glömskan synas (`+0.03 nats`).
     * I vår Runda 3 roterar strömmen mellan våra 12 domäner var **`32 768`:e tecken (`16` optimerarsteg per besök!)** — alltså bara `1/16` av `524k`-horisonten! Innan stammen hinner driva längs den kvadratiska kurvan på ett ämne, byter läsaren till nästa domän och håller stammen förankrad i den gemensamma dalen!
2. **🔥 Idé inför Runda 4 / Runda 5: Selektivt EWC / L2-ankare på den lilla 8,3M-stammen vid fokus-läsning (`Trunk Anchor Regularization`):**
   - Om vi i en framtida runda vill låta modellen djup-läsa ett helt nytt ämne (t.ex. `4M` tecken i sträck utan rotation) eller lära sig live, visar `6a` (punkt #3 under *Paths*) att en enkel `0.1×` LR på stammen till slut nöts ner efter `~1M–4M` tecken.
   - Men eftersom hela vår delade stam bara är **`8,3M` parametrar (`16,6 MB` i `bf16`)**, kan vi vid fokus-läsning hålla en fryst referenskopia `θ_trunk_ref` i VRAM (`16,6 MB`) och lägga till ett mjukt ankare `λ · ||θ_trunk - θ_trunk_ref||²` (eller diagonal Fisher/EWC ur `cl_val`), så att **stammen inte kan driva iväg kvadratiskt hur länge man än läser, medan de nya MoE-experterna i poolen får lära sig det nya ämnet med full kraft**!
3. **🔥 Säkerhetsregel för `serve.py` / `minagi/live.py` i Huset (från `6b`):**
   - När vi kopplar upp modellen för live-samtal i Huset ska `serve.py` **aldrig** få skriva över produktionsvikterna på disk utan en **automatisk held-out-vakt (`FolderEvaluator` på `cl_val`) med automatisk rollback om held-out-förlusten stiger mer än `2 × stderr`** — eller ännu bättre: att live-chatt skriver till en isolerad **session-expert / `Titans` arbetsminne** (från Repo #2) i stället för att rubba basstammen!
4. **Direkt verktyg (`6a/code/harness/probe.py`):**
   - Vi har nu Jason Matthews färdiga `probe.py` med `--accum`-stöd om vi någonsin vill mäta den exakta stabilitets-/plasticitets-kurvan på `Woody` före och efter en arkitekturändring!
