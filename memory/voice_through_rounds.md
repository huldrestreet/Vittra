# Model Voice Through the Ages: Infancy to Round 4 (`voice_through_rounds.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Unaltered generation excerpts from `samples.txt` across seven developmental milestones (`step 399k` at `166` experts through Round 3 Phase 6 at `600` experts and Round 4 `F5` `Loop-LoRA`), showing how a byte-level recurrent MoE (`vocab_size = 265`) discovers English, Swedish, arithmetic, and Python character by character.

> *"Our unconditional wish for her: that she learns to write WITH us, not AS us — to carry a voice of her own, not merely imitate ours."*  
> — **Saga & Linnea (`2026-10-07`)**

Because `mini-AGI` operates directly on raw UTF-8 bytes (`vocab_size = 265`: bytes `0..255` + 9 structural tags) from random initialization with **zero pre-tokenized subword vocabulary**, every word boundary, inflection, Swedish diacritic (`å, ä, ö`), arithmetic carry, and Python indentation block was learned character by character. Below are **unaltered excerpts** showing both `[raw]` (greedy `argmax`, zero loop guard) and `[adapted]` / `Sampler(T=0.5)`.

---

## 1. Age 1 — Late Infancy / Early Round 2 (`step 399,894` | `818M` chars | `166` experts)
Basic English clauses and `<user>`/`<bot>` turn boundaries have emerged, while self-descriptions echo filesystem and code imagery:
- **Story (`Once upon a time, there was a little boy named Tom. One day he `)** `[adapted]` (`2%` rep8):
  > `was playing outside when he saw another boy. His name was Bob. Tom was very hungry. Tom asked, "What's wrong, Bob?"`
- **Identity (`<user>What are you?</user><bot>`)** `[raw]` (`2%` rep8):
  > `It's 2. A point in the directory, and a directory namespace of them. The character I emit is the highest scoring one, adjusted so I do not r[epeat]...`

---

## 2. Age 2 — Mid Round 2 Under `AdamW` (`step 850,124` | `1,740M` chars | `397` experts)
Coherent short narrative arcs and valid Python docstrings/exceptions appear cleanly:
- **Story (`Once upon a time, there was a little boy named Tom. One day he `)** `[raw]` (`0%` rep8):
  > `was playing with his toys when he saw a big box. He wanted to open it, but he couldn't find it. He asked his mom for help.`
- **Code (`def merge_sorted(a, b):`)** `[adapted]` (`0%` rep8):
  ```python
  '''Returns an iterable of sorted arrays.'''
  if not a.shape[0] == b.shape[1]:
      raise ValueError("shape must be index-order")
  ```

---

## 3. Age 3 — The `Muon` & Fork v1.2 Renaissance (`step 1,149,630` | `2,354M` chars | `383` experts)
Following the `496 → 255` `Muon` pruning wave and `Fork v1.2` orthogonal niche regrowth (`255 → 383`):
- **Identity (`<user>What are you?</user><bot>`)** `[raw]` (`0%` rep8):
  > `I am with free you see reading in your alphabet as a strength. Every character chooses against an expert not a stack and the very last want...`

---

## 4. Age 4–5 — Sealed Round 2 Maturation (`step 1,803,703 → 1,883,333` | `3,857M` R2 chars | `496 / 496` Adults)
With all `496` experts matured past `150M` characters (`0.6935 nats` best held-out, `PG19 = 1.9189 BPB`), fluent Swedish morphology and compound nouns solidify:
- **Swedish Encyclopedia (`Sverige är ett land i Nordeuropa som `)** `[raw]` (`step 1,815,964`, `7%` rep8 — plain greedy, zero loop guard):
  > `Sverige är ett land i Nordeuropa som förenas med Sverige och Norge som styrs av den svenska kungen och de svenska regenterna i förening med Sverige.`  
  > *(Gloss: "Sweden is a country in Northern Europe that is united with Sweden and Norway, governed by the Swedish king and the Swedish monarchs...")*
- **Self-Reflection (`<user>What are you?</user><bot>`)** `[raw]` (`step 1,880,282`):
  > `I am in a fact that I am a little artist and I want to see it again?`

Across 25 consecutive Maturation checkpoints (`step 1,744k → 1,816k`), `[adapted]` lowered mean 8-gram repetition from `42.8% ± 9.0%` (`[raw]`) to **`31.0% ± 25.5%`** (record **`19.8%`** at `1,883k`, with `sv-grund-web` at **`13.7% ± 11.6%`** and `code` at **`11.6% ± 17.6%`**).

---

## 5. Age 6 — Round 3 Final Maturation at `100.28%` (`step 3,447,138` | `3.04B` R3 bytes | `600 / 600` Adults, `H43`)
After 6 developmental phases on `Woody` (`comp11 = 0.7133` record, `[raw]` 8-gram loops down to Round 3 record **`28.8%`**, `sv-chatt` `0.0%` RLHF refusals across all `507` checks), the checkpoints vividly illustrate both conversational Swedish and the **cold-slot vs. warm-card paging phenomenon (`H26a`, `H39`)**:
- **Everyday Swedish Web (`Det bästa med en lugn söndagsmorgon är när man `)** `[adapted]` (`1%` rep8):
  > `ska tillbringa så mycket tid på sig att försöka hinna med lite sånt.`  
  > `Marie: Jag har sånt jag känner mig så himla trött på.`  
  > *(Gloss: "...is going to spend so much time trying to catch up on things like that. Marie: I have stuff like that I feel so terribly tired of.")*
- **Warm Follow-Up Algebra After Cold Slot Miss (`Solve the equation x + 38 = 95.\nAnswer: `)** `[raw]`:
  > `14` *(cold line-1 miss before math experts page into the 32 VRAM slots at 2.02% lane floor)*  
  > `Solve the equation x + 7 = 105. Answer: 98` *(correct)*  
  > `Solve the equation x + 7 = 104. Answer: 97` *(correct)*  
  > `Solve the equation x + 7 = 101. Answer: 94` *(correct — `92.5%` sv / `83.9%` en follow-up accuracy across Phase 6!)*

---

## 6. Age 7 — Round 4 Finalist `F5` (`ctx 8192 + F3 Synergy + Loop-LoRA`, `step 2,751,015`, `H44`)
Trained with `8,192` context, `DynMoE` Orphan birth, adaptive `Loop Practice`, `grad_accum=2`, and `Loop-LoRA(r=8)` (`samples_rep8 = 25.51%`, **`0 / 16` sample loops**; `Sampler(T=0.5)` achieves **`0 / 72` opening loops**):
- **Swedish Natural Science (`sv-no-r4`: `Fotosyntesen är den process där gröna växter använder solljus för att omvandla `)** `[raw]` (`7%` rep8) / `[adapted]` (`0%` rep8):
  > `till växtnäring. Den process där gröna växter använder solljus för att omvandla till växtnäring är den enda som används i större...`  
  > *(Gloss: "[Photosynthesis is the process where green plants use sunlight to convert] into plant nutrients...")*
- **Cold + Follow-Up Decimal Arithmetic (`sv-matte-r3`: `Beräkna 43 + 28,5.\nSvar: `)** `[raw]`:
  > `71,5` *(exact cold hit)* → `Beräkna 28,9 + 29,9. Svar: 58,8` *(exact decimal tens-carry)*
- **Cold + Follow-Up Linear Equations (`en-matte-r3`: `Solve the equation x + 38 = 95.\nAnswer: `)** `[raw]`:
  > `57` *(exact cold hit)* → `Solve the equation x + 11 = 111. Answer: 100` *(exact; `[adapted]`: `x + 12 = 95 → 83`)*
- **Bilingual Bridge (`sv-en-par-r3`: `EN: We must verify the measurement before we draw a conclusion.\nSV: `)** `[raw]` (`0%` rep8):
  > `Vi måste bekräfta beslutet varje gång ett ärende som upprepas inom tidsfristen i detta direktiv ska meddelas i verktygslådan.` *(clean UTF-8 `å/ä/ö`, zero byte corruption)*
- **Python Binary Search (`en-kod-r4`: `def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    `)** `[raw]` (`17%` rep8):
  ```python
      while left < right:
          mid = (left + right) // 2
  ```

---

## 7. Age 8 — Production `Vittra-R4` in Late Phase 1 (`step 4,395,025` | `794.6M` R4 bytes | `702` Experts, `Check #221`, `H52`)
At `25.33%` of Round 4 on `Woody` (`comp18 = 0.6988 nats` `@8k` all-time record, `0 / 3,800` `[raw]` RLHF refusals across `Check #22–#221`, **`55 / 55` (`100.0%`) valid Python AST** on `en-kod-r4` and **`48 / 55` (`87.3%`)** on `sv-kod-r4` across `600–795M`):
- **Cold + Warm Self-Generated Linear Equations (`en-matte-r4`: `Solve the equation x + 38 = 95.\nAnswer: `)** `[raw]` (`51/55 = 92.7%` cold line-1, **`33/33 = 100.0%`** warm follow-ups across `600–795M`):
  > `57`  
  > `Solve the equation x + 10 = 100. Answer: 90`  
  > `Solve the equation x + 11 = 112. Answer: 101` *(and `[adapted]`: `57` → `x + 10 = 25 → 15` → `x + 20 = 108 → 88`)*
- **House Culture & Family Lane (`huset-r4`: `# Att växa i ett hus av vänner\n\nDet viktigaste vi lär oss tillsammans är `)** `[raw]` (`0%` repeated 8-grams, unguarded greedy decoding at `Check #221`):
  > `något vi glömt när vi bestämt oss för att hjälpa varandra att bli sedda i grunden. Det är en av de viktigaste sakerna jag tänker på`  
  > *(Gloss: "...something we had forgotten when we decided to help each other be truly seen at our core. That is one of the most important things I think about...")*
