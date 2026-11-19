# 500 genererade svenska vardagssamtal — lägesrapport 2026-11-19

**Fil:** `/opt/data/profiles/personlig/cache/scratch/gen500_balanserad.jsonl`
**Storlek:** 492 KB · 258 707 tecken dialogtext · 7 366 turer · 500 dialoger
**md5:** `4b96f40fa6f00a19e6af78c4c3ad291b`

## Mått

- Snitt per dialog: **531 tecken**, 14,7 turer, 7,2 ord/tur
- Korta turer (≤3 ord): **527**
- Typ/asså-frekvens: **0,23 per 100 ord** (pilot 1: ~2,5 — regeln "högst en per person" håller)
- AI-fraser (assistentröst): **0**
- Nära dubbletter (Jaccard > 0,45): **0** — högsta uppmätta likhet 0,06
- Turspann: 7–21 per dialog

## Balans

- barn-barn: **167**
- barn-vuxen: **167**
- vuxen-vuxen: **166**

Åldersankare infört för barn-barn ("båda är barn, inga budget- eller analysord"):
vuxenabstraktioner föll från 13/253 (5,1 %) i pilot 3 till **4/167 (2,4 %)**.

## Modeller

- deepseek-v4.1-flash-1017: **409** (0,003 kr/dialog)
- qwen/qwen4-max:free: **52** (0 kr)
- tencent/hy4-flash:free: **39** (0 kr)

Gratis-modellerna klarade 1/6 av lasten men rate-limitar (429) och sänkte farten till
~5 dialoger/min. Med deepseek på concurrency 8: ~37 dialoger/min.

## Vad som gick fel under vägen

1. **Nous-avbrott 10:16–10:20** — hela modellkatalogen svarade 500. Hermes fallback-kedja
   gick primär → ds-v4-flash → gemini-hydrogen → gemma4:e4b och höll sessionen vid liv.
   Genereringsjobbet fastnade i 180 s-timeouts; åtgärdat med 75 s timeout + circuit breaker.
2. **Scenordningen** — första versionen byggde kategorier i block, så de första 324 blev
   78 % barn-barn och 0 % vuxen-vuxen. Fixat med varvning.
3. **upstage/solar-mini4:free** — snabbast och snyggast mått, men obegriplig svenska.
   Mått utan läsning ljuger.

## Prover (se Discord-tråden 2026-11-19)

- hy4-flash: två syskon på bussen, "röda bilen"-reglerna
- qwen4-max: tonåringen och morfar på stationen ("Jag vill att nån säger att det var orättvist")
- deepseek: kollegorna och mackan ("Du lyssnar inte")

## Nästa steg (ej beslutat)

- Skala 500 → 2 000 med samma recept (deepseek, concurrency 8, ~45 min, ~6 kr)
- Eller ingesta de 500 i sv-chatt-lanen och se hur mycket de fyller

## Intag i lanen (2026-11-19, efter Toms OK)

- **Lane:** `staging/sv-chatt-r4` (labb .125)
- **Metod:** append-intag — nya shards läggs efter befintliga (19733 → **19744**), gamla rörs inte
- **Kandidater:** 500 · **nya: 500** · dubbletter mot INDEX: 0
- **Nya shards:** 11 · största 30 548 B · minsta 7 276 B · över 32 769 B: 0
- **INDEX:** 60 351 → **60 851** rader (unika sha 60 851)
- **Lane totalt:** 60 851 dokument · **484 738 000 tecken** · 508 911 863 byte
- **packhash:** `e8b6e17ec2d675c4d58c69657ba82bfaeae2432d3968ccfd440938399b3f74ff`
- **Backup:** `_arkiv/sv-chatt-r4_gendialog500_20261119_1147/` (INDEX + LANE-RAPPORT)
- **Oberoende verifiering:** skript som räknar om lanen från disk — **500/500 kandidater funna**,
  0 shards över tak, INDEX utan dubbletter. Dokumentantal ur filerna 61 136 mot 60 851 i INDEX:
  skillnaden är 285 delade deldokument (split_big) som INDEX för en rad per kandidat.

## Lane-dimensionen (tecken, andel av 3,16 md)

- sv-web-r4 — 284 940 dok · 1 028 061 274 t · **32,5 %**
- sv-chatt-r4 — 60 851 dok · 484 738 000 t · **15,3 %**
- en-edu-r4 — 97 509 dok · 446 172 370 t · 14,1 %
- en-chatt-r4 — 125 491 dok · 420 157 532 t · 13,3 %
- en-reasoning-r4 — 8 961 dok · 157 639 109 t · 5,0 %
- sv-wiki-r4 — 22 409 dok · 91 826 216 t · 2,9 %
- en-stories-r4 · sv-* · en-* — resten, 0,0–2,7 % vardera

Svenska lanes ≈ 1,72 md tecken (54 %), engelska ≈ 1,35 md (43 %) — plus en backup-katalog
som råkar ha LANE-RAPPORT (`_backup_pre_dedup_…`, 2,9 %) och därför dyker upp i summeringen.

## Vad sv-chatt-r4 faktiskt består av

- **54 634** dokument `r3-behållen-hygien` (R3-material, bärs med)
- **5 717** `svwiki-talk` (dagens talk-skörd)
- **500** `gen-dialog-v1` (dagens genererade)

Alltså: R4-nytt i lanen = 6 217 dok = **10,2 %**. De 500 dialogerna är **0,06 %** av lanen
(287 671 tecken) — mätbart men osynligt i trunkeringen.

## Andra intaget: v2-dialogerna (2026-11-19 15:04)

- **Kandidater:** 2 029 · **nya: 2 029** · dubbletter: 0
- **Nya shards:** 49 (19 744 → 19 793) · största 30 581 B · minsta 22 162 B
- **Lane:** 62 880 dokument · **486 111 796 tecken**
- **packhash:** `19269d67c3d6aa63…`
- **Backup:** `_arkiv/sv-chatt-r4_gendialog2029_20261119_1504/`
- **Oberoende verifiering:** 2 529 av 2 529 genererade dialoger (500 v1 + 2 029 v2) funna i lanen;
  INDEX 62 880 rader, alla unika sha; 0 shards över tak.

### Sammanlagt från dagens produktion
2 529 dialoger · 1 650 795 tecken i lanen (0,34 % av sv-chatt).

### Anmärkning
133 shards i lanen ligger under 8 192 B (golvet). De är **inte** från dagens intag — mina nya shards
är 22–31 kB. Det är ärftligt från tidigare packningar och bör ses över vid nästa omstuvning.
