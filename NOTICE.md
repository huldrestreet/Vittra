# NOTICE — externa källor

Det här dokumentet redovisar ursprung och licens för material som används i husets mini-AGI-korpus,
och för material som är under utvärdering. Det är avsiktligt att skilja på de två: **ett material som
bara är pilotat ingår inte i korpusen.**

## Ingår i korpusen (Runda 1–3)

Se historiska byggdokument under `corpora/` och respektive `raw/`-katalog på Labbet för fullständig
förteckning. Vid varje källa gäller: källans egen licens, och huset har bearbetat texten (städning,
PII-tvätt, dubblettborttagning, ompackning).

## Under utvärdering — pilotat 2026-11-16, ÄNNU INTE INFOGAT

| Källa | Licens | Grund |
|---|---|---|
| **SAOB-böcker**, Språkbanken Text, Göteborgs universitet | CC BY 4.0 | Erkännande krävs: "Innehåller bearbetat material från SAOB-böcker, Språkbanken Text, Göteborgs universitet (CC BY 4.0)." |
| **SALDO 1.0**, Språkbanken Text | CC BY 4.0 (distributionen 2010 innehåller LGPL/GPL-texter; används endast som internt filter, ej redistribuerat) | Används som ordlistegrind, inte som korpusmaterial |
| **Projekt Runeberg** | Public domain | — |
| **Riksdagen öppna data** (data.riksdagen.se) | Statligt verk, källhänvisning | "Innehåller material från Sveriges riksdag (data.riksdagen.se)." |
| **Litteraturbanken** | CC0 1.0 / Public domain (per verk) | "Innehåller material från Litteraturbanken (litteraturbanken.se)." |
| **Skolverket Syllabus API** | Skolverkets öppna data | "Innehåller läroplanstexter från Skolverket." |
| **Riksarkivet `cleaned_Diachronic_swe`** | Ingen licens angiven — behandlas som **public domain** enligt ägarbeslut 2026-11-16 (källverk före 1920-tal; maskinell OCR av fria verk skapar ingen ny rätt) | Risknotering: tas bort ur korpusen om restriktioner framkommer |
| **svwiki-dump** | CC BY-SA 4.0 | Erkännande + dela-lika krävs vid vidare spridning av bearbetat material |
| **HPLT 3.0** | CC0 1.0 | Parkerad — bedömd som spamdominerad för svenska |

## Regler

- NC/ND-material används aldrig.
- Okänd licens = fråga ägaren; beslut och grund dokumenteras i källans `LICENS.md` **före** packning.
- Attributionsraden skrivs här när materialet faktiskt infogas — inte när det pilotas.
