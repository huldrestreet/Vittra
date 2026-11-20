# NOTICE — External Corpus Sources & Licensing

> **Part of:** [Husets mini-AGI](README.md) · **Last updated:** 2026-11-20  
> **Summary:** Provenance, licensing, and attribution ledger for external text corpora used across Developmental Rounds 1–4, separated strictly from evaluated or rejected candidate sources.

This file records the provenance and license terms of external datasets included in the **Husets mini-AGI** training and validation corpora, as well as candidate sources evaluated during corpus construction. Note that **this public repository contains source code, benchmark harnesses, and research documentation only** — no raw or packed corpus text is redistributed in this repository.

---

## 1. Sources Included in Frozen Corpora (Rounds 1–4)

Every external text source entering a round undergoes house pre-processing: format normalization, personally identifiable information (PII) scrubbing, spam and boilerplate removal, cross-lane MinHash/SHA-256 deduplication, and token-boundary shard packing (`corpora/pack_stream_v2.py` and `corpora/pack_chatt_v6.py`). Each source retains its original license obligations.

| Source | Provider / Origin | License | Attribution & Usage Notes |
|---|---|---|---|
| **Swedish Wikipedia (`svwiki`)** | Wikimedia Foundation | CC BY-SA 4.0 | Used in `sv-wiki` and curated prose slices in `sv-web`, `sv-so`, and `sv-no` after readability/level filtering and deduplication. ShareAlike and attribution apply to any redistribution of derived text. |
| **English Wikipedia & Simple English Wikipedia** | Wikimedia Foundation | CC BY-SA 4.0 | Used in `en-wiki`, `en-edu`, `en-so`, and `en-no`. |
| **Wikimini (`sv.wikimini.org`)** | Wikimini Encyclopedia | CC BY-SA 3.0 | Grade-level Swedish encyclopedic articles curated for `sv-so-r4` and `sv-wiki-r4` after spelling and vocabulary verification (`1,016` vetted articles). |
| **SAOB Books (*SAOB-böcker*)** | Språkbanken Text, University of Gothenburg | CC BY 4.0 | Contains processed material from *SAOB-böcker*, Språkbanken Text, University of Gothenburg (`CC BY 4.0`). |
| **Swedish Parliament Open Data (*Riksdagen*)** | Sveriges riksdag (`data.riksdagen.se`) | Swedish Public Data (attribution) | Contains public legislative and civic material from the Swedish Parliament (`data.riksdagen.se`). |
| **Swedish National Agency for Education (*Skolverket*)** | Skolverket Syllabus API | Open Public Data | Contains open national curriculum and syllabus texts (`Lgr22`) from Skolverket. |
| **Litteraturbanken** | Swedish Literature Bank (`litteraturbanken.se`) | CC0 1.0 / Public Domain | Digitized public-domain Swedish literary works (`litteraturbanken.se`). |
| **Project Runeberg** | Projekt Runeberg (`runeberg.org`) | Public Domain | Digitized Nordic public-domain works. |
| **Swedish National Archives (`cleaned_Diachronic_swe`)** | Riksarkivet | Public Domain (pre-1920 works) | Historical public-domain texts digitized via mechanical OCR (filtered to `<5%` archaic orthography). Owner license review recorded `2026-11-16`; subject to immediate removal should any restriction arise. |
| **Standard Ebooks & Project Gutenberg** | Standard Ebooks / Project Gutenberg | Public Domain / CC0 | Curated English narrative prose in `en-stories` (with license headers/footers stripped so boilerplate is never memorized). |
| **Open Educational, Dialogue & Reasoning Datasets** | Hugging Face Open Releases (`SmolTalk`, `OpenAssistant/oasst2`, `Dolci-Instruct`, `OpenThoughts`, `FineWeb-Edu`) | Apache 2.0 / ODC-BY / CC BY 4.0 | Filtered for permissive open licenses, scrubbed of synthetic assistant refusal boilerplate (`H33`), and verified against held-out sets. |
| **House-Authored & Verified Synthetic Corpora** | Tom & Husets Team | MIT / House-owned | Execution-verified Grade 1–6 mathematics (`Fraction`-exact Python solvers), sandbox-executed Python/Bash lessons, `2,529` multi-party Swedish everyday dialogues (`corpora/synthetic_swedish_dialogue_r4.md`), and consented House essays (`huset`). |

---

## 2. Internal Lexicons & Non-Redistributed Tools

| Resource | License | Role in Pipeline |
|---|---|---|
| **SALDO 1.0** (Språkbanken Text) | CC BY 4.0 (2010 distribution includes LGPL/GPL components) | Used strictly as an internal vocabulary filter during quality gating; zero text from SALDO enters any training or validation shard. |

---

## 3. Evaluated Sources Not Included (Parked or Rejected)

A source that has only been piloted is **not** part of the training corpus.

| Candidate Source | License | Disposition & Measured Reason |
|---|---|---|
| **HPLT 3.0 (Swedish slice)** | CC0 1.0 | **Rejected (`2026-11-16`).** Pilot audit measured `57%` spam, machine-translated SEO boilerplate, and non-`.se` noise. |
| **PRIM Assessment Samples** | Restricted / Mixed | **Rejected (`2026-11-15`).** Excluded on both manual quality audit (`7/10` pass rate) and self-verifying intake gates. |

---

## 4. Standing Corpus Licensing Rules

1. **No Non-Commercial or No-Derivatives Data:** Material carrying `NC` or `ND` clauses is never ingested into any round.
2. **Fail-Closed License Gate:** Any source with an unclear license is held outside staging until explicitly reviewed and documented prior to shard packing.
3. **Truthful Attribution Timing:** Attribution entries move into Section 1 only when a source is physically packed into a frozen round manifest — never while still in pilot evaluation.
