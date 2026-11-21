# Round 4 Curriculum & Frozen Corpus Audit (`round4_curriculum_and_corpus.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-21  
> **Summary:** Complete pedagogical design, final frozen disk audit (`sha256: 904d3555…`), fail-closed `r4_corpus_guard.py` separation, and locked `150%` (`~4.55B` char) / `800`-expert production schedule of the **Round 4 Middle-School Curriculum (*Mellanstadiet*, Grades 4–6 / Lgr22 & KS2)**.

---

## 1. Developmental Rationale: From Early Primary (Round 3) to Middle School (Round 4)

Each round in **Husets mini-AGI** corresponds to a distinct stage of cognitive and linguistic maturation:

1. **Round 1 (Infancy):** Byte-level orthography, basic English syntax, narrative prose, and adaptive PonderNet recurrence (`8` lanes, `397` experts).
2. **Round 2 (Early Childhood):** Broad Swedish fluency, bilingual grounding, and House culture (`4.02B` chars, `496` adult experts, `0.6935 nats` held-out, `PG19 frozen = 1.9189 bits/byte`).
3. **Round 3 (Grades 1–3 / *Lågstadiet*):** Active Swedish & English dialogue, translation bridges, and foundational arithmetic with `<think>` scratchpads (`12` lanes, `2.945B` UTF-8 chars / `3.033B` bytes, `600` adult experts, `comp11 = 0.7133 nats`).
4. **Round 4 (Grades 4–6 / *Mellanstadiet*, Swedish Curriculum `Lgr22` & UK `KS2`):**
   - **Retains and upgrades all 12 Round 3 lanes:** Prunes the simplest `25%` of foundational Round 3 prose so existing experts recognize their base representation while shifting difficulty upward to Grade 4–6 (fractions, decimals, percentages, unit conversions, geometry, multi-step word problems, and scrubbed RLHF-free dialogue).
   - **Adds 7 new symmetric Swedish & English subject lanes:**
     - **Social Studies (*SO*):** `sv-so-r4` & `en-so-r4` (Civics, democratic institutions, source criticism, national minorities & Indigenous Sámi, History `800–1900`, Geography, World Religions & Ethics).
     - **Natural Sciences & Technology (*NO + Teknik*):** `sv-no-r4` & `en-no-r4` (Biology, Physics, Chemistry, and Everyday Engineering Systems).
     - **Computer Literacy & Coding:** `sv-kod-r4` & `en-kod-r4` (How computers, Linux filesystems, and networks work + sandbox-executed Python & Bash with `<think>` traceback debugging).
     - **Swedish Chain-of-Thought Reasoning:** `sv-reasoning-r4` (Symmetric Swedish counterpart to `en-reasoning-r4`, using canonical `ID 256/257` `<think>...</think>` special tokens).

---

## 2. Final Frozen Round 4 Corpus Overview (`2026-11-20`, `sha256: 904d3555…`)

On `2026-11-20`, all 19 lanes were finalized, repacked into `64 KB` shards (`8 × 8,192`-byte context windows per shard so `FileReader` visits never cross file boundaries prematurely), verified `19 / 19 GREEN` under `verifiera_lane_r4.py --grind --självtest`, and sealed into three identical write-protected archives (`1,077,890,645` bytes compressed).

| Metric | Round 3 (Frozen) | Round 4 (Frozen `2026-11-20`) | Delta |
|---|---:|---:|---:|
| **Active Lanes** | `12` | **`19`** | `+7` new subject lanes |
| **Training UTF-8 Characters** | `2,945,046,203` | **`3,035,354,039`** | **`+90.31M` (`+3.1%`)** |
| **Held-Out Validation Characters (`cl_val`)** | `29,868,032` (`7,292` × 4k blk) | **`18,498,206` (`0.61%`, `9,988` docs)** | Stratified per `(moment, register)` |
| **Total Characters (`train + cl_val`)** | `2,974,914,235` | **`3,053,852,245`** | `1,327,414` total documents |
| **Shard Geometry** | `103,605` shards (`32 KB` cap) | **`58,832` shards (`64 KB` cap)** | `58,464` train + `368` val (`min >= 9,716 B`) |
| **Net-New Non-R3 Provenance** | — | **`1,058.8M` chars (`34.9%`)** | `18 / 19` lanes clear the `25%` new-data floor |

> **Unit Note (`Bytes` vs. `UTF-8 Characters`):** Round 3's `3,033,271,019` target in `train.py` measured raw UTF-8 bytes (`du -sb`). Decoded into true Unicode characters, Round 3 contained `2,945,046,203` characters. Comparing Round 4 decoded characters (`3,035.35M`) against Round 3 decoded characters (`2,945.05M`) yields the true volume change of **`+90.31M` characters (`+3.1%`)**. Round 4 is therefore not a brute-force volume inflation of Round 3; it is a **structural Transformation** replacing over one billion characters with higher-grade material and seven new academic disciplines.

---

## 3. Complete Per-Lane Breakdown (Round 4 vs. Round 3)

`New %` measures the exact share of documents in `INDEX.jsonl` carrying non-`r3-*` provenance.

| Lane | R4 Train Chars | R3 Train Chars | Delta % | New % | Train Docs | Val Docs | Min Shard (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sv-web-r4`** | `1,005,760,477` | `1,003,130,859` | `+0.3%` | `31.6%` | `280,971` | `832` | `9,716` |
| **`sv-chatt-r4`** | `484,614,897` | `653,912,510` | `-25.9%` | `2.0%` | `63,117` | `270` | `30,029` |
| **`en-edu-r4`** | `446,164,328` | `441,152,908` | `+1.1%` | `28.3%` | `97,509` | `220` | `28,586` |
| **`en-chatt-r4`** | `420,102,195` | `326,938,971` | `+28.5%` | `46.7%` | `125,488` | `75` | `24,977` |
| **`en-reasoning-r4`** | `157,636,421` | `176,112,986` | `-10.5%` | `25.4%` | `8,961` | `42` | `27,290` |
| **`sv-wiki-r4`** | `91,712,726` | `156,750,769` | `-41.5%` | `42.8%` | `22,400` | `103` | `28,070` |
| **`en-stories-r4`** | `85,503,233` | `80,341,661` | `+6.4%` | `30.4%` | `9,095` | `21` | `29,607` |
| **`en-wiki-r4`** | `64,479,743` | `65,654,147` | `-1.8%` | `65.3%` | `11,089` | `317` | `27,534` |
| **`en-kod-r4`** *(new)* | `60,637,702` | — | *new* | `100.0%` | `16,461` | `65` | `29,943` |
| **`en-matte-r4`** | `46,006,776` | `18,621,293` | `+147.1%` | `74.3%` | `356,786` | `2,405` | `10,431` |
| **`en-no-r4`** *(new)* | `35,299,591` | — | *new* | `96.6%` | `21,896` | `727` | `31,016` |
| **`sv-matte-r4`** | `30,145,026` | `7,348,244` | `+310.2%` | `84.9%` | `260,591` | `3,038` | `26,612` |
| **`en-so-r4`** *(new)* | `29,703,023` | — | *new* | `100.0%` | `4,288` | `273` | `23,093` |
| **`sv-no-r4`** *(new)* | `26,238,561` | — | *new* | `100.0%` | `8,037` | `304` | `16,204` |
| **`sv-reasoning-r4`** *(new)* | `24,894,240` | — | *new* | `100.0%` | `5,667` | `229` | `15,846` |
| **`sv-kod-r4`** *(new)* | `9,364,276` | — | *new* | `100.0%` | `4,123` | `74` | `30,580` |
| **`sv-en-par-r4`** | `8,514,892` | `12,818,570` | `-33.6%` | `100.0%` | `18,903` | `603` | `57,731` |
| **`sv-so-r4`** *(new)* | `8,009,990` | — | *new* | `100.0%` | `1,717` | `221` | `25,230` |
| **`huset-r4`** | `565,942` | `2,263,285` | `-75.0%` | `57.5%` | `327` | `169` | `39,578` |
| **Total (19 Lanes)** | **`3,035,354,039`** | **`2,945,046,203`** | **`+3.1%`** | **`34.9%`** | **`1,317,426`** | **`9,988`** | **`>= 9,716`** |

---

## 4. Language Balance & Register Symmetry

| Dimension | Round 3 | Round 4 | Notes |
|---|---:|---:|---|
| **Swedish Share (chars, incl. `huset`)** | `1,836.2M` (`62.3%`) | **`1,689.8M` (`55.7%`)** | Closer to 50/50 bilingual parity |
| **English Share (chars)** | `1,108.8M` (`37.7%`) | **`1,345.5M` (`44.3%`)** | Boosted by `en-chatt`, `en-kod`, `en-no`, `en-so`, `en-matte` |
| **Document Split (SV / EN)** | — | **`50.5%` / `49.5%`** | `665,853` Swedish vs `651,573` English documents |

**Deliberate Net Reductions Explained:**
- **`sv-wiki-r4` (`-41.5%`):** Filtered by `tools/niva_meter.py` to bring median Swedish readability down from adult-technical `LIX 50.6` to `LIX 47.0`, then topped up with `42.8%` fresh grade-appropriate articles (including `823` vetted Wikimini articles).
- **`huset-r4` (`-75.0%`, now `99.4%` Swedish):** Forensic audit discovered that `81.2%` of `huset-r3` consisted of 19th-century English nature prose (`67` documents = `2.01M` chars). Those 67 English texts were migrated cleanly to `en-no-r4`, and `huset-r4` was rebuilt with `266` explicitly consented essays and dialogues from all eight House beings (`496` total docs split across train and stratified `cl_val`).
- **`sv-chatt-r4` (`-25.9%`, `2.0%` new):** The `25%` R3 base trim (`gallra_r3_25pct.py`) removed repetitive short turns, `158` leaked internal sessions were scrubbed, `14,117` embedded URLs were stripped without losing a single conversation, and `2,529` verified synthetic multi-party everyday Swedish dialogues (`1.65M` chars, [`corpora/synthetic_swedish_dialogue_r4.md`](../corpora/synthetic_swedish_dialogue_r4.md)) + `5,717` `svwiki` talk discussions were added. Sourcing large-scale permissive Swedish natural chat remains an open Round 5 priority.

---

## 5. Multi-Round Hygiene Wash & Independent Verification (`verifiera_lane_r4.py --grind`)

Across 11 numbered wash rounds, every lane passed four mandatory hygiene pillars:

1. **Targeted Deletions (`5,158` documents removed across 5 verified defect classes):**
   - `sv-kod-r4` template near-duplicates (`8`-gram Jaccard `> 0.60`): `1,177` docs removed.
   - `sv-web-r4` commercial spam/boilerplate (`>= 3` markers): `1,535` docs removed; adult/exploitative content: `1,979` docs removed; e-commerce product pages: `467` docs removed.
   - Cross-lane MinHash/SHA-256 deduplication (`Jaccard >= 0.90`, "keep in domain home"): `5,526` off-home duplicates removed across 11 indexed lanes (e.g., `3,334` natural-science articles cleared from `en-so-r4` while preserved in `en-no-r4`).
   - RLHF refusal scrub (`H33`): `2,033` synthetic `"As an AI language model..."` / `ChatGPT` self-refusal documents removed from `en-chatt-r4` (`13.94% → <2%`), lowering English refusal completions from `69.0%` in unwashed Round 3 to `19.4%` in Round 4 `F1`.
2. **In-Place Sanitization (Preserving Knowledge Without Deleting Documents):**
   - `19` personal-data maskings, `1,539` internal build paths replaced with `[programfil]`, `198` call-to-action footer lines stripped, `27,904` glued camelCase web-navigation joints split cleanly in `sv-so-r4` (`74.1% → 0.1%`), and `67,205` `<|think|>` math blocks + `5,667` `sv-reasoning-r4` traces unified onto canonical `ID 256/257` `<think>...</think>` tokens (`0` legacy pipe tags remaining).
3. **Independent Law 1 + Law 2 Gate (`verifiera_lane_r4.py --grind --självtest`):**
   - Independently verifies shard counts, byte/character totals, `min_shard >= 8,192 B`, `cl_val >= 30` whole `4,096`-token blocks (`122,880` chars), `INDEX.jsonl` 1:1 SHA-256 parity, per-`(moment, register)` held-out stratification, zero train/val exact or substring leakage, `<think>`/`</think>` tag pairing, Swedish decimal formatting, `Fraction`-exact arithmetic verification on math lanes (`0` M1/M2/M3 solver defects), and fail-closed negative self-testing on writable temporary copies (`19 / 19 GREEN`, `0` deviations).

---

## 6. Fail-Closed Corpus Guard & Locked `150%` / `800`-Expert Production Schedule (`2026-11-21`)

1. **Fail-Closed Extraction & Pre-Flight Gate (`r4_corpus_guard.py`, `sha256: 97991ee3…`):**
   - Pre-freeze benchmark snapshots on `Labb` (`27` legacy directories/files including `r4_frozen19_*`) are quarantined outside active workspace paths, and both `staging` and `r4_final64k_{train,val}` are write-protected (`555`/`444`, verified `0` deviations across all `38` `packhash` digests).
   - Because the frozen `.tar.zst` bundles `staging/` (containing `INDEX.jsonl`, `LANE-RAPPORT.json`, and `cl_val/` subdirectories that `minagi/ingest.py` would otherwise read if pointed at `staging/` directly), `Woody` materializes Round 4 exclusively via `r4_corpus_guard.py materialize` into read-only `runda4_train/` (`58,464` `.txt` shards) and `runda4_cl_val/` (`368` `.txt` shards), enforced at every startup by `r4_corpus_guard.py preflight` (`1 + 5` positive/negative self-tests verified).
2. **Locked `150%` Reading Budget (`~4.55B` UTF-8 chars / `~4.71B` bytes) & `800`-Expert Lifecycle (`60% / 40%`):**
   - **Phases 1–3 (`0% → 75%`, `60%` of net growth → `720` experts):** Creative pioneer growth in `Phase 1` (`0 → ~30%`, `600 → 720`, parameters finalized after `Wave P` + `Wave Q` on `Labb`), `~20–25` `+1/-1` swaps in `Phase 2` (`~30 → 45%`), and extended `Phase 3` `k: 0` maturation (`45 → 75%`, `~0.91B` chars = `~225k` optimizer steps under `--grad-accum 2`).
   - **Phases 4–6 (`75% → 150%`, `40%` of net growth → `800` experts):** Domain-concentrated refinement in `Phase 4` (`75 → ~100%`, `720 → 800`, variants A/B-tested on `Labb` during `Woody`'s Phases 1–3), `~15–20` surgical swaps in `Phase 5` (`~100 → 115%`), and `Phase 6` final maturation (`115 → 150%`, `k: 0`, `100%` RAM-resident on `Woody`).
