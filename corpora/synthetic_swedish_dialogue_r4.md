# Synthetic Swedish Everyday Dialogue for Round 4 (`synthetic_swedish_dialogue_r4.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Corpus Tooling (`corpora/`) · **Last updated:** 2026-11-20  
> **Summary:** Methodology, quality gates, failure modes caught, and disk verification for the `2,529` multi-party Swedish everyday conversations (`1,650,795` characters) generated and ingested into `sv-chatt-r4`.

---

## 1. Motivation & Design Constraints

Natural, permissively licensed multi-turn Swedish everyday conversation is the scarcest register in open Nordic NLP: web crawls are dominated by monologues or forum boilerplate, while translated English instruction datasets carry unmistakable `"As an AI..."` assistant phrasing (`H33`).

To enrich `sv-chatt-r4` with genuine colloquial turn-taking without assistant clichés or privacy risks, we built a strictly gated synthetic generation pipeline producing **`2,529` everyday conversations (`500` in Batch v1 + `2,029` in Batch v2 = `1,650,795` UTF-8 characters)** across four communication channels and three social pairings:

- ** Age & Role Pairings (Balanced `1 : 1 : 1`):**
  - *Child–Child (`barn–barn`)* — Explicitly anchored so neither speaker uses adult bureaucratic, budget, or analytical vocabulary (reducing adult register bleed from `5.1%` in Pilot 3 to **`2.4%`**).
  - *Child–Adult (`barn–vuxen`)* — Everyday family, school, hobby, and homework interactions.
  - *Adult–Adult (`vuxen–vuxen`)* — Colleagues, neighbors, friends, and household problem-solving (including `209` three-party dialogues).

---

## 2. Quantitative Quality Metrics (Verified on Batch v1 `n = 500` & Batch v2 `n = 2,029`)

Every candidate dialogue had to pass automated structural, lexical, and near-duplicate gates plus human/literary spot-reading before staging:

- **Length & Pacing:** Mean `531–650` characters, `14.7` turns per dialogue (range `7–21` turns), `7.2` words/turn, including natural short backchannels (`<= 3` words).
- **Colloquial Filler Cap (`typ` / `asså`):** **`0.12–0.23` per 100 words** (down from `~2.5` per 100 words in Pilot 1 after enforcing a strict *"at most once per speaker"* rule).
- **Synthetic Assistant Phrases:** **`0`** (`0.00%` `"As an AI"`, `"Here is a list"`, or customer-support openings).
- **Near-Duplicate Ceiling (`8`-gram / word Jaccard `> 0.45`):** **`0` pairs** across all `2,529` dialogues (maximum pairwise similarity `0.06` in Batch v1) and **`0` SHA-256 collisions** against existing `sv-chatt-r4` `INDEX.jsonl`.

---

## 3. Three Pipeline Traps Caught & Resolved During Generation

1. **Metric-Without-Reading Illusion (`solar-mini4:free`):** One fast candidate generator achieved the cleanest surface metrics and highest throughput, yet manual reading immediately revealed broken, unidiomatic Swedish syntax. It was disqualified on sight — reinforcing our house rule that *metrics complement reading, never replace it*.
2. **Block-Order Category Bias:** An early runner iterated scenes sequentially by pairing category, causing the first `324` outputs to skew `78%` child–child. Fixed via strict round-robin interleaving across pairings and channels.
3. **Upstream API Outage Resilience:** A brief 4-minute upstream HTTP 500 window stalled 180s workers; adding a 75s per-call timeout with circuit-breaker backoff kept concurrency-8 generation running cleanly at `~37` dialogues/minute.

---

## 4. Append-Only Ingestion & Independent Verification in `sv-chatt-r4`

Both batches (`500` v1 + `2,029` v2 = `2,529` dialogues) were ingested into `sv-chatt-r4` via fail-closed intake (`tools/intagsgrind.py`), followed by the Round 4 `64 KB` stream repack and `verifiera_lane_r4.py --grind`:

- ** provenance composition of frozen `sv-chatt-r4` (`63,117` train docs, `484,614,897` chars):**
  - Curated & URL-scrubbed Round 3 dialogue foundation (`r3-behållen-hygien`): `54,634` docs
  - Swedish Wikipedia editorial & article talk-page discussions (`svwiki-talk`): `5,717` docs
  - Verified multi-party everyday dialogues (`gen-dialog-v1` + `v2`): **`2,529` docs (`2,529 / 2,529` verified on disk, `0` train/val leaks)**
