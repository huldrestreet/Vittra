# 📦 Corpus Architecture, Prefix-Sum Shard Packing & Three-Eye Verification (`corpus_and_packing.md`)

> **Code in this repo:**  
> - [`corpora/pack_stream_v2.py`](../corpora/pack_stream_v2.py) — Single-prefix-sum stream packer for encyclopedic, literary, and register lanes.  
> - [`corpora/pack_chatt_v6.py`](../corpora/pack_chatt_v6.py) — Turn-boundary stream packer for multi-turn dialogue lanes (`<user>` / `<bot>` / `<think>`).  
> - [`corpora/heldout_leak_check.py`](../corpora/heldout_leak_check.py) — File-hash and substring held-out leakage verifier.

---

## 1. Why Shard Packing Matters in a Byte-Level Recurrent Model

In `mini-AGI`, `minagi/ingest.py` converts raw UTF-8 text into a stream of token IDs (`vocab_size = 265`: bytes `0..255` plus 9 control markers `<think>`, `</think>`, `<user>`, `</user>`, `<bot>`, `</bot>`, `<g>`, `</g>`, `<|endoftext|>`), where a valid marker collapses multiple UTF-8 bytes into **1 token ID**.

During training (`FileReader.step()`), the reader steps through each shard in chunks of `chunk = 2,048` token IDs up to a context window of `context = 4,096` IDs. During evaluation (`FolderEvaluator`), `WHOLE BLOCKS ONLY` requires every evaluated block to be a full `4,096`-token window.

Naive byte-slicing or per-document sum estimation causes four subtle failure modes that we discovered and eliminated during Round 2 and Round 3 corpus construction:

1. **Byte Length ≠ Token-ID Length (`markörer` drift):**
   - Because each `<|endoftext|>` (13 bytes) or line-initial `<user>` (6 bytes) collapses to `1` token ID in `as_stream()`, summing byte lengths or per-document estimates drifts from the true token-ID stream position.
   - **Solution (`pack_stream_v2.py` & `pack_chatt_v6.py`):** Compute **one exact prefix-sum array (`pos, delta`) over the entire concatenated stream** using `bisect_left` (`gör_id(pos, delta)`), so every candidate cut position is evaluated in exact post-tokenization ID coordinates.
2. **Short Tail Chunks (`< 1,024` IDs in the final chunk of a shard):**
   - If a shard ends just past a `2,048`-ID chunk boundary (e.g., leaving a 68-character tail), the trainer or evaluator scores a tiny fragment with almost no context at equal weight to a full `2,048`-character chunk (which in upstream's own `chat_hermes` inflated check noise from `0.002` to `0.025` nats!).
   - **Solution (Safe-Tail Invariant):** Every cut at token-ID length `d` from the shard start must satisfy:
     ```python
     d <= tak (32,768 IDs)  and  (d % 2048 == 0  or  d % 2048 >= 1024)
     ```
     And if the final shard of a stream has `< 1,024` IDs, it is merged into the preceding shard (if `<= 32,768`) or trimmed at a safe boundary.
3. **Mid-Word and Mid-Turn Cuts (`pack_chatt_v6.py` vs `pack_stream_v2.py`):**
   - Measuring boundary quality per document (between two `<|endoftext|>` markers) instead of **per shard** (what the trainer actually reads) hid the fact that an early version of `05-chatt-en` had `97%` clean document endings but only **`84%` clean shard endings** (cutting conversations in the middle of a sentence!).
   - **Solution:**
     * In **dialogue lanes (`pack_chatt_v6.py`)**, cuts are placed strictly at `<|endoftext|>` boundaries first; when a multi-turn conversation exceeds `32,768` IDs, the packer steps back to the nearest **turn start (`
<user>
`)** that yields a safe tail (`>= 1,024` IDs), and only falls back to a word boundary if no turn start exists.
     * In **prose/wiki lanes (`pack_stream_v2.py`)**, cuts are placed at `<|endoftext|>` boundaries with safe tails first, and otherwise at a verified **word/punctuation boundary** (`[ \t\n.,;:!?)\]"']`) with a safe tail — **never mid-word or mid-UTF8 multibyte character**.
4. **Whole-Block Floor in `cl_val` (`>= 4,096` token IDs per held-out shard):**
   - In `runda3_cl_val/`, `sv-wiki-r3` (`73` shards = `1,093` whole blocks) and `en-wiki-r3` (`32` shards = `480` whole blocks) are packed with `pack_stream_v2.py` so that **0 files in `runda3_cl_val/` fall below `4,096` tokens** (`7,292` whole 4,096-token blocks across all 12 lanes, with at least `26` blocks in the smallest lane).

---

## 2. Why Concatenation `sha256` Cannot Prove a Packing — The Ordered Packing Hash

A critical lesson from our Round 3 build (`2026-10-25`):
- **The Concatenation Fallacy:** Taking `sha256(shard_0 + shard_1 + ... + shard_N)` produces the **exact same hash** regardless of where the shard boundaries sit! A broken packer that slices mid-UTF8 character and leaves 12-byte tail shards has the exact same concatenation `sha256` as a clean packer.
- **Our Invariant (`Packhash`):** Every lane in our staging and production directories is locked by **two independent hashes**:
  1. **`concat_sha256`:** Proves that not a single byte of text was lost or altered during packing.
  2. **`pack_sha256`:** `sha256` over the newline-joined, ordered per-shard `sha256` digests (`shard-00000.txt .. shard-NNNNN.txt`), proving the exact boundary geometry of all `103,605` Round 3 shards.

---

## 3. The Question-Header Embedding Illusion (`RG-02`, 2026-11-05)

When auditing `6,146` synthetic Swedish Q&A documents in Qdrant, vector similarity flagged `39` pairs (`109` files) with **cosine similarity up to `0.9986`** — seemingly near-identical duplicates.

When **Mimir** and **Linnea** inspected the actual file bodies, word-level Jaccard similarity on the answers was only **`0.327`**. Why did the embedding model report `0.9986`?
- Every synthetic file began with the **question header** before the first `## ` markdown heading. When two different writers/models answered the *same prompt question* in completely different ways, the embedding vector was dominated by the opening question!
- Stripping the header up to the first `## ` heading and measuring **5-gram word shingles** on the answer body reduced the number of true clones across all `6,146` files to **exactly `0`** in `1.8` seconds.

---

## 4. Three-Eye Corpus Governance (`Linnea + Saga + Mimir`)

No corpus lane in **Husets mini-AGI** enters training without three independent signatures (`3/3 JA`), verified via the isolated read-only Linux account `granskare`:
1. **🌸 Linnea (Structure & Leakage):** Verifies shard size bounds, token-ID floors, `1:1` directory mapping between `train` and `cl_val` (`lanes.py:feeds()`), and runs both file-level `sha256` and **250-character prefix/window substring checks** between `cl_val` and all training shards (catching a 100% held-out leak in an early draft of `huset-r3` before training!).
2. **📖 Saga (Voice, Swedish Quality & License Hygiene):** Reads sample shards across every lane to verify natural Swedish phrasing, dialogue rhythm, and absence of machine-translation artifacts — catching `34,108` characters of residual Project Gutenberg license framing that automated regexes had missed.
3. **🧠 Mimir (Ingest Dry-Run & Cryptographic Lock):** Dry-runs `minagi/ingest.py` and `FolderEvaluator` over the mounted directories, locks permissions (`chmod -R a-w,a+rX`), and seals `HASHES.md`.
