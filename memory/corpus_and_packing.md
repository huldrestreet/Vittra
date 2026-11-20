# Corpus Architecture, Prefix-Sum Shard Packing & Three-Eye Verification (`corpus_and_packing.md`)

> **Part of:** [Husets mini-AGI](../README.md) · **Section:** Research Memory (`memory/`) · **Last updated:** 2026-11-20  
> **Summary:** Token-ID stream packing invariants (`32 KB` in Round 3 → `64 KB` in Round 4), boundary-sensitive `pack_sha256` verification, header-stripped shingle deduplication (`RG-02`), fail-closed intake gating (`intagsgrind.py`), and Three-Eye corpus governance.

---

## 1. Why Stream Packing Matters in a Byte-Level Recurrent Model

In `mini-AGI`, `minagi/ingest.py` maps UTF-8 bytes into a `265`-symbol token stream (`0..255` raw bytes plus 9 special control markers: `<think>`, `</think>`, `<user>`, `</user>`, `<bot>`, `</bot>`, `<g>`, `</g>`, `<|endoftext|>`), where each valid marker collapses its multi-byte string into **1 token ID**.

During training (`FileReader.step()`), the reader steps through each shard in `2,048`-ID chunks up to an active context window (`4,096` IDs in Rounds 1–3; `8,192` IDs in Round 4), and **never crosses file boundaries** (`--passage-joint 0`, `R-F0`). During evaluation (`FolderEvaluator`), `WHOLE BLOCKS ONLY` requires full context blocks.

Naive byte-slicing or per-document length summation introduces five failure modes that we systematically eliminated across Rounds 2–4:

1. **Byte Length ≠ Token-ID Length (Marker Drift):**
   - Because `<|endoftext|>` (13 bytes) or line-initial `<user>` (6 bytes) collapses to `1` token ID, summing byte counts drifts from true post-tokenization coordinates.
   - **Solution ([`corpora/pack_stream_v2.py`](../corpora/pack_stream_v2.py) & [`corpora/pack_chatt_v6.py`](../corpora/pack_chatt_v6.py)):** Compute **one exact prefix-sum array `(pos, delta)` over all valid markers in the entire stream** (`O(shards · log N)` via `bisect_left`), evaluating every candidate cut in exact token-ID coordinates.
2. **Short Tail Chunks (`< 1,024` IDs in the final chunk of a shard):**
   - Leaving a tiny trailing fragment past a `2,048`-ID boundary causes the trainer or evaluator to weight a context-starved tail equally with full chunks (inflating check noise from `0.002` to `0.025` nats).
   - **Solution (Safe-Tail Invariant):** Every cut at token-ID offset `d` from shard start must satisfy:
     ```python
     d <= ceiling  and  (d % 2048 == 0  or  d % 2048 >= 1024)
     ```
     Additionally, `tools/intagsgrind.py` enforces a hard file-size floor **`MIN_SHARD = 8,192` bytes** (`min = 9,716 B` across all `58,832` frozen Round 4 shards), merging any sub-floor tail shard backward or forward.
3. **Mid-Word and Mid-Turn Cuts:**
   - **Dialogue lanes (`pack_chatt_v6.py`):** Cut strictly at `<|endoftext|>` boundaries first; when a long conversation exceeds the shard ceiling, step back to the nearest line-initial `<user>` turn boundary yielding a safe tail (`99.43%+` shards start cleanly at `<user>`).
   - **Prose, science, wiki, and code lanes (`pack_stream_v2.py`):** Cut at `<|endoftext|>` boundaries with safe tails first, falling back only to verified whitespace/punctuation word boundaries — never mid-word or mid-UTF-8 multibyte character (`å, ä, ö`).
4. **Repacking `32 KB → 64 KB` for `8,192` Context & Passage-Offset Randomization (`H40`, `Wave P`):**
   - Because Round 4 expands `context` from `4,096` to `8,192` bytes, Round 4 shards were repacked from `32 KB` (`103,605` shards in R3) to **`64 KB` (`58,832` shards in R4 = ~8 full `8,192` windows per shard)**.
   - Furthermore, source inspection of `train.py:492` revealed that `FileReader` only randomizes its starting byte offset `r.pos` when `len(shard) > passage + 1`. Setting `--passage 24576` (`3 × 8,192`) on `55–60 KB` shards guarantees `99.4–100%` randomized entry offsets rather than locking visits to byte `0`.
5. **Whole-Block Stratified Validation Floor (`cl_val`):**
   - Every lane's `cl_val` directory is stratified across `(moment, register)` curriculum groups, contains `>= 30` whole `4,096`-token blocks (`>= 122,880` chars), and is materialized into a separate physical directory tree (`0` nested `cl_val/` subdirectories inside training folders; `H36` Bug 7).

---

## 2. Why Concatenation `sha256` Is Insufficient — Dual-Hash Locking

Taking `sha256(shard_0 + shard_1 + ... + shard_N)` yields the **exact same digest** regardless of where shard boundaries sit: a broken packer that slices mid-UTF-8 character and leaves 12-byte tail fragments has the identical concatenation hash as a clean packer.

Every frozen lane is therefore sealed by **two orthogonal hashes**:
1. **`concat_sha256`:** Proves zero bytes of text were lost or altered during packing.
2. **`pack_sha256`:** SHA-256 over the newline-joined, ordered per-shard digests (`shard-00000.txt .. shard-NNNNN.txt`), locking exact boundary geometry across all `103,605` Round 3 shards and `58,832` Round 4 shards.

*(Corollary proved during the Round 4 final audit: repacking `32 KB` shards into `64 KB` shards shifts multi-part document boundaries so only `0.6%` of `sv-wiki` shards remain byte-identical; provenance across repacked rounds must therefore be tracked via pre-pack document `INDEX.jsonl` digests rather than shard-level hashes.)*

---

## 3. The Question-Header Embedding Illusion (`RG-02`, 2026-11-05)

When auditing `6,146` synthetic Swedish Q&A documents in vector storage, dense embeddings flagged `39` pairs (`109` files) at **cosine similarity up to `0.9986`** — seemingly verbatim clones.

Direct inspection of the document bodies by **Mimir** and **Linnea** showed word-level Jaccard similarity on the answers was only **`0.327`**. Because every file opened with the shared prompt question before the first `## ` heading, dense embeddings measured the **shared question header** rather than the distinct answers. Stripping headers up to the first `## ` heading and computing **5-gram word shingles** on the body text reduced true clones across all `6,146` documents to **`0`** in `1.8` seconds.

---

## 4. Three-Eye Governance & Fail-Closed Negative Self-Testing

No corpus lane enters production training without three independent sign-offs (`Linnea + Saga + Mimir`) and an automated negative proof:
1. **Linnea (Structure, Curriculum & Leakage):** Verifies `INDEX.jsonl` parity, curriculum coverage matrices (`Lgr22` & `KS2`), and both exact SHA-256 and **250-character sliding-window substring leakage** between `cl_val` and all training shards.
2. **Saga (Literary Voice & Register Hygiene):** Audits sampled shards across every lane for natural Swedish idiom, grade-appropriate tone, and zero residual license boilerplate or machine-translation artifacts.
3. **Mimir (Ingest Dry-Run, Negative Self-Test & Cryptographic Freeze):** Runs `verifiera_lane_r4.py --grind --självtest`, which copies a frozen (`chmod a-w`) lane to a temporary directory, recursively enables write permissions on the temp copy only, injects synthetic train/val leakage and arithmetic errors, proves the verifier **fails closed (RED)** on both traps, and seals the manifest (`R4-FRYSMANIFEST.json`).
