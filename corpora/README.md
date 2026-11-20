# Corpus Packing & Leakage Verification (`corpora/`)

> **Part of:** [Husets mini-AGI](../README.md) · **Last updated:** 2026-11-20  
> **Summary:** Stream-level token-ID shard packers and held-out leakage verifiers used to construct leak-free, whole-block-aligned training and validation lanes across Developmental Rounds 2–4.

---

## Contents

- **[`pack_stream_v2.py`](pack_stream_v2.py)** — Single-prefix-sum stream packer (`O(shards · log N)`) for prose, encyclopedic, code, science, and reasoning lanes. Computes exact post-tokenization ID coordinates (`vocab_size = 265`) over the entire `<|endoftext|>`-delimited stream, cuts preferentially at document boundaries yielding a safe final chunk (`0` or `>= chunk // 2` token IDs), and falls back to verified whitespace/punctuation word boundaries — never slicing mid-word or mid-UTF-8 multibyte character.
- **[`pack_chatt_v6.py`](pack_chatt_v6.py)** — Turn-boundary stream packer for multi-turn `<user>` / `<bot>` / `<think>` dialogue lanes. Enforces cuts at `<|endoftext|>` or line-initial `<user>` turn boundaries while preserving exact safe-tail alignment (`99.43%+` shards starting cleanly at `<user>`).
- **[`heldout_leak_check.py`](heldout_leak_check.py)** — Read-only SHA-256 shard leakage verifier checking every validation file in `data/cl_val/<lane>/` against all training shards (size-prefiltered, local `--local <root>` or remote SSH mode).
- **[`synthetic_swedish_dialogue_r4.md`](synthetic_swedish_dialogue_r4.md)** — Methodology, lexical/register gates, and verification report for the `2,529` synthetic Swedish everyday conversations added to `sv-chatt-r4`.

For the mathematical invariants behind prefix-sum packing, ordered per-shard `pack_sha256` hashes, and header-stripped shingle deduplication (`RG-02`), see [`../memory/corpus_and_packing.md`](../memory/corpus_and_packing.md).
