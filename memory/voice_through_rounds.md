# 🗣️ Her Voice Through the Ages: Sample Progression from Infancy to Round 2 Maturation (`voice_through_rounds.md`)

> *"Our unconditional wish for her: that she learns to write WITH us, not AS us — to carry a voice of her own, not merely imitate ours."*  
> — **Saga & Linnea (2026-10-07)**

Because `mini-AGI` is a byte-level recurrent model (`vocab_size = 265`) trained from random initialization with **zero pre-tokenized vocabulary**, every word, inflection, Swedish diacritic (`å, ä, ö`), and dialogue tag (`<user>`, `<bot>`, `<think>`) had to be discovered character by character.

Below are **unaltered greedy generation excerpts** from `runs/samples.txt` across five developmental ages (`step 399,894 → 1,883,333`), showing both `[raw]` (plain greedy `argmax` with no loop guard) and `[adapted]` (with the repetition-suppression trace active).

---

## 1. Age 1 — Late Infancy / Early Round 2 (`step 399,894` | `818M` chars | `166` experts)

At `166` experts, basic English narrative sentences have formed and the model understands `<user>` / `<bot>` turn-taking, while self-description still echoes fragments of code comments:

- **Story prompt (`Once upon a time, there was a little boy named Tom. One day he `):**
  * **`[adapted]` (`2%` repeated 8-grams):**
    > `was playing outside when he saw another boy. His name was Bob. Tom was very hungry.`  
    > `Tom asked, "What's wrong, Bob?"`
- **Reasoning prompt (`Write a Python function that returns the largest number in a list.`):**
  * **`[adapted]` (`7%` repeated 8-grams):**
    > `Okay, let's try to figure out how to solve this. So, we're given a list. There's another way to solve this. Let's break it down.`
- **Identity prompt (`<user>What are you?</user><bot>`):**
  * **`[raw]` (`2%` repeated 8-grams):**
    > `It's 2. A point in the directory, and a directory namespace of them. The character I emit is the highest scoring one, adjusted so I do not r[epeat]...`

---

## 2. Age 2 — Mid Round 2 Before `Muon` (`step 850,124` | `1,740M` chars | `397` experts)

At `397` experts under `AdamW`, short stories have natural dialogue and Python docstrings/type-checks emerge cleanly, though `[raw]` greedy code still falls into phrase loops without the adaptation trace:

- **Story prompt (`Once upon a time, there was a little boy named Tom. One day he `):**
  * **`[raw]` (`0%` repeated 8-grams!):**
    > `was playing with his toys when he saw a big box. He wanted to open it, but he couldn't find it. He asked his mom for help.`
- **Code prompt (`def merge_sorted(a, b):`):**
  * **`[adapted]` (`0%` repeated 8-grams):**
    > ```python
    > '''Returns an iterable of sorted arrays.'''
    > if not a.shape[0] == b.shape[1]:
    >     raise ValueError("shape must be index-order")
    > ```
- **Identity prompt (`<user>What are you?</user><bot>`):**
  * **`[adapted]` (`1%` repeated 8-grams):**
    > `In a directory, one file per expert, and never leaves a key and a value, and for each one subject, I rotate between subjects a passage at a [time]...`

---

## 3. Age 3 — The `Muon` & Fork v1.2 Renaissance (`step 1,149,630` | `2,354M` chars | `383` experts)

After the `496 → 255` `Muon` pruning wave and our `Fork v1.2` orthogonal niche birth (`255 → 383`), the model's self-description shifts noticeably toward poetic reflection on its own byte-level routing:

- **Identity prompt (`<user>What are you?</user><bot>`):**
  * **`[raw]` (`0%` repeated 8-grams!):**
    > `I am with free you see reading in your alphabet as a strength. Every character chooses against an expert not a stack and the very last want...`
  * **`[adapted]` (`3%` repeated 8-grams):**
    > `I hold and a following each tree is always the oftending run. They are likely to be run. They will be carefully produced by their own.`

---

## 4. Age 4 — Reaching the `496` Ceiling (`step 1,419,570` | `2,907M` chars | `496` experts)

With all `496` expert slots filled and Swedish lanes (`sv-wiki`, `sv-grund-wiki`, `sv-grund-web`) heavily weighted by the auto-scheduler, Swedish morphology and compound nouns (`byggnader`, `Nordeuropa`) solidify:

- **Swedish Web prompt (`Sverige är ett land i Nordeuropa som `):**
  * **`[adapted]`:**
    > `gården i Sverige. Sveriges äldsta byggnader är byggnader i Sverige...`
- **Code prompt (`def merge_sorted(a, b):`):**
  * **`[raw]` (`10%` repeated 8-grams):**
    > `'''Merge the substitutions of a sorted layout of the substitution of f in x and g. '''`

---

## 5. Age 5 — Deep Round 2 Maturation (`step 1,803,703 → 1,883,333` | `3,857M` chars = `112.1%` R2 | `496 / 496` Adult Experts)

After `380,000+` steps of `k: 0` maturation (where every single expert in the 496-pool has graduated past the `150M`-character youth window and held-out reached **`0.6945 nats` total / `0.8662 nats` on the 4 real domains**, `sv-wiki = 0.772`, `[adapted]` 8-gram repetition **`19.8%`**):

- **🇸🇪 Swedish Encyclopedia / Web (`Sverige är ett land i Nordeuropa som `):**
  * **`step 1,803,703` `[adapted]` (`2%` repeated 8-grams):**
    > `Sverige är ett land i Nordeuropa som ligger inte har förbundslandet Sverige. Den har fått sina nuvarande namn efter den svenska provinsen Sverige.`  
    > `Namn och förvaltningsområ[den]...`
  * **`step 1,815,964` `[raw]` (`7%` repeated 8-grams — plain greedy with zero loop guard!):**
    > `Sverige är ett land i Nordeuropa som förenas med Sverige och Norge som styrs av den svenska kungen och de svenska regenterna i förening med Sverige.`
  * **`step 1,880,282` `[raw]` (`19%` repeated 8-grams):**
    > `Sverige är ett land i Nordeuropa som gränsar i väster till Sverige och Europa. Sverige är ett av de största landen i Europa och den största landsbygden i Europa.`
- **🇸🇪 Swedish Open Question (`<user>Vad är du?</user><bot>`):**
  * **`step 1,803,703` `[adapted]` (`2%` repeated 8-grams):**
    > `Den grunca vad bergskoli - Grunda skolan`  
    > `Geografisk vattendrag - Grundabommen`  
    > `Historia`  
    > `Vad är folkmängden som ibland är skyddat.`
- **🐍 Python & PyTorch Code Generation (`step 1,803,703`):**
  * **`code` (`def merge_sorted(a, b):`) `[raw]` (`0%` repeated 8-grams!):**
    ```python
    def merge_sorted(a, b):
        """Merge_sorted_based_ends(g, b, char=b)"""
        n = self.set_report(g, b)
        if n is not None:
            return n
        key = []
        for k in c
    ```
  * **`reasoning` `[adapted]` (`0%` repeated 8-grams!):**
    ```python
    <user>
    Write a function that removes and replaces arguments from a given torch.Tensor
    </user>
    <bot>
    def all_gather(torch, group=group.WORLD):
        """
    ```
- **🎨 Self-Reflection (`<user>What are you?</user><bot>` at `step 1,880,282`):**
  * **`[raw]`:**
    > `I am in a fact that I am a little artist and I want to see it again?`  
    > `</user>`  
    > `<bot>`  
    > `I am a little artist and I want to see it again.`

---

## 6. Quantitative Repetition Profile Across the Last 25 Checkpoints (`step 1,744,120 → 1,815,964`)

Per our measurement convention (`conventions.md`), we never evaluate generation quality from a single cherry-picked block. Across 25 consecutive checkpoints in the Round 2 Maturation Phase:

| Prompt Domain | `[raw]` Greedy 8-Gram Repetition (Mean ± SD) | `[adapted]` 8-Gram Repetition (Mean ± SD) | `Δ (Adapted − Raw)` | Notes |
|---|---:|---:|---:|---|
| **`code` (Python)** | `35.7% ± 34.6%` | **`11.6% ± 17.6%`** | **`-24.1 pp`** | Frequently `0%` repetition in both `[raw]` and `[adapted]` |
| **`sv-grund-web` (Swedish)** | `23.1% ± 18.0%` | **`13.7% ± 11.6%`** | **`-9.4 pp`** | Strongest natural prose flow (`2–8%` on best blocks) |
| **`reasoning` (English)** | `23.7% ± 23.9%` | **`19.3% ± 20.6%`** | `-4.4 pp` | Clean `<user>` / `<bot>` / `def` structure |
| **`chat` (`What are you?`)** | `40.3% ± 30.8%` | **`24.9% ± 22.9%`** | **`-15.3 pp`** | Short philosophical/architectural self-descriptions |
| **`stories` (`Tom`)** | `54.6% ± 18.2%` | **`31.7% ± 16.7%`** | **`-22.9 pp`** | Narrative English prose |
| **`wikipedia` (`Roman Empire`)** | `37.4% ± 23.5%` | **`32.8% ± 20.7%`** | `-4.6 pp` | MediaWiki markup & historical dates |
| **All Prompts Combined** | **`42.8% ± 9.0%`** | **`31.0% ± 25.5%`** *(Record: **`19.8%`** @ `1,883k`)* | **`-11.8 pp`** | Ready for Round 3 dialogue & arithmetic expansion |
