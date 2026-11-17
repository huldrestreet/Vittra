#!/usr/bin/env python3
"""ell_amne.py — vad handlar ELL-frågorna om? Nyckelordsklassning på frågedelen."""
import collections
import glob
import re

EOT = chr(60) + "|endoftext|" + chr(62)
KAT = "/opt/mini-agi/runda4_work/staging/_pilot/ell-chatt"

GRUPPER = {
    "grammatik/syntax": ["grammar", "grammatical", "tense", "past perfect", "present perfect",
                         "passive", "conditional", "subjunctive", "syntax", "clause",
                         "preposition", "article", "a/an", "verb form", "word order"],
    "ordval/betydelse": ["difference between", "meaning of", "what does", "word for",
                         "synonym", "usage", "phrase", "idiom", "expression", "vocabulary",
                         "called when", "term for", "vs.", "versus"],
    "uttal/stavning": ["pronounce", "pronunciation", "spelling", "spell", "stress",
                       "syllable", "phonetic", "silent letter", "sound like"],
    "skrift/register": ["formal", "informal", "polite", "writing", "essay", "letter",
                        "email", "register", "academic", "apolog"],
    "inlärning/metod": ["how can i learn", "how to learn", "study", "memorize",
                        "practice", "resource", "book", "course", "improve my"],
    "översättning": ["translate", "translation", "swedish", "german", "spanish", "french",
                     "russian", "chinese", "japanese", "in my language"],
}

hel = "".join(open(p, encoding="utf-8", errors="ignore").read()
              for p in sorted(glob.glob(f"{KAT}/shard-*.txt")))
dok = [b.strip() for b in hel.split(EOT) if b.strip()]
print("dokument:", len(dok))

traff = collections.Counter()
okänd = 0
for d in dok:
    m = re.search(r"<user>(.*?)</user>", d, re.S)
    fråga = (m.group(1) if m else d).lower()
    hittade = False
    for namn, nycklar in GRUPPER.items():
        if any(k in fråga for k in nycklar):
            traff[namn] += 1
            hittade = True
    if not hittade:
        okänd += 1

print("\nämnesgrupper (nyckelord i frågan; en fråga kan hamna i flera):")
for k, v in traff.most_common():
    print("  %-20s %6d  %5.1f %% av alla dok" % (k, v, 100 * v / len(dok)))
print("  %-20s %6d  %5.1f %%" % ("ingen träff", okänd, 100 * okänd / len(dok)))

längd = [len(d) for d in dok]
import statistics
print("\nmedianlängd: %d tecken" % statistics.median(längd))
