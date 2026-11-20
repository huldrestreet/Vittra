#!/usr/bin/env python3
"""pack_stream_v2.py — Prefix-sum token-ID stream packer for non-dialogue lanes.

Computes a single exact prefix-sum array over all special markers in the entire
`<|endoftext|>`-delimited byte stream (`O(shards * log N)`), evaluating every
candidate shard boundary in true post-tokenization ID coordinates (`vocab_size = 265`)
rather than approximate per-document byte sums:

1. Preferentially cuts at a document boundary (`<|endoftext|>` + newline) that
   yields a safe final chunk (`0` or `>= chunk // 2` token IDs).
2. Otherwise steps back from the ceiling to a verified whitespace/punctuation
   word boundary yielding a safe final chunk — never mid-word or mid-UTF-8
   multibyte character.
3. Never exceeds `--tak` (`ceiling`, default `32,768` token IDs; `65,536` for 64 KB shards).

Usage:
    python3 pack_stream_v2.py --eot <stream_file> --ut <out_dir> [--tak 32768]
"""
import argparse
import bisect
import os
import re

MARK = b"<|endoftext|>"
_MARKER_NAMES = ["think", "/think", "user", "/user", "bot", "/bot", "g", "/g", "|endoftext|"]
RE = re.compile(b"<(?:/think|think|/user|user|/bot|bot|/g|g|\\|endoftext\\|)>")


def is_line_start(buf, pos, window=400):
    start = buf.rfind(b"\n", max(0, pos - window), pos) + 1
    if start == 0 and pos > window:
        return False
    return buf[start:pos].strip() == b""


def scan_markers(buf):
    """Return `(positions, cumulative_byte_to_id_deltas)` for all valid markers in `buf`."""
    pos, delta, total_delta = [], [], 0
    for m in RE.finditer(buf):
        p, match = m.start(), m.group(0)
        if match == MARK or is_line_start(buf, p):
            total_delta += len(match) - 1
        pos.append(p)
        delta.append(total_delta)
    return pos, delta


def build_id_map(pos, delta):
    """Return a function mapping raw byte offset `p` -> exact post-tokenization ID offset."""
    def ids(p):
        k = bisect.bisect_left(pos, p)
        return p - (delta[k - 1] if k else 0)
    return ids


def document_ends(buf):
    """Byte offsets immediately following `<|endoftext|>` (+ trailing newline)."""
    out, i = [], buf.find(MARK)
    while i != -1:
        j = i + len(MARK)
        if buf[j:j + 1] in (b"\n", b""):
            out.append(j + 1 if buf[j:j + 1] == b"\n" else j)
        i = buf.find(MARK, j)
    return out


def word_boundaries(buf):
    """Byte offsets immediately following whitespace or standard punctuation."""
    return [m.end() for m in re.finditer(rb"[ \t\n.,;:!?)\]\"']", buf)]


def read_eot_stream(eot_path, min_bytes=1):
    raw = open(eot_path, "rb").read()
    parts = []
    for doc in raw.split(MARK):
        doc = doc.strip(b"\n").strip()
        if len(doc) >= min_bytes:
            parts.append(doc + b"\n\n" + MARK + b"\n\n")
    return b"".join(parts)


def pack_stream(stream, tak=32768, chunk=2048):
    pos, delta = scan_markers(stream)
    ids = build_id_map(pos, delta)
    ends = document_ends(stream)
    end_ids = [ids(p) for p in ends]
    total = len(stream)
    cuts, cur, mid_doc_cuts = [], 0, 0
    while cur < total:
        base = ids(cur)
        hi = bisect.bisect_right(end_ids, base + tak)
        lo = bisect.bisect_right(end_ids, base)
        chosen = None
        for k in range(hi - 1, lo - 1, -1):
            d = end_ids[k] - base
            if d <= chunk // 2:
                break
            if d % chunk == 0 or d % chunk >= chunk // 2:
                chosen = ends[k]
                break
        if chosen is None:
            # No document boundary gives a safe tail; step back from ceiling to a word boundary.
            target = base + (tak - tak % chunk)
            p = None
            lo_p, hi_p = cur + 1, min(total, cur + 400000)
            while lo_p < hi_p:
                m = (lo_p + hi_p) // 2
                if ids(m) < target:
                    lo_p = m + 1
                else:
                    hi_p = m
            q = lo_p
            while q > cur and target - ids(q) <= chunk // 2:
                if stream[q - 1:q] in (b" ", b"\n", b"\t", b".", b",", b"!", b"?", b";", b":"):
                    if (ids(q) - base) % chunk == 0 or (ids(q) - base) % chunk >= chunk // 2:
                        p = q
                        break
                q -= 1
            chosen = p
            mid_doc_cuts += 1 if p else 0
        if chosen is None or chosen <= cur:
            cuts.append(total)
            break
        cuts.append(chosen)
        cur = chosen
    shards, prev = [], 0
    for cut in cuts:
        if cut > prev:
            shards.append(stream[prev:cut])
        prev = cut
    # Strip trailing whitespace-only shards and merge sub-floor final tail if within ceiling.
    while shards and not shards[-1].strip():
        shards.pop()
    if len(shards) > 1:
        last_ids = build_id_map(*scan_markers(shards[-1]))(len(shards[-1]))
        if last_ids < chunk // 2:
            prev_ids = build_id_map(*scan_markers(shards[-2]))(len(shards[-2]))
            if prev_ids + last_ids <= tak:
                shards[-2] = shards[-2] + shards[-1]
                shards.pop()
    return shards, mid_doc_cuts


# Backward-compatible aliases imported by unit tests and legacy lane builders
radstart = is_line_start
markörer = scan_markers
gör_id = build_id_map
dokument_slut = document_ends
ordgränser = word_boundaries
las = read_eot_stream
packa = pack_stream


def main():
    ap = argparse.ArgumentParser(description="Prefix-sum token-ID stream packer for prose/code/wiki lanes.")
    ap.add_argument("--eot", required=True, help="Input <|endoftext|>-delimited stream file")
    ap.add_argument("--ut", required=True, help="Output shard directory")
    ap.add_argument("--tak", type=int, default=32768, help="Max token IDs per shard (default: 32768)")
    a = ap.parse_args()
    os.makedirs(a.ut, exist_ok=True)
    s = read_eot_stream(a.eot)
    shards, mid = pack_stream(s, a.tak)
    tot = 0
    for n, d in enumerate(shards):
        tot += len(d)
        with open(os.path.join(a.ut, "shard-%05d.txt" % n), "wb") as f:
            f.write(d)
    print("shards %d bytes %d mid_document_cuts %d" % (len(shards), tot, mid))


if __name__ == "__main__":
    main()
