#!/usr/bin/env python3
"""pack_chatt_v6.py — Turn-boundary prefix-sum stream packer for dialogue lanes, O(shards * log N).

Uses a compact prefix-sum table over line-initial control markers (`<user>`,
`</user>`, `<bot>`, `</bot>`, `<think>`, `</think>`, `<|endoftext|>`) so that:

    ids(p) = p - sum(len(marker) - 1)   for all line-initial markers before byte p

Every candidate cut is evaluated in exact post-tokenization ID coordinates without
per-document drift:
1. Cuts preferentially at line-initial `<user>` turn boundaries yielding a safe
   final chunk (`0` or `>= chunk // 2` token IDs).
2. For rare ultra-long single turns where no `<user>` boundary yields a safe tail,
   falls back to a whitespace/punctuation word boundary near the grid multiple.

Usage:
    python3 pack_chatt_v6.py --eot <stream_file> --ut <out_dir> [--tak 32768]
"""
import argparse
import bisect
import os
import re

MARK = b"<|endoftext|>"
_MARKER_NAMES = ["think", "/think", "user", "/user", "bot", "/bot", "g", "/g", "|endoftext|"]
SPECIALS = [(chr(60) + n + chr(62)).encode() for n in _MARKER_NAMES]
US = b"<user>"
RE = re.compile(b"<(?:/think|think|/user|user|/bot|bot|/g|g|\\|endoftext\\|)>")


def is_safe_tail(total_ids, chunk=2048):
    return total_ids % chunk == 0 or total_ids % chunk >= chunk // 2


def is_line_start(buf, pos, window=400):
    """Return True iff `pos` is preceded only by whitespace on its line."""
    start = buf.rfind(b"\n", max(0, pos - window), pos) + 1
    if start == 0 and pos > window:
        return False
    return buf[start:pos].strip() == b""


def scan_markers(buf):
    """Return `(positions, cumulative_byte_to_id_deltas)` for markers in `buf`."""
    pos, delta = [], []
    total_delta = 0
    for m in RE.finditer(buf):
        p, match = m.start(), m.group(0)
        total_delta += len(match) - (1 if is_line_start(buf, p) else len(match))
        pos.append(p)
        delta.append(total_delta)
    return pos, delta


def build_id_map(buf, pos, delta):
    def ids(p):
        k = bisect.bisect_left(pos, p)
        return p - (delta[k - 1] if k else 0)
    return ids


def turn_starts(buf):
    out, i = [], buf.find(US, 1)
    while i != -1:
        if is_line_start(buf, i):
            out.append(i)
        i = buf.find(US, i + 1)
    return out


def build_stream(eot_path, min_bytes=80):
    docs = [d.strip(b"\n").strip() for d in open(eot_path, "rb").read().split(MARK)]
    return b"".join(d + b"\n\n" + MARK + b"\n\n" for d in docs if len(d) >= min_bytes)


def pack_dialogue(stream, tak=32768, chunk=2048):
    pos, delta = scan_markers(stream)
    ids = build_id_map(stream, pos, delta)
    starts = turn_starts(stream)
    start_ids = [ids(p) for p in starts]
    total = len(stream)
    cuts, cur = [], 0
    while cur < total:
        base = ids(cur)
        hi = bisect.bisect_right(start_ids, base + tak)
        lo = bisect.bisect_right(start_ids, base)
        chosen = None
        for k in range(hi - 1, lo - 1, -1):
            d = start_ids[k] - base
            if d <= chunk // 2:
                break
            if d % chunk == 0 or d % chunk >= chunk // 2:
                chosen = starts[k]
                break
        if chosen is None:
            target = base + (tak - tak % chunk)
            lo_p, hi_p = cur + 1, min(len(stream), cur + 400000)
            while lo_p < hi_p:
                mid = (lo_p + hi_p) // 2
                if ids(mid) < target:
                    lo_p = mid + 1
                else:
                    hi_p = mid
            p = lo_p
            while p > cur and target - ids(p) <= chunk // 2:
                if stream[p - 1:p] in (b" ", b"\n", b"\t", b".", b",", b"!", b"?", b";", b":"):
                    if is_safe_tail(ids(p) - base, chunk):
                        chosen = p
                        break
                p -= 1
        if chosen is None or chosen <= cur:
            cuts.append(total)
            break
        cuts.append(chosen)
        cur = chosen
    shards, prev = [], 0
    for cut in cuts:
        if cut > prev:
            shards.append(stream[prev:cut])  # Do not rstrip: altering trailing bytes shifts tail ID count
        prev = cut
    return shards


# Backward-compatible aliases
_säker = is_safe_tail
radstart = is_line_start
markörer = scan_markers
gör_id = build_id_map
turstarter = turn_starts
bygg_ström = build_stream
packa = pack_dialogue


def main():
    ap = argparse.ArgumentParser(description="Turn-boundary prefix-sum packer for multi-turn dialogue lanes.")
    ap.add_argument("--eot", required=True, help="Input <|endoftext|>-delimited stream file")
    ap.add_argument("--ut", required=True, help="Output shard directory")
    ap.add_argument("--tak", type=int, default=32768, help="Max token IDs per shard (default: 32768)")
    a = ap.parse_args()
    os.makedirs(a.ut, exist_ok=True)
    s = build_stream(a.eot)
    shards = pack_dialogue(s, a.tak)
    tot = 0
    for n, d in enumerate(shards):
        tot += len(d)
        with open(os.path.join(a.ut, "shard-%05d.txt" % n), "wb") as f:
            f.write(d)
    print("shards %d bytes %d" % (len(shards), tot))


if __name__ == "__main__":
    main()
