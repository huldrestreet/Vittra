#!/usr/bin/env python3
"""pack_stream_v2.py — strömpackare för icke-dialoglanes (wiki, prosa, register).

Samma princip som `pack_chatt_v6.py`: **en** prefixsumma över hela strömmen, skär
aldrig på en gissad summa per dokument. Skillnaden är var snitten får ligga:

1. Helst vid ett **dokumentslut** (`<|endoftext|>` + nyrad) som ger säker svans
   (0 eller ≥ 1 024 id i sista chunken).
2. Annars vid ett **ordgränssnitt** som ger säker svans — aldrig mitt i ett ord.
3. Aldrig över taket (32 768 id).

Till skillnad från dialoglanen finns ingen turstart att hålla sig till, så en
lång artikel delas. Det är oundvikligt med ett hårt tak; snittet läggs på ordgräns
och dokumenteras.

Användning:
    python3 pack_stream_v2.py --eot <ström> --ut <mapp> [--tak 32768]
"""
import argparse
import bisect
import os
import re

MARK = b"<|endoftext|>"
_NAMN = ["think", "/think", "user", "/user", "bot", "/bot", "g", "/g", "|endoftext|"]
RE = re.compile(b"<(?:/think|think|/user|user|/bot|bot|/g|g|\\|endoftext\\|)>")


def radstart(b, pos, fönster=400):
    start = b.rfind(b"\n", max(0, pos - fönster), pos) + 1
    if start == 0 and pos > fönster:
        return False
    return b[start:pos].strip() == b""


def markörer(b):
    pos, delta, summa = [], [], 0
    for m in RE.finditer(b):
        p, träff = m.start(), m.group(0)
        if träff == MARK or radstart(b, p):
            summa += len(träff) - 1
        pos.append(p)
        delta.append(summa)
    return pos, delta


def gör_id(pos, delta):
    def ids(p):
        k = bisect.bisect_left(pos, p)
        return p - (delta[k - 1] if k else 0)
    return ids


def dokument_slut(b):
    """Positioner precis efter '<|endoftext|>' som följs av nyrad."""
    ut, i = [], b.find(MARK)
    while i != -1:
        j = i + len(MARK)
        if b[j:j + 1] in (b"\n", b""):
            ut.append(j + 1 if b[j:j + 1] == b"\n" else j)
        i = b.find(MARK, j)
    return ut


def ordgränser(b):
    """Positioner där föregående byte är blanksteg eller skiljetecken."""
    return [m.end() for m in re.finditer(rb"[ \t\n.,;:!?)\]\"']", b)]


def las(eot_fil, minsta=1):
    raw = open(eot_fil, "rb").read()
    delar = []
    for d in raw.split(MARK):
        d = d.strip(b"\n").strip()
        if len(d) >= minsta:
            delar.append(d + b"\n\n" + MARK + b"\n\n")
    return b"".join(delar)


def packa(ström, tak=32768, chunk=2048):
    pos, delta = markörer(ström)
    ids = gör_id(pos, delta)
    slut = dokument_slut(ström)
    slut_ids = [ids(p) for p in slut]
    total = len(ström)
    gränser, cur, mid = [], 0, 0
    while cur < total:
        bas = ids(cur)
        hi = bisect.bisect_right(slut_ids, bas + tak)
        lo = bisect.bisect_right(slut_ids, bas)
        val = None
        for k in range(hi - 1, lo - 1, -1):
            d = slut_ids[k] - bas
            if d <= chunk // 2:
                break
            if d % chunk == 0 or d % chunk >= chunk // 2:
                val = slut[k]
                break
        if val is None:
            # ingen dokumentslutgräns ger säker svans: backa från taket till ordgräns
            mål = bas + (tak - tak % chunk)
            p = None
            lo_p, hi_p = cur + 1, min(total, cur + 400000)
            while lo_p < hi_p:
                m = (lo_p + hi_p) // 2
                if ids(m) < mål:
                    lo_p = m + 1
                else:
                    hi_p = m
            q = lo_p
            while q > cur and mål - ids(q) <= chunk // 2:
                if ström[q - 1:q] in (b" ", b"\n", b"\t", b".", b",", b"!", b"?", b";", b":"):
                    if (ids(q) - bas) % chunk == 0 or (ids(q) - bas) % chunk >= chunk // 2:
                        p = q
                        break
                q -= 1
            val = p
            mid += 1 if p else 0
        if val is None or val <= cur:
            gränser.append(total)
            break
        gränser.append(val)
        cur = val
    shards, prev = [], 0
    for g in gränser:
        if g > prev:
            shards.append(ström[prev:g])
        prev = g
    # städa slutet: en ren blankstegssvans blir en shard med 1 id och fälls
    while shards and not shards[-1].strip():
        shards.pop()
    if len(shards) > 1:
        sista = gör_id(*markörer(shards[-1]))(len(shards[-1]))
        if sista < chunk // 2:
            föreg = gör_id(*markörer(shards[-2]))(len(shards[-2]))
            if föreg + sista <= tak:
                shards[-2] = shards[-2] + shards[-1]
                shards.pop()
    return shards, mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eot", required=True)
    ap.add_argument("--ut", required=True)
    ap.add_argument("--tak", type=int, default=32768)
    a = ap.parse_args()
    os.makedirs(a.ut, exist_ok=True)
    s = las(a.eot)
    shards, mid = packa(s, a.tak)
    tot = 0
    for n, d in enumerate(shards):
        tot += len(d)
        with open(os.path.join(a.ut, "shard-%05d.txt" % n), "wb") as f:
            f.write(d)
    print("shards %d byte %d snitt-mitt-i-dokument %d" % (len(shards), tot, mid))


if __name__ == "__main__":
    main()
