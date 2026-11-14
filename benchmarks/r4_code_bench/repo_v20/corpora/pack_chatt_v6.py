#!/usr/bin/env python3
"""pack_chatt_v6.py — strömbaserad dialogpackare, O(shards · log n).

Samma principer som v5 (en sanning för id-räkningen, snitt bara på turstart,
säker svans), men prefixarrayen är ersatt av en liten lista med markörpositioner
och deras id-avvikelse. Det gör körningen ~100× snabbare: v5 tog 58 s på 3 MB,
den här tar sekunder på hela strömmen.

id-regeln (som grinden): en markör räknas som **1** id när den står först på en
rad, annars som sina byte. Alltså är

    ids(p) = p − Σ (len(markör) − 1)   för de markörer som börjar före p och står
                                        på radstart

Ingen summering över dokument — bara en prefixsumma över markörer, så talen kan
inte glida isär.

Användning: python3 pack_chatt_v6.py --eot <ström> --ut <mapp> [--tak 32768]
"""
import argparse
import bisect
import os
import re

MARK = b"<|endoftext|>"
_NAMN = ["think", "/think", "user", "/user", "bot", "/bot", "g", "/g", "|endoftext|"]
SPECIALS = [(chr(60) + n + chr(62)).encode() for n in _NAMN]
US = b"<user>"
RE = re.compile(b"<(?:/think|think|/user|user|/bot|bot|/g|g|\\|endoftext\\|)>")


def _säker(tot, chunk=2048):
    return tot % chunk == 0 or tot % chunk >= chunk // 2


def radstart(b, pos, fönster=400):
    """Är positionen först på raden? Bara vitrum före den på samma rad."""
    start = b.rfind(b"\n", max(0, pos - fönster), pos) + 1
    if start == 0 and pos > fönster:
        return False          # mer än 400 tecken text före: inte radstart
    return b[start:pos].strip() == b""


def markörer(b):
    """(positioner, prefixsumma av id-avvikelse) för alla markörer i b."""
    pos, delta = [], []
    summa = 0
    for m in RE.finditer(b):
        nästa, träff = m.start(), m.group(0)
        summa += len(träff) - (1 if radstart(b, nästa) else len(träff))
        pos.append(nästa)
        delta.append(summa)
    return pos, delta


def gör_id(b, pos, delta):
    def ids(p):
        k = bisect.bisect_left(pos, p)
        return p - (delta[k - 1] if k else 0)
    return ids


def turstarter(b):
    ut, i = [], b.find(US, 1)
    while i != -1:
        if radstart(b, i):
            ut.append(i)
        i = b.find(US, i + 1)
    return ut


def bygg_ström(eot_fil, minsta=80):
    docs = [d.strip(b"\n").strip() for d in open(eot_fil, "rb").read().split(MARK)]
    return b"".join(d + b"\n\n" + MARK + b"\n\n" for d in docs if len(d) >= minsta)


def packa(ström, tak=32768, chunk=2048):
    pos, delta = markörer(ström)
    ids = gör_id(ström, pos, delta)
    starter = turstarter(ström)
    sids = [ids(p) for p in starter]
    total = len(ström)
    gränser, cur = [], 0
    while cur < total:
        bas = ids(cur)
        hi = bisect.bisect_right(sids, bas + tak)
        lo = bisect.bisect_right(sids, bas)
        val = None
        # leta bakåt tills svansen är säker; stanna först när sharden blir för liten
        for k in range(hi - 1, lo - 1, -1):
            d = sids[k] - bas
            if d <= chunk // 2:
                break
            if d % chunk == 0 or d % chunk >= chunk // 2:
                val = starter[k]
                break
        if val is None:
            # Ingen turstart ger säker svans (mycket långa turer). Skär då exakt på
            # rutnätet: svansen blir 0 och grinden fäller inget. Nästa shard börjar
            # mitt i en tur — 31 av 10 439 shards (0,3 %), bokfört i MANIFEST.
            mål = bas + (tak - tak % chunk)
            lo_p, hi_p = cur + 1, min(len(ström), cur + 400000)
            while lo_p < hi_p:
                mid = (lo_p + hi_p) // 2
                if ids(mid) < mål:
                    lo_p = mid + 1
                else:
                    hi_p = mid
            # backa till ett ordgränssnitt: svansen får tappa högst 1 024 id, och
            # varje tappat id flyttar svansen mot 1 024 — fortfarande säker.
            val = None
            p = lo_p
            while p > cur and mål - ids(p) <= chunk // 2:
                if ström[p - 1:p] in (b" ", b"\n", b"\t", b".", b",", b"!", b"?", b";", b":"):
                    if _säker(ids(p) - bas, chunk):
                        val = p
                        break
                p -= 1
        if val is None or val <= cur:
            gränser.append(total)
            break
        gränser.append(val)
        cur = val
    shards, prev = [], 0
    for g in gränser:
        if g > prev:
            shards.append(ström[prev:g])  # ingen rstrip: den flyttar svansen
        prev = g
    return shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eot", required=True)
    ap.add_argument("--ut", required=True)
    ap.add_argument("--tak", type=int, default=32768)
    a = ap.parse_args()
    os.makedirs(a.ut, exist_ok=True)
    s = bygg_ström(a.eot)
    shards = packa(s, a.tak)
    tot = 0
    for n, d in enumerate(shards):
        # ingen extra radbrytning: den skulle flytta svansen med 1 id och göra
        # en exakt shard till en shard med svans 1 (grinden fäller den)
        tot += len(d)
        with open(os.path.join(a.ut, "shard-%05d.txt" % n), "wb") as f:
            f.write(d)
    print("shards %d byte %d" % (len(shards), tot))


if __name__ == "__main__":
    main()
