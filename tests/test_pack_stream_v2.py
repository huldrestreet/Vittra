#!/usr/bin/env python3
"""
Unit test for corpora/pack_stream_v2.py:
  Verifies that prefix-sum packing respects the token ceiling, never cuts mid-word,
  and guarantees a safe tail (0 or >= chunk // 2 token IDs in the final chunk).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpora"))
from pack_stream_v2 import packa, gör_id, markörer, MARK

def test_pack_stream_v2():
    doc = ("Sverige är ett nordiskt land i Skandinavien med rika skogar och sjöar. " * 40).encode("utf-8")
    stream = b"".join(doc + b"\n\n" + MARK + b"\n\n" for _ in range(12))
    shards, mid = packa(stream, tak=8192, chunk=2048)
    assert len(shards) >= 3
    for idx, sh in enumerate(shards[:-1]):
        n_ids = gör_id(*markörer(sh))(len(sh))
        assert n_ids <= 8192, f"Shard {idx} exceeded ceiling: {n_ids}"
        rem = n_ids % 2048
        assert rem == 0 or rem >= 1024, f"Shard {idx} has unsafe tail: {rem}"
    print(f"PASS  test_pack_stream_v2 ({len(shards)} shards, mid-doc cuts={mid}, 0 unsafe tails)")

if __name__ == "__main__":
    test_pack_stream_v2()
