"""Regression tests for incremental UTF-8 + special-token streaming decode."""
import unittest

from minagi.tokenizer import ByteTokenizer, IncrementalByteDecoder, SPECIAL_ID


class TestStreamUTF8(unittest.TestCase):
    def test_swedish_multibyte_stream(self):
        tok = ByteTokenizer()
        dec = IncrementalByteDecoder()
        text = "Svenska förbundets organisation för tillväxt — åäöÅÄÖ!"
        ids = tok.encode(text).ids
        pieces = [dec.step(i) for i in ids]
        pieces.append(dec.finish())
        out = "".join(pieces)
        self.assertEqual(out, text)
        self.assertNotIn("\ufffd", out)

    def test_4byte_emoji_and_special_tokens(self):
        tok = ByteTokenizer()
        dec = IncrementalByteDecoder()
        text = "<think>Räknar åäö 🕯️</think>\nSvar: 42"
        ids = tok.encode(text).ids
        out = "".join(dec.step(i) for i in ids) + dec.finish()
        self.assertEqual(out, text)
        self.assertNotIn("\ufffd", out)

    def test_incomplete_byte_flushed_before_special_token(self):
        dec = IncrementalByteDecoder()
        # Lead byte of UTF-8 'ä' (0xC3 0xA4) interrupted by </think>
        p1 = dec.step(0xC3)
        self.assertEqual(p1, "")
        p2 = dec.step(SPECIAL_ID["</think>"])
        self.assertEqual(p2, "\ufffd</think>")
        # Subsequent valid Swedish text still decodes cleanly
        tok = ByteTokenizer()
        rest = "".join(dec.step(i) for i in tok.encode("ö").ids) + dec.finish()
        self.assertEqual(rest, "ö")


if __name__ == "__main__":
    unittest.main()
