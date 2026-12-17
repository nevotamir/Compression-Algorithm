"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Bit-exactness test for the generated context-mixing kernel.

    cm_codec.py codes data through a kernel that is generated per context list
    (loops unrolled, hashing and arithmetic coder inlined). This file keeps the
    original straightforward model loop as a reference and checks that the
    kernel produces byte-identical output for every atom kind, so a speed-up
    can never silently change the compressed format or the sizes.
    Run with:  uv run python -m unittest discover -s tests
"""

# ---- Imports ---- #

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cm_codec import (AVG, BYTE, GRAD, HASH_MUL, MASK64, ORDER, POS, RATE,  # noqa: E402
                      WORD, ContextMixCodec, logistic_tables)
from rangecoder import BinaryDecoder, BinaryEncoder  # noqa: E402


# ---- Constants ---- #

CONTEXT_LISTS = [
    [[]],                                               # order 0
    [[(ORDER, 1)], [(ORDER, 2)]],
    [[(ORDER, 1)], [(ORDER, 3)], [(WORD, 0)]],
    [[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)], [(POS, 2), (BYTE, 2)]],
    [[(BYTE, 1)], [(BYTE, 7)], [(GRAD, 7)]],
    [[(AVG, 5), (POS, 3)], [(ORDER, 6)], [(ORDER, 0), (BYTE, 3)], [(ORDER, 9)]],
]


# ---- Classes ---- #

class KernelMatchesReference(unittest.TestCase):
    def test_identical_output(self):
        rng = random.Random(7)
        text = " ".join(rng.choice(["the", "Data", "of", "ENTROPY", "a1"])
                        for _ in range(600)).encode()
        blobs = [b"", b"x", bytes(range(256)) * 3, text,
                 bytes(rng.getrandbits(8) for _ in range(2000)),
                 bytes((i * i // 7) & 255 for i in range(3000))]
        for contexts in CONTEXT_LISTS:
            for params in ((22, 30, 6), (12, 5, 3)):
                codec = ContextMixCodec(contexts, *params)
                for data in blobs:
                    fast = codec.encode(data)
                    self.assertEqual(fast, reference_encode(codec, data),
                                     "%s %r len %d" % (codec.describe(), params, len(data)))
                    self.assertEqual(codec.decode(fast, len(data)), data)
                    self.assertEqual(reference_decode(codec, fast, len(data)), data)


# ---- Functions ---- #

def reference_hashes(contexts, hist, i, word):
    """One 64-bit hash per context for the byte at position i."""
    hs = []
    for ci, ctx in enumerate(contexts):
        h = (ci + 1) * 0x2545F4914F6CDD1D
        for kind, arg in ctx:
            if kind == ORDER:
                lo = max(0, i - arg)
                v = int.from_bytes(hist[lo:i], "little") + (1 << (8 * (i - lo)))
            elif kind == BYTE:
                v = hist[i - arg] if i >= arg else 256
            elif kind == POS:
                v = i % arg
            elif kind == WORD:
                v = word
            else:
                w_ = hist[i - 1] if i >= 1 else 0
                n_ = hist[i - arg] if i >= arg else w_
                if kind == AVG:
                    v = (w_ + n_) >> 1
                else:
                    nw = hist[i - arg - 1] if i > arg else n_
                    v = min(255, max(0, w_ + n_ - nw))
            h = ((h ^ v) * HASH_MUL + kind) & MASK64
        hs.append((h >> 20) ^ (h >> 41))
    return hs


def reference_run(codec, hist, n, enc, dec):
    """The original, unspecialised model loop of ContextMixCodec."""
    nc = len(codec.contexts)
    mask = (1 << codec.table_bits) - 1
    tables = [[2048 << 10] * (mask + 1) for _ in range(nc)]
    weights = [[(1 << 16) * 3 // 10] * nc for _ in range(256)]
    stretch, squash = logistic_tables()
    idxs = [0] * nc
    sts = [0] * nc
    word = 0
    for i in range(n):
        hs = reference_hashes(codec.contexts, hist, i, word)
        c0 = 1
        for j in range(7, -1, -1):
            ws = weights[c0]
            dot = 0
            for k in range(nc):
                idxs[k] = (hs[k] + c0 * 0x9E3779B1) & mask
                sts[k] = stretch[tables[k][idxs[k]] >> 10]
                dot += ws[k] * sts[k]
            dot = max(-2047, min(2047, dot >> 16))
            pr = squash[dot + 2048]
            if enc is not None:
                bit = (hist[i] >> j) & 1
                enc.encode(bit, pr)
            else:
                bit = dec.decode(pr)
            err = ((bit << 12) - pr) * codec.lr
            for k in range(nc):
                ws[k] += (sts[k] * err) >> 14
                v = tables[k][idxs[k]]
                cnt, p = v & 63, v >> 6
                p += (((65535 if bit else 0) - p) * RATE[cnt]) >> 16
                tables[k][idxs[k]] = (p << 6) | min(cnt + 1, codec.limit)
            c0 = (c0 << 1) | bit
        byte = c0 & 0xFF
        hist[i] = byte
        byte = byte + 32 if 65 <= byte <= 90 else byte
        word = (word * 263 + byte) & 0xFFFFFFFF if 97 <= byte <= 122 else 0


def reference_encode(codec, data):
    enc = BinaryEncoder()
    reference_run(codec, bytearray(data), len(data), enc, None)
    return enc.finish()


def reference_decode(codec, payload, n):
    hist = bytearray(n)
    reference_run(codec, hist, n, None, BinaryDecoder(payload))
    return bytes(hist)


if __name__ == "__main__":
    unittest.main()
