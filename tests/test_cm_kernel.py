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

from cm_codec import (AVG, BYTE, EXTRAP, GRAD, GRADQ, HASH_MUL, MASK64, MATCH,  # noqa: E402
                      MEAN, ORDER, POS, QBYTE, SEL_MATCH, SEL_NONE, SEL_POS, WORD,
                      ContextMixCodec, logistic_tables)
from rangecoder import BinaryDecoder, BinaryEncoder  # noqa: E402


# ---- Constants ---- #

CONTEXT_LISTS = [
    [[]],                                               # order 0
    [[(ORDER, 1)], [(ORDER, 2)]],
    [[(ORDER, 1)], [(ORDER, 3)], [(WORD, 0)]],
    [[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)], [(POS, 2), (BYTE, 2)]],
    [[(BYTE, 1)], [(BYTE, 7)], [(GRAD, 7)]],
    [[(AVG, 5), (POS, 3)], [(ORDER, 6)], [(ORDER, 0), (BYTE, 3)], [(ORDER, 9)]],
    [[(ORDER, 1)], [(MATCH, 3)], [(WORD, 0)]],
    [[(QBYTE, 8 + 2), (QBYTE, 7 * 8 + 3)], [(POS, 2), (MEAN, 2 + (5 << 8))], [(MATCH, 5)]],
    [[(EXTRAP, 8 + 3), (EXTRAP, 7 * 8 + 2)], [(GRADQ, 7 * 8 + 2)], [(ORDER, 2)]],
]

# (mixer selector, counter schedule) pairs tried with every context list.
SELECTORS = [((SEL_NONE, 0), (10, 15)), ((SEL_MATCH, 4), (6, 11)), ((SEL_POS, 3), (10, 20))]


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
            for params, (sel, rate) in zip(((22, 30, 6, 0), (12, 5, 3, 7), (16, 30, 9, 5 + 16)),
                                           SELECTORS):
                codec = ContextMixCodec(contexts, *params, sel=sel, rate=rate)
                for data in blobs:
                    fast = codec.encode(data)
                    self.assertEqual(fast, reference_encode(codec, data),
                                     "%s %r len %d" % (codec.describe(), params, len(data)))
                    self.assertEqual(codec.decode(fast, len(data)), data)
                    self.assertEqual(reference_decode(codec, fast, len(data)), data)


# ---- Functions ---- #

def reference_hashes(contexts, hist, i, word, mv):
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
            elif kind == MATCH:
                v = mv
            elif kind == QBYTE:
                d = arg >> 3
                v = hist[i - d] >> (arg & 7) if i >= d else 256
            elif kind == MEAN:
                stride, count = arg & 255, arg >> 8
                if i >= stride * count:
                    v = 4 * sum(hist[i - stride * k] for k in range(1, count + 1)) // count
                else:
                    v = 1024
            elif kind == EXTRAP:
                d = arg >> 3
                b1 = hist[i - d] if i >= d else 0
                b2 = hist[i - 2 * d] if i >= 2 * d else 0
                v = min(255, max(0, 2 * b1 - b2)) >> (arg & 7)
            else:
                w = arg >> 3 if kind == GRADQ else arg
                w_ = hist[i - 1] if i >= 1 else 0
                n_ = hist[i - w] if i >= w else w_
                if kind == AVG:
                    v = (w_ + n_) >> 1
                else:
                    nw = hist[i - w - 1] if i > w else n_
                    v = min(255, max(0, w_ + n_ - nw))
                    if kind == GRADQ:
                        v >>= arg & 7
            h = ((h ^ v) * HASH_MUL + kind) & MASK64
        hs.append((h >> 20) ^ (h >> 41))
    return hs


def reference_run(codec, hist, n, enc, dec):
    """The original, unspecialised model loop of ContextMixCodec."""
    nc = len(codec.contexts)
    mask = (1 << codec.table_bits) - 1
    tables = [[2048 << 10] * (mask + 1) for _ in range(nc)]
    weights = [[(1 << 16) * 3 // 10] * nc for _ in range(256 * codec.weight_sets())]
    rate = [65536 * 10 // (codec.rate[0] * n + codec.rate[1]) for n in range(64)]
    stretch, squash = logistic_tables()
    idxs = [0] * nc
    sts = [0] * nc
    word = 0
    sel_kind, sel_arg = codec.sel
    minlen = max([a for c in codec.contexts for k, a in c if k == MATCH]
                 + ([sel_arg] if sel_kind == SEL_MATCH else []) + [0])
    mtab, mptr, mlen, mv = {}, 0, 0, 1 << 16
    rate_apm, order_apm = codec.apm & 15, codec.apm >> 4
    apm_init = [squash[min(4095, (j - 16) * 128 + 2048)] * 16 for j in range(33)]
    apm = {}
    for i in range(n):
        hs = reference_hashes(codec.contexts, hist, i, word, mv)
        prev = hist[i - 1] if i and order_apm else 0
        if sel_kind == SEL_MATCH:
            group = 0 if not mlen else (1 if mlen < 8 else (2 if mlen < 16 else 3))
        elif sel_kind == SEL_POS:
            group = i % sel_arg
        else:
            group = 0
        c0 = 1
        for j in range(7, -1, -1):
            ws = weights[group * 256 + c0]
            dot = 0
            for k in range(nc):
                idxs[k] = (hs[k] + c0 * 0x9E3779B1) & mask
                sts[k] = stretch[tables[k][idxs[k]] >> 10]
                dot += ws[k] * sts[k]
            dot = max(-2047, min(2047, dot >> 16))
            pr = squash[dot + 2048]
            pf = pr
            if codec.apm:
                row = apm.setdefault(prev * 256 + c0, list(apm_init))
                sa = stretch[pr] + 2048
                lo, wa = sa >> 7, sa & 127
                pa = (row[lo] * (128 - wa) + row[lo + 1] * wa) >> 11
                pf = max(1, min(4095, (pr + 3 * pa) >> 2))
            if enc is not None:
                bit = (hist[i] >> j) & 1
                enc.encode(bit, pf)
            else:
                bit = dec.decode(pf)
            if codec.apm:
                target = ((1 << 16) + (1 << rate_apm) - 2) if bit else 0
                near = lo + (wa >> 6)
                row[near] += (target - row[near]) >> rate_apm
            err = ((bit << 12) - pr) * codec.lr
            for k in range(nc):
                ws[k] += (sts[k] * err) >> 14
                v = tables[k][idxs[k]]
                cnt, p = v & 63, v >> 6
                p += (((65535 if bit else 0) - p) * rate[cnt]) >> 16
                tables[k][idxs[k]] = (p << 6) | min(cnt + 1, codec.limit)
            c0 = (c0 << 1) | bit
        byte = c0 & 0xFF
        hist[i] = byte
        if minlen:
            mtab, mptr, mlen, mv = reference_match(hist, i, minlen, mtab, mptr, mlen)
        byte = byte + 32 if 65 <= byte <= 90 else byte
        word = (word * 263 + byte) & 0xFFFFFFFF if 97 <= byte <= 122 else 0


def reference_match(hist, i, minlen, mtab, mptr, mlen):
    """Match model state after byte i: (table, pointer, length, atom value)."""
    if mlen and hist[mptr] == hist[i]:
        mlen += 1
        mptr += 1
    else:
        mlen = 0
    if i >= minlen - 1:
        key = bytes(hist[i - minlen + 1:i + 1])
        if not mlen and key in mtab:
            mptr = mtab[key]
            mlen = 1
            while mlen < 32 and mptr - mlen > 0 and hist[mptr - mlen - 1] == hist[i - mlen]:
                mlen += 1
        mtab[key] = i + 1
    if not mlen:
        return mtab, mptr, mlen, 65536
    bucket = mlen if mlen < 16 else 16 + (mlen >> 3)
    return mtab, mptr, mlen, hist[mptr] | (bucket << 8)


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
