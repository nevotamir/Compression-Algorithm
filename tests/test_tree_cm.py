"""
Author: Bar Dalal, Shahar Tamir, Nevo Tamir
Date:   17/12/2026

Description:
    Round-trip tests for the Huffman-tree context-mixing codec (tree_cm.py):
    edge cases of the tree (one symbol, all 256 symbols, very skewed counts
    that hit the 15-bit code length limit), every context mode, the match
    model, the APM stages and the primer (including data whose alphabet
    lacks most primer bytes), plus the codec's header round trip.
    Run with:  uv run python -m unittest discover -s tests
"""

# ---- Imports ---- #

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cm_codec import BYTE, MEAN, ORDER, POS, WORD  # noqa: E402
from tree_cm import (INDIRECT, MAX_CODE_LEN, PRIMER_FAST, TreeContextMixCodec,  # noqa: E402
                     build_tree, huffman_lengths)


# ---- Constants ---- #

TEXT_CONTEXTS = [[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)], [(ORDER, 4)], [(WORD, 0)]]


# ---- Classes ---- #

class TreeCodecRoundTrip(unittest.TestCase):
    def check(self, codec, data):
        payload = codec.encode(data)
        self.assertEqual(codec.decode(payload, len(data)), data)
        return payload

    def inputs(self):
        rng = random.Random(5)
        words = ["the", "Entropy", "of", "[[link]]", "a", "\n", "data", "1984"]
        text = " ".join(rng.choice(words) for _ in range(1500)).encode()
        # Fibonacci-like counts force Huffman codes longer than MAX_CODE_LEN.
        skewed = bytearray()
        count, next_count = 1, 1
        for symbol in range(24):
            skewed += bytes([symbol]) * count
            count, next_count = next_count, min(count + next_count, 3000)
        rng.shuffle(skewed)
        return [b"", b"x", b"\x00" * 300, b"ab" * 200, bytes(range(256)) * 3,
                bytes(rng.randrange(256) for _ in range(3000)), text, bytes(skewed)]

    def test_text_plan_options(self):
        variants = [
            dict(),
            dict(match_min_length=5, previous_byte_mixer=1, skip_threshold=60),
            dict(match_min_length=5, primer=2, context_modes=(INDIRECT << 6) | (INDIRECT << 8)),
            dict(apm_rate=7, context_modes=(INDIRECT << 0) | (INDIRECT << 4),
                 counter_limits=[255, 20, 5, 30, 30]),
            dict(match_min_length=5, primer=3 | PRIMER_FAST, previous_byte_mixer=1,
                 context_modes=(INDIRECT << 6) | (INDIRECT << 8), skip_threshold=60),
        ]
        for options in variants:
            codec = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=16, **options)
            for data in self.inputs():
                with self.subTest(options=options, length=len(data)):
                    self.check(codec, data)

    def test_record_contexts(self):
        codec = TreeContextMixCodec([[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)],
                                     [(POS, 2), (MEAN, 2 + (32 << 8))]],
                                    table_bits=16, apm_rate=7, previous_byte_mixer=1)
        rng = random.Random(9)
        data = bytes(byte for _ in range(2000)
                     for byte in (0, 48 * rng.randrange(4) + rng.randrange(3)))
        self.check(codec, data)

    def test_primer_helps_english(self):
        text = (b"The town was founded in 1851 and it is the county seat. "
                b"See also [[List of towns]] and [[Category:Towns]].\n") * 3
        plain = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=18, match_min_length=5)
        primed = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=18, match_min_length=5, primer=2)
        self.assertLess(len(self.check(primed, text)), len(self.check(plain, text)))

    def test_header_round_trip(self):
        codec = TreeContextMixCodec(TEXT_CONTEXTS, counter_limits=[30, 30, 20, 10, 60],
                                    learning_rate=5, apm_rate=6, match_min_length=5, primer=2,
                                    previous_byte_mixer=1, context_modes=INDIRECT << 8,
                                    skip_threshold=60)
        out = bytearray()
        codec.write_params(out)
        read_back, pos = TreeContextMixCodec.read_params(bytes(out), 0)
        self.assertEqual(pos, len(out))
        self.assertEqual(vars(read_back), vars(codec))


class HuffmanTree(unittest.TestCase):
    def test_length_limit_and_prefix_code(self):
        counts = [0] * 256
        count, next_count = 1, 1
        for symbol in range(40):
            counts[symbol] = count
            count, next_count = next_count, count + next_count
        code_lengths = huffman_lengths(counts)
        self.assertLessEqual(max(code_lengths), MAX_CODE_LEN)
        # Kraft sum 1: a complete prefix code
        self.assertEqual(sum(2.0 ** -length for length in code_lengths if length), 1.0)
        child, codes = build_tree(code_lengths)
        for symbol in range(40):
            node = 0
            for bit in codes[symbol]:
                node = child[2 * node + bit]
            self.assertEqual(~node, symbol)


# ---- Functions ---- #

if __name__ == "__main__":
    unittest.main()
